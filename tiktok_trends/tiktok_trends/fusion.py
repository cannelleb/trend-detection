"""Fusion multimodale par autoencodeur, entraîné sans supervision.

Entre les embeddings (visual / text / audio, 512 dims chacun) et le clustering :
au lieu de simplement concaténer les trois vecteurs (fused.npy), on apprend un
espace latent commun, plus petit, qui résume ce que les modalités ont en commun.

Architecture :
    visual ─ enc_v ─┐                               ┌─ dec_v ─ visual'
    text   ─ enc_t ─┼─ moyenne masquée ─ MLP ─ z ───┼─ dec_t ─ text'
    audio  ─ enc_a ─┘   (modalités présentes)       └─ dec_a ─ audio'

- Chaque modalité a son encodeur ; leurs sorties sont moyennées sur les seules
  modalités présentes, donc une vidéo sans audio (ou sans texte) reste encodable.
- Un décodeur par modalité reconstruit les TROIS modalités depuis z.
- Entraînement non supervisé : la seule cible est l'entrée elle-même.
  Perte = 1 - cosinus(reconstruction, original), sur les modalités présentes.
- « Modality dropout » : à chaque pas, on masque au hasard des modalités en entrée
  mais on demande quand même de les reconstruire. Le modèle doit donc prédire le
  son à partir de l'image et du texte, etc. : c'est ce qui force une vraie fusion
  (sinon il pourrait recopier chaque modalité séparément).
- Petit bruit gaussien en entrée (autoencodeur débruiteur) contre le surapprentissage.

Sorties dans data/embeddings/ :
  latent.npy          : vecteur latent L2-normalisé par vidéo (même ordre que index.parquet)
  autoencoder.pt      : poids + normalisation, pour encoder de nouvelles vidéos
  autoencoder_log.json: courbe de perte + qualité de reconstruction croisée
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

MODALITIES = ("visual", "text", "audio")


@dataclass
class FusionConfig:
    emb_dir: Path = Path("data/embeddings")
    latent_dim: int = 32
    hidden_dim: int = 256
    epochs: int = 300
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.1
    modality_dropout: float = 0.3   # proba de masquer chaque modalité en entrée
    noise_std: float = 0.02         # bruit gaussien en entrée
    seed: int = 42
    device: str | None = None


# ---------------------------------------------------------------- modèle
def _mlp(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(d_hidden, d_out),
    )


class MultimodalAutoencoder(nn.Module):
    def __init__(self, dims: dict[str, int], latent_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.mods = list(dims)
        self.encoders = nn.ModuleDict({m: _mlp(d, hidden_dim, hidden_dim, dropout) for m, d in dims.items()})
        self.to_latent = _mlp(hidden_dim, hidden_dim, latent_dim, dropout)
        self.decoders = nn.ModuleDict({m: _mlp(latent_dim, hidden_dim, d, dropout) for m, d in dims.items()})

    def encode(self, xs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        """xs[m] : (B, d_m) ; mask : (B, M) booléen, True = modalité fournie en entrée."""
        h = torch.stack([self.encoders[m](xs[m]) for m in self.mods], dim=1)  # (B, M, H)
        w = mask.float().unsqueeze(-1)
        h = (h * w).sum(1) / w.sum(1).clamp(min=1.0)                        # moyenne masquée
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {m: self.decoders[m](z) for m in self.mods}

    def forward(self, xs, mask):
        z = self.encode(xs, mask)
        return z, self.decode(z)


def recon_loss(xs, recon, target_mask) -> torch.Tensor:
    """1 - cosinus, moyenné sur les (vidéo, modalité) dont la vraie valeur existe."""
    losses = torch.stack([1 - F.cosine_similarity(recon[m], xs[m], dim=-1) for m in xs], dim=1)  # (B, M)
    w = target_mask.float()
    return (losses * w).sum() / w.sum().clamp(min=1.0)


def _drop_modalities(present: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """Masque chaque modalité présente avec proba p, en gardant au moins une modalité par vidéo."""
    keep = present & (torch.rand(present.shape, generator=gen) >= p)
    empty = keep.sum(1) == 0
    if empty.any():  # on rend une modalité présente, tirée au hasard
        scores = torch.rand(present.shape, generator=gen) * present.float()
        fallback = F.one_hot(scores.argmax(1), present.shape[1]).bool()
        keep[empty] = fallback[empty]
    return keep


# ---------------------------------------------------------------- données
def load_modalities(emb_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    xs, present = {}, []
    for m in MODALITIES:
        f = emb_dir / f"{m}.npy"
        if not f.exists():
            continue
        X = np.load(f).astype(np.float32)
        ok = np.linalg.norm(X, axis=1) > 0
        if ok.sum() == 0:
            log.warning("%s : uniquement des vecteurs nuls, modalité ignorée", m)
            continue
        xs[m] = X
        present.append(ok)
    if not xs:
        raise SystemExit(f"Aucun embedding exploitable dans {emb_dir} : lancer `main.py embed`.")
    return xs, np.stack(present, axis=1)


def prepare(xs: dict[str, np.ndarray], present: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Centre chaque modalité (moyenne des vidéos où elle existe) puis re-normalise.

    Les vecteurs CLIP/CLAP partagent une grosse composante commune ; la retirer
    laisse l'autoencodeur se concentrer sur ce qui distingue les vidéos."""
    out, means = {}, {}
    for j, (m, X) in enumerate(xs.items()):
        mu = X[present[:, j]].mean(axis=0)
        Xc = X - mu
        Xc /= np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
        Xc[~present[:, j]] = 0.0
        out[m], means[m] = Xc.astype(np.float32), mu.astype(np.float32)
    return out, means


# ---------------------------------------------------------------- entraînement
def train_autoencoder(cfg: FusionConfig) -> np.ndarray:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    raw, present_np = load_modalities(cfg.emb_dir)
    xs_np, means = prepare(raw, present_np)
    mods = list(xs_np)
    n = len(present_np)
    log.info("Autoencodeur : %d vidéos, modalités %s (présentes : %s)",
             n, mods, {m: int(present_np[:, j].sum()) for j, m in enumerate(mods)})
    if n < 50:
        log.warning("Seulement %d vidéos : l'autoencodeur va surapprendre, "
                    "à réentraîner quand le corpus sera plus gros.", n)

    X = {m: torch.from_numpy(v).to(device) for m, v in xs_np.items()}
    present = torch.from_numpy(present_np).to(device)
    model = MultimodalAutoencoder({m: v.shape[1] for m, v in xs_np.items()},
                                  cfg.latent_dim, cfg.hidden_dim, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    history = []
    bs = min(cfg.batch_size, n)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs].to(device)
            pres = present[idx]
            keep = _drop_modalities(pres.cpu(), cfg.modality_dropout, gen).to(device)
            xin = {m: (X[m][idx] + cfg.noise_std * torch.randn_like(X[m][idx])) * keep[:, j:j + 1]
                   for j, m in enumerate(mods)}
            _, recon = model(xin, keep)
            loss = recon_loss({m: X[m][idx] for m in mods}, recon, pres)  # cible = toutes les modalités présentes
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        history.append(tot / n)
        if epoch == 1 or epoch % 50 == 0 or epoch == cfg.epochs:
            log.info("époque %d/%d  perte %.4f", epoch, cfg.epochs, history[-1])

    # ---- évaluation : reconstruction avec toutes les modalités vs depuis les autres seulement
    model.eval()
    report = {}
    with torch.no_grad():
        _, recon_all = model(X, present)
        for j, m in enumerate(mods):
            rows = present[:, j]
            if rows.sum() == 0:
                continue
            others = present.clone()
            others[:, j] = False
            ok = rows & (others.sum(1) > 0)
            entry = {"self": float(F.cosine_similarity(recon_all[m][rows], X[m][rows]).mean())}
            if ok.any():
                _, recon_cross = model({k: X[k] * others[:, i:i + 1] for i, k in enumerate(mods)}, others)
                entry["from_others"] = float(F.cosine_similarity(recon_cross[m][ok], X[m][ok]).mean())
            report[m] = entry
            log.info("%s : cosinus reconstruction %.3f (avec elle-même) / %s (depuis les autres modalités)",
                     m, entry["self"], f"{entry['from_others']:.3f}" if "from_others" in entry else "—")
        z = model.encode(X, present).cpu().numpy()

    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    np.save(cfg.emb_dir / "latent.npy", z.astype(np.float32))
    torch.save({"state_dict": model.state_dict(), "means": means, "modalities": mods,
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}},
               cfg.emb_dir / "autoencoder.pt")
    (cfg.emb_dir / "autoencoder_log.json").write_text(
        json.dumps({"loss": history, "reconstruction_cosine": report, "n_videos": n}, indent=2), encoding="utf-8")
    log.info("Espace latent (%d dims) -> %s", z.shape[1], cfg.emb_dir / "latent.npy")
    return z
