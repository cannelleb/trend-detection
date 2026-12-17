"""Visualisation 2D et clustering des embeddings.

Pour chaque modalité (latent, fused, visual, text, audio) :
  (latent = espace appris par l'autoencodeur de fusion.py, s'il a été entraîné)
  1. on retire les vidéos dont le vecteur est nul (modalité absente)
  2. CLUSTERING dans l'espace d'origine (vecteurs L2-normalisés => euclidien ~ cosinus),
     après une PCA légère pour débruiter :
       - KMeans, k choisi par score de silhouette
       - HDBSCAN (sklearn), qui trouve lui-même le nombre de clusters et
         marque le "bruit" (-1) : plus adapté aux trends (beaucoup de vidéos isolées)
  3. PROJECTION 2D pour l'affichage uniquement : UMAP si installé, sinon t-SNE
     (la projection ne sert PAS au clustering : elle déforme les distances)

Sorties dans data/clusters/ :
  - map.html          : nuages de points interactifs (survol = description, hashtags, musique…),
                        un onglet par modalité, coloration au choix (HDBSCAN, KMeans, source, pays, musique)
  - assignments.csv   : 1 ligne par vidéo, coordonnées 2D + clusters de chaque modalité
  - summary.md        : description de chaque cluster (top hashtags, sons, pays, vues)
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

log = logging.getLogger(__name__)

MODALITIES = ("latent", "fused", "visual", "text", "audio")


@dataclass
class ClusterConfig:
    emb_dir: Path = Path("data/embeddings")
    meta_path: Path = Path("data/metadata.jsonl")
    output_dir: Path = Path("data/clusters")
    reducer: str = "auto"              # auto | umap | tsne | pca (projection 2D)
    pca_dims: int = 50                 # dimension avant clustering
    min_cluster_size: int | None = None  # HDBSCAN ; None = auto selon n
    k: int | None = None               # KMeans ; None = choisi par silhouette
    k_max: int = 15
    seed: int = 42


# ---------------------------------------------------------------- chargement
def load_data(cfg: ClusterConfig) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    idx = pd.read_parquet(cfg.emb_dir / "index.parquet")
    if idx.empty:
        raise SystemExit(f"{cfg.emb_dir / 'index.parquet'} est vide : lancer d'abord `main.py embed`.")

    # métadonnées complètes (description, titre musique, source…) pour le survol / les résumés
    meta: dict[str, dict] = {}
    sources: dict[str, set] = {}
    if cfg.meta_path.exists():
        for line in cfg.meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta.setdefault(r["video_id"], r)
                sources.setdefault(r["video_id"], set()).add(r["source"])
    for col in ("description", "music_title", "music_author", "like_count", "share_count", "url"):
        idx[col] = idx["video_id"].map(lambda v, c=col: meta.get(v, {}).get(c))
    idx["source"] = idx["video_id"].map(lambda v: ", ".join(sorted(sources.get(v, []))) or "?")
    idx["date"] = pd.to_datetime(idx["create_time"], unit="s", errors="coerce")
    idx["hashtags"] = idx["hashtags"].map(lambda h: list(h) if h is not None else [])

    embs = {}
    for m in MODALITIES:
        f = cfg.emb_dir / f"{m}.npy"
        if f.exists():
            X = np.load(f)
            if len(X) != len(idx):
                log.warning("%s : %d lignes vs %d dans l'index, ignoré", f.name, len(X), len(idx))
                continue
            if m == "latent" and f.stat().st_mtime < (cfg.emb_dir / "index.parquet").stat().st_mtime:
                log.warning("latent.npy est plus ancien que les embeddings : relancer `main.py fuse`.")
            embs[m] = X
    return idx, embs


# ---------------------------------------------------------------- calculs
def _pca(X: np.ndarray, dims: int, seed: int) -> np.ndarray:
    d = min(dims, X.shape[0] - 1, X.shape[1])
    if d < 2 or d >= X.shape[1]:
        return X
    return normalize(PCA(n_components=d, random_state=seed).fit_transform(X))


def project_2d(X: np.ndarray, method: str, seed: int) -> tuple[np.ndarray, str]:
    n = len(X)
    if n < 4:
        return PCA(n_components=2).fit_transform(X), "pca"
    if method in ("auto", "umap"):
        try:
            import umap  # umap-learn
            red = umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.1, metric="cosine", random_state=seed)
            return red.fit_transform(X), "umap"
        except ImportError:
            if method == "umap":
                log.warning("umap-learn non installé : t-SNE à la place")
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(X), "pca"
    perplexity = float(max(2, min(30, (n - 1) // 3)))
    tsne = TSNE(n_components=2, perplexity=perplexity, metric="cosine", init="pca", random_state=seed)
    return tsne.fit_transform(X), "t-SNE"


def kmeans_best(X: np.ndarray, k: int | None, k_max: int, seed: int) -> tuple[np.ndarray, int, float]:
    n = len(X)
    if k is not None:
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        return lab, k, silhouette_score(X, lab) if 1 < k < n else float("nan")
    best = (np.zeros(n, dtype=int), 1, -1.0)
    for kk in range(2, min(k_max, n - 1) + 1):
        lab = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(X)
        s = silhouette_score(X, lab)
        if s > best[2]:
            best = (lab, kk, s)
    return best


def hdbscan_labels(X: np.ndarray, min_size: int | None) -> np.ndarray:
    n = len(X)
    mcs = min_size or max(2, min(15, n // 20))
    return HDBSCAN(min_cluster_size=mcs, min_samples=1 if n < 100 else None, copy=True).fit_predict(X)


def cohesion(X: np.ndarray, labels: np.ndarray) -> dict[int, float]:
    """Similarité cosinus moyenne au centroïde (1 = vidéos quasi identiques)."""
    out = {}
    for c in np.unique(labels):
        if c < 0:
            continue
        sub = X[labels == c]
        centroid = normalize(sub.mean(axis=0, keepdims=True))
        out[int(c)] = float((sub @ centroid.T).mean())
    return out


# ---------------------------------------------------------------- résumés
def describe_cluster(df: pd.DataFrame) -> dict:
    tags = Counter(h for hs in df["hashtags"] for h in hs)
    music = Counter(
        f"{t} — {a}" if a else str(t)
        for t, a, mid in zip(df["music_title"], df["music_author"], df["music_id"]) if mid
    )
    shared_music = {m: c for m, c in music.items() if c > 1}
    return {
        "n": len(df),
        "top_hashtags": tags.most_common(8),
        "shared_sounds": sorted(shared_music.items(), key=lambda x: -x[1])[:5],
        "countries": Counter(df["location_created"].fillna("?")).most_common(5),
        "sources": Counter(df["source"]).most_common(3),
        "median_plays": float(df["play_count"].median()) if df["play_count"].notna().any() else None,
        "date_range": (df["date"].min(), df["date"].max()),
        "examples": [str(d)[:90] for d in df["description"].fillna("") if str(d).strip()][:3],
    }


def _fmt_int(x) -> str:
    return "?" if x is None or pd.isna(x) else f"{int(x):,}".replace(",", " ")


def write_summary(results: dict, idx: pd.DataFrame, path: Path) -> None:
    lines = ["# Clusters d'embeddings\n"]
    for m, r in results.items():
        lines.append(f"## {m}  ({r['n']} vidéos, projection {r['reducer']})\n")
        lines.append(f"- KMeans : k={r['k']} (silhouette {r['sil']:.3f})")
        n_noise = int((r["hdb"] == -1).sum())
        lines.append(f"- HDBSCAN : {len(set(r['hdb']) - {-1})} clusters, {n_noise} vidéos isolées (bruit)\n")
        sub = idx.loc[r["rows"]]
        for c in sorted(set(r["hdb"]) - {-1}):
            d = describe_cluster(sub[r["hdb"] == c])
            lines.append(f"### HDBSCAN {c} — {d['n']} vidéos, cohésion {r['coh'][c]:.2f}")
            lines.append(f"- hashtags : {', '.join(f'#{h} ({n})' for h, n in d['top_hashtags']) or '—'}")
            lines.append(f"- sons partagés : {', '.join(f'{s} ({n})' for s, n in d['shared_sounds']) or '—'}")
            lines.append(f"- pays : {', '.join(f'{p} ({n})' for p, n in d['countries'])}")
            lines.append(f"- sources : {', '.join(f'{p} ({n})' for p, n in d['sources'])}")
            lo, hi = d["date_range"]
            lines.append(f"- vues médianes : {_fmt_int(d['median_plays'])} · publiées "
                         f"{lo:%Y-%m-%d} → {hi:%Y-%m-%d}" if pd.notna(lo) else "")
            for e in d["examples"]:
                lines.append(f"  > {e}")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- visualisation
def _hover(df: pd.DataFrame) -> list[str]:
    out = []
    for _, r in df.iterrows():
        desc = str(r["description"] or "")[:80]
        tags = " ".join(f"#{h}" for h in r["hashtags"][:6])
        out.append(
            f"<b>{r['video_id']}</b><br>{desc}<br>{tags}<br>"
            f"♪ {r['music_title'] or '?'}<br>"
            f"{r['location_created'] or '?'} · {_fmt_int(r['play_count'])} vues · {r['source']}"
        )
    return out


def build_html(results: dict, idx: pd.DataFrame, path: Path) -> None:
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.offline import get_plotlyjs  # embarqué : la page marche hors ligne
    from plotly.colors import qualitative

    palette = qualitative.Plotly + qualitative.D3 + qualitative.Set3
    sections = []
    for m, r in results.items():
        df = idx.loc[r["rows"]].copy()
        df["x"], df["y"] = r["xy"][:, 0], r["xy"][:, 1]
        hover = np.array(_hover(df))
        colorings = {
            "HDBSCAN": np.where(r["hdb"] < 0, "bruit", "C" + r["hdb"].astype(str)),
            "KMeans": "K" + r["km"].astype(str),
            "source": df["source"].to_numpy(),
            "pays": df["location_created"].fillna("?").to_numpy(),
            "son (music_id)": df["music_id"].fillna("?").map(
                lambda v, c=Counter(df["music_id"]): v if c[v] > 1 else "son unique").to_numpy(),
        }
        fig = go.Figure()
        vis_masks = []
        for ci, (cname, lab) in enumerate(colorings.items()):
            cats = sorted(set(lab), key=lambda s: (s in ("bruit", "son unique", "?"), s))
            for j, cat in enumerate(cats):
                mask = lab == cat
                grey = cat in ("bruit", "son unique", "?")
                fig.add_trace(go.Scatter(
                    x=df["x"][mask], y=df["y"][mask], mode="markers", name=str(cat),
                    legendgroup=cname, visible=ci == 0,
                    marker=dict(size=11, color="#c4c4c4" if grey else palette[j % len(palette)],
                                line=dict(width=0.5, color="white"), opacity=0.6 if grey else 0.9),
                    text=hover[mask], hovertemplate="%{text}<extra>" + str(cat) + "</extra>",
                ))
                vis_masks.append(ci)
        buttons = [
            dict(label=cname, method="update",
                 args=[{"visible": [v == ci for v in vis_masks]}])
            for ci, cname in enumerate(colorings)
        ]
        fig.update_layout(
            title=f"{m} — {r['n']} vidéos · projection {r['reducer']} · "
                  f"KMeans k={r['k']} · HDBSCAN {len(set(r['hdb']) - {-1})} clusters",
            updatemenus=[dict(buttons=buttons, direction="right", x=0, y=1.08, xanchor="left",
                              showactive=True, type="buttons")],
            template="plotly_white", height=650, margin=dict(t=110),
            xaxis=dict(showticklabels=False, title=""), yaxis=dict(showticklabels=False, title=""),
        )
        sections.append((m, pio.to_html(fig, full_html=False, include_plotlyjs=False)))

    tabs = "".join(f'<button onclick="show(\'{m}\')" id="b-{m}">{m}</button>' for m, _ in sections)
    divs = "".join(f'<div class="tab" id="t-{m}">{h}</div>' for m, h in sections)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Embeddings TikTok</title>
<script>{get_plotlyjs()}</script>
<style>body{{font-family:system-ui,sans-serif;margin:16px}} .tab{{display:none}}
nav button{{padding:6px 14px;margin-right:4px;border:1px solid #ccc;background:#f6f6f6;cursor:pointer;border-radius:6px}}
nav button.on{{background:#222;color:#fff}}</style></head><body>
<h2>Embeddings TikTok — projection 2D et clusters</h2>
<p>Onglet = modalité d'embedding · boutons du graphique = coloration. Les clusters sont calculés
dans l'espace d'origine, la carte 2D n'est qu'une projection (les distances y sont approximatives).</p>
<nav>{tabs}</nav>{divs}
<script>function show(m){{document.querySelectorAll('.tab').forEach(e=>e.style.display='none');
document.querySelectorAll('nav button').forEach(e=>e.classList.remove('on'));
document.getElementById('t-'+m).style.display='block';document.getElementById('b-'+m).classList.add('on');
window.dispatchEvent(new Event('resize'));}} show('{sections[0][0]}');</script></body></html>"""
    path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------- pipeline
def run_clustering(cfg: ClusterConfig) -> pd.DataFrame:
    idx, embs = load_data(cfg)
    if not embs:
        raise SystemExit(f"Aucun fichier .npy dans {cfg.emb_dir}")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    out = idx[["video_id", "source", "location_created", "music_id", "play_count"]].copy()
    for m, X in embs.items():
        rows = np.flatnonzero(np.linalg.norm(X, axis=1) > 0)
        if len(rows) < 4:
            log.warning("%s : seulement %d vecteurs non nuls, ignoré", m, len(rows))
            continue
        Xn = normalize(X[rows])
        Xr = _pca(Xn, cfg.pca_dims, cfg.seed)
        km, k, sil = kmeans_best(Xr, cfg.k, cfg.k_max, cfg.seed)
        hdb = hdbscan_labels(Xr, cfg.min_cluster_size)
        xy, red = project_2d(Xn, cfg.reducer, cfg.seed)
        results[m] = dict(rows=rows, n=len(rows), xy=xy, reducer=red, km=km, k=k, sil=sil,
                          hdb=hdb, coh=cohesion(Xn, hdb))
        for col, val in (("x", xy[:, 0]), ("y", xy[:, 1]), ("kmeans", km), ("hdbscan", hdb)):
            out.loc[rows, f"{m}_{col}"] = val
        log.info("%s : %d vidéos · KMeans k=%d (silhouette %.3f) · HDBSCAN %d clusters + %d bruit",
                 m, len(rows), k, sil, len(set(hdb) - {-1}), int((hdb == -1).sum()))

    out.to_csv(cfg.output_dir / "assignments.csv", index=False)
    write_summary(results, idx, cfg.output_dir / "summary.md")
    build_html(results, idx, cfg.output_dir / "map.html")
    log.info("Résultats dans %s (map.html, assignments.csv, summary.md)", cfg.output_dir)
    return out
