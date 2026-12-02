"""Embeddings multimodaux par vidéo.

Pour chaque vidéo :
  - VISUEL : N frames échantillonnées uniformément -> CLIP image -> moyenne
  - TEXTE  : description + hashtags + titre musique (+ transcription Whisper)
             -> CLIP texte multilingue (même espace que les images => comparables)
  - AUDIO  : piste audio 48 kHz -> CLAP (capte musique/son, clé pour les trends)
  - FUSION : concat des 3 vecteurs L2-normalisés (pondérables)

Sortie : data/embeddings/{visual,text,audio,fused}.npy + index.parquet
Dépendances : opencv-python, pillow, numpy, pandas, pyarrow, torch,
              sentence-transformers, transformers, librosa, ffmpeg (binaire),
              openai-whisper (optionnel)
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import EmbeddingConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- extraction média
def sample_frames(video_path: str | Path, n: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return []
    idx = np.linspace(0, total - 1, num=min(n, total), dtype=int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def extract_audio(video_path: str | Path, sr: int, max_s: int) -> np.ndarray | None:
    """Audio mono float32 via ffmpeg (évite les soucis de codecs de librosa sur mp4)."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
               "-t", str(max_s), "-ac", "1", "-ar", str(sr), "-vn", tmp.name]
        if subprocess.run(cmd).returncode != 0:
            return None
        import librosa
        y, _ = librosa.load(tmp.name, sr=sr, mono=True)
    return y if y.size else None


def build_text(meta: dict, transcript: str | None = None) -> str:
    parts = [meta.get("description") or ""]
    if meta.get("hashtags"):
        parts.append(" ".join(f"#{h}" for h in meta["hashtags"]))
    if meta.get("music_title"):
        parts.append(f"musique: {meta['music_title']} - {meta.get('music_author') or ''}")
    if transcript:
        parts.append(transcript)
    return " | ".join(p for p in parts if p.strip())[:1000]


# ---------------------------------------------------------------- encodeurs
class MultimodalEmbedder:
    def __init__(self, cfg: EmbeddingConfig):
        from sentence_transformers import SentenceTransformer
        from transformers import ClapModel, ClapProcessor

        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Chargement des modèles sur %s…", self.device)
        self.img_model = SentenceTransformer(cfg.image_model, device=self.device)
        self.txt_model = SentenceTransformer(cfg.text_model, device=self.device)
        self.clap = ClapModel.from_pretrained(cfg.audio_model).to(self.device).eval()
        self.clap_proc = ClapProcessor.from_pretrained(cfg.audio_model)
        self.whisper = None
        if cfg.whisper_model:
            try:
                import whisper
                self.whisper = whisper.load_model(cfg.whisper_model, device=self.device)
            except ImportError:
                log.warning("openai-whisper non installé : pas de transcription.")

        self.d_img = self.img_model.get_sentence_embedding_dimension() or 512
        self.d_aud = self.clap.config.projection_dim

    @staticmethod
    def _l2(x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x)
        return x / n if n > 0 else x

    def visual(self, video_path: str) -> np.ndarray:
        frames = sample_frames(video_path, self.cfg.n_frames)
        if not frames:
            return np.zeros(self.d_img, dtype=np.float32)
        embs = self.img_model.encode(frames, convert_to_numpy=True, normalize_embeddings=True)
        return self._l2(embs.mean(axis=0)).astype(np.float32)

    def text(self, txt: str) -> np.ndarray:
        if not txt:
            return np.zeros(self.d_img, dtype=np.float32)
        return self.txt_model.encode(txt, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    @torch.no_grad()
    def audio(self, wav: np.ndarray | None) -> np.ndarray:
        if wav is None:
            return np.zeros(self.d_aud, dtype=np.float32)
        inputs = self.clap_proc(audios=wav, sampling_rate=self.cfg.audio_sr, return_tensors="pt").to(self.device)
        emb = self.clap.get_audio_features(**inputs)[0].cpu().numpy()
        return self._l2(emb).astype(np.float32)

    def transcribe(self, video_path: str) -> str | None:
        if self.whisper is None:
            return None
        try:
            return self.whisper.transcribe(str(video_path), fp16=self.device == "cuda")["text"].strip()
        except Exception as e:  # noqa: BLE001
            log.warning("Whisper a échoué sur %s : %s", video_path, e)
            return None

    def embed(self, meta: dict, w_vis: float = 1.0, w_txt: float = 1.0, w_aud: float = 1.0) -> dict:
        vp = meta["local_video_path"]
        transcript = self.transcribe(vp)
        v = self.visual(vp)
        t = self.text(build_text(meta, transcript))
        a = self.audio(extract_audio(vp, self.cfg.audio_sr, self.cfg.max_audio_seconds))
        fused = np.concatenate([w_vis * v, w_txt * t, w_aud * a])
        return {"visual": v, "text": t, "audio": a, "fused": self._l2(fused), "transcript": transcript}


# ---------------------------------------------------------------- pipeline
def run_embeddings(meta_path: Path, cfg: EmbeddingConfig) -> pd.DataFrame:
    rows = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # une vidéo peut apparaître dans plusieurs sources : on l'embed une seule fois
    by_id = {}
    for r in rows:
        if r.get("local_video_path") and Path(r["local_video_path"]).exists():
            by_id.setdefault(r["video_id"], r)
    log.info("%d vidéos à encoder", len(by_id))

    emb = MultimodalEmbedder(cfg)
    out = {k: [] for k in ("visual", "text", "audio", "fused")}
    index = []
    for i, (vid, meta) in enumerate(by_id.items(), 1):
        try:
            e = emb.embed(meta)
        except Exception as ex:  # noqa: BLE001
            log.warning("Échec embedding %s : %s", vid, ex)
            continue
        for k in out:
            out[k].append(e[k])
        index.append({
            "video_id": vid, "row": len(index), "transcript": e["transcript"],
            "music_id": meta.get("music_id"), "hashtags": meta.get("hashtags"),
            "create_time": meta.get("create_time"), "location_created": meta.get("location_created"),
            "play_count": meta.get("play_count"),
        })
        if i % 10 == 0:
            log.info("%d/%d encodées", i, len(by_id))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        if v:
            np.save(cfg.output_dir / f"{k}.npy", np.stack(v))
    df = pd.DataFrame(index)
    df.to_parquet(cfg.output_dir / "index.parquet", index=False)
    log.info("Embeddings sauvegardés dans %s", cfg.output_dir)
    return df
