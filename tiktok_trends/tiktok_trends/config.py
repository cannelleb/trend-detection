"""Configuration centrale du pipeline de scraping TikTok."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ScraperConfig:
    # --- Cibles ---
    hashtags: list[str] = field(default_factory=lambda: ["fyp", "trend", "dance"])
    search_queries: list[str] = field(default_factory=list)   # backend selenium uniquement
    include_trending: bool = True                              # page "For You"/trending
    videos_per_source: int = 30

    # --- Backend ---
    backend: str = "tiktokapi"          # "tiktokapi" | "selenium"
    headless: bool = True               # False = on voit la fenêtre (utile pour debug / captcha)
    browser: str = "chromium"           # pour TikTokApi (playwright) : chromium | firefox | webkit
    ms_token: str | None = os.environ.get("MS_TOKEN")  # cookie msToken de tiktok.com (fortement conseillé)
    proxy: str | None = os.environ.get("TIKTOK_PROXY") # ex: "http://user:pass@host:port"
    locale: str = "fr-FR"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    # --- Politesse / robustesse ---
    min_delay: float = 1.5              # secondes entre deux requêtes
    max_delay: float = 4.0
    scroll_pause: float = 2.0
    max_scrolls: int = 15
    page_timeout: int = 30

    # --- Stockage ---
    output_dir: Path = Path("data")
    download_videos: bool = True      # False = métadonnées seulement (pas d'embedding possible)
    keep_videos: bool = False         # False = chaque mp4 va dans un dossier temporaire et est
                                      # supprimé dès qu'il est encodé : rien de lourd ne reste sur le disque

    @property
    def videos_dir(self) -> Path:
        return self.output_dir / ("videos" if self.keep_videos else ".tmp_videos")

    @property
    def meta_path(self) -> Path:
        return self.output_dir / "metadata.jsonl"

    def ensure_dirs(self) -> None:
        self.videos_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class EmbeddingConfig:
    n_frames: int = 8                                    # frames échantillonnées par vidéo
    image_model: str = "clip-ViT-B-32"                   # sentence-transformers (espace CLIP)
    text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # texte multilingue -> même espace CLIP
    audio_model: str = "laion/clap-htsat-unfused"        # CLAP (audio <-> texte)
    whisper_model: str | None = "small"                  # None pour désactiver la transcription
    audio_sr: int = 48_000                               # CLAP attend du 48 kHz
    max_audio_seconds: int = 30
    device: str | None = None                            # None = auto (cuda si dispo)
    output_dir: Path = Path("data/embeddings")
