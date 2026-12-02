"""CLI : scraping puis embeddings.

Exemples :
  # TikTokApi, headless, 3 hashtags
  python main.py scrape --backend tiktokapi --hashtags dance trend fyp -n 30

  # Selenium avec fenêtre visible (debug), + recherche
  python main.py scrape --backend selenium --no-headless --hashtags dance --search "nouvelle trend"

  # Embeddings multimodaux sur tout ce qui a été scrapé
  python main.py embed --frames 8 --no-whisper

  # Projection 2D + clustering des embeddings -> data/clusters/map.html
  python main.py cluster
  python main.py cluster --reducer pca --min-cluster-size 3 --k 5

  # Tout d'un coup
  python main.py all --backend selenium --hashtags dance
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import EmbeddingConfig, ScraperConfig


def do_scrape(a) -> None:
    cfg = ScraperConfig(
        hashtags=a.hashtags,
        search_queries=a.search,
        include_trending=not a.no_trending,
        videos_per_source=a.n,
        backend=a.backend,
        headless=not a.no_headless,
        output_dir=Path(a.out),
        download_videos=not a.no_download,
    )
    if cfg.backend == "tiktokapi":
        from scraper_tiktokapi import scrape
    else:
        from scraper_selenium import scrape
    recs = scrape(cfg)
    print(f"{len(recs)} nouvelles vidéos -> {cfg.meta_path}")


def do_embed(a) -> None:
    from embeddings import run_embeddings

    cfg = EmbeddingConfig(
        n_frames=a.frames,
        whisper_model=None if a.no_whisper else a.whisper,
        output_dir=Path(a.out) / "embeddings",
    )
    df = run_embeddings(Path(a.out) / "metadata.jsonl", cfg)
    print(f"{len(df)} vidéos encodées -> {cfg.output_dir}")


def do_cluster(a) -> None:
    from clustering import ClusterConfig, run_clustering

    out = Path(a.out)
    cfg = ClusterConfig(
        emb_dir=out / "embeddings", meta_path=out / "metadata.jsonl", output_dir=out / "clusters",
        reducer=a.reducer, min_cluster_size=a.min_cluster_size, k=a.k,
    )
    run_clustering(cfg)
    print(f"Carte interactive -> {cfg.output_dir / 'map.html'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Scraping TikTok + embeddings multimodaux")
    p.add_argument("cmd", choices=["scrape", "embed", "cluster", "all"])
    p.add_argument("--backend", choices=["tiktokapi", "selenium"], default="tiktokapi")
    p.add_argument("--hashtags", nargs="*", default=["fyp", "trend", "dance"])
    p.add_argument("--search", nargs="*", default=[], help="requêtes (selenium)")
    p.add_argument("-n", type=int, default=30, help="vidéos par source")
    p.add_argument("--no-trending", action="store_true")
    p.add_argument("--no-headless", action="store_true", help="ouvrir la fenêtre du navigateur")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out", default="data")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--whisper", default="small")
    p.add_argument("--no-whisper", action="store_true")
    p.add_argument("--reducer", choices=["auto", "umap", "tsne", "pca"], default="auto",
                   help="projection 2D (auto = UMAP si installé, sinon t-SNE)")
    p.add_argument("--min-cluster-size", type=int, default=None, help="HDBSCAN (défaut : auto)")
    p.add_argument("--k", type=int, default=None, help="KMeans (défaut : choisi par silhouette)")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if a.cmd in ("scrape", "all"):
        do_scrape(a)
    if a.cmd in ("embed", "all"):
        do_embed(a)
    if a.cmd in ("cluster", "all"):
        do_cluster(a)


if __name__ == "__main__":
    main()
