"""CLI : scraping, embeddings, fusion, clustering.

Par défaut, `scrape` encode chaque vidéo dès qu'elle est téléchargée puis supprime
le fichier mp4 : seuls metadata.jsonl et data/embeddings/ restent sur le disque.
Avec --keep-videos, les mp4 sont gardés dans data/videos/ et encodés ensuite par `embed`.

Exemples :
  # TikTokApi, headless, 3 hashtags (vidéos encodées à la volée, rien de lourd gardé)
  python main.py scrape --backend tiktokapi --hashtags dance trend fyp -n 30

  # Garder les mp4 sur le disque, puis les encoder à part
  python main.py scrape --backend selenium --hashtags dance --keep-videos
  python main.py embed --frames 8

  # Selenium avec fenêtre visible (debug), + recherche
  python main.py scrape --backend selenium --no-headless --hashtags dance --search "nouvelle trend"

  # Fusion multimodale : autoencodeur non supervisé -> data/embeddings/latent.npy
  python main.py fuse --latent-dim 32 --epochs 300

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


def _embedding_config(a) -> EmbeddingConfig:
    return EmbeddingConfig(
        n_frames=a.frames,
        whisper_model=None if a.no_whisper else a.whisper,
        output_dir=Path(a.out) / "embeddings",
    )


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
        keep_videos=a.keep_videos,
    )
    if cfg.backend == "tiktokapi":
        from scraper_tiktokapi import scrape
    else:
        from scraper_selenium import scrape

    sink = None
    if cfg.download_videos and not cfg.keep_videos:
        from embeddings import StreamingEmbedder
        sink = StreamingEmbedder(_embedding_config(a))  # modèles chargés une fois, avant le scraping
    try:
        recs = scrape(cfg, sink)
    finally:
        if sink is not None:
            sink.close()  # sauvegarde aussi ce qui a été encodé avant une erreur
    print(f"{len(recs)} nouvelles vidéos -> {cfg.meta_path}")
    if sink is not None:
        print(f"{sink.n_new} vidéos encodées à la volée -> {sink.store.dir} (aucun mp4 gardé)")


def do_embed(a) -> None:
    from embeddings import run_embeddings

    cfg = _embedding_config(a)
    df = run_embeddings(Path(a.out) / "metadata.jsonl", cfg)
    print(f"{len(df)} vidéos encodées -> {cfg.output_dir}")


def do_fuse(a) -> None:
    from fusion import FusionConfig, train_autoencoder

    cfg = FusionConfig(emb_dir=Path(a.out) / "embeddings", latent_dim=a.latent_dim, epochs=a.epochs)
    z = train_autoencoder(cfg)
    print(f"{len(z)} vidéos -> espace latent de {z.shape[1]} dims ({cfg.emb_dir / 'latent.npy'})")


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
    p.add_argument("cmd", choices=["scrape", "embed", "fuse", "cluster", "all"])
    p.add_argument("--backend", choices=["tiktokapi", "selenium"], default="tiktokapi")
    p.add_argument("--hashtags", nargs="*", default=["fyp", "trend", "dance"])
    p.add_argument("--search", nargs="*", default=[], help="requêtes (selenium)")
    p.add_argument("-n", type=int, default=30, help="vidéos par source")
    p.add_argument("--no-trending", action="store_true")
    p.add_argument("--no-headless", action="store_true", help="ouvrir la fenêtre du navigateur")
    p.add_argument("--no-download", action="store_true", help="métadonnées seulement, pas d'embeddings")
    p.add_argument("--keep-videos", action="store_true",
                   help="garder les mp4 dans data/videos/ (défaut : encodés à la volée puis supprimés)")
    p.add_argument("--out", default="data")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--whisper", default="small")
    p.add_argument("--no-whisper", action="store_true")
    p.add_argument("--latent-dim", type=int, default=32, help="taille de l'espace latent (fuse)")
    p.add_argument("--epochs", type=int, default=300, help="époques d'entraînement (fuse)")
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
    # en mode par défaut, `scrape` a déjà encodé les vidéos : `all` n'a pas besoin de `embed`
    if a.cmd == "embed" or (a.cmd == "all" and a.keep_videos):
        do_embed(a)
    if a.cmd in ("fuse", "all"):
        do_fuse(a)
    if a.cmd in ("cluster", "all"):
        do_cluster(a)


if __name__ == "__main__":
    main()
