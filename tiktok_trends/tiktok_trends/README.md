# TikTok Trend Detection — Scraping & Multimodal Embeddings

Data collection module for the **Trend detection** project (CentraleSupélec × Sia Partners): scrape TikTok videos and their metadata without the official API, then compute multimodal embeddings (visual, text, audio) for downstream trend detection (clustering, temporal/geographic analysis, dashboard).

## Overview

```
          ┌────────────────────┐      ┌───────────────────────┐
          │ Backend tiktokapi  │      │ Backend selenium      │
          │ (TikTokApi +       │  or  │ (Selenium + Beautiful │
          │  Playwright)       │      │  Soup)                │
          └─────────┬──────────┘      └───────────┬───────────┘
                    └──────────────┬──────────────┘
                                   ▼
          data/metadata.jsonl  +  each mp4 in a temporary folder
                                   ▼
             embeddings.py : CLIP (frames) · CLIP-multilingual (text)
                             · CLAP (audio) · Whisper (transcript)
                                   ▼   (the mp4 is deleted right after)
        data/embeddings/{visual,text,audio,fused}.npy + index.parquet
                                   ▼
             fusion.py : multimodal autoencoder (unsupervised)
                                   ▼
                     data/embeddings/latent.npy
                                   ▼
             clustering.py : KMeans · HDBSCAN · 2D map
                                   ▼
        data/clusters/{map.html, summary.md, assignments.csv}
```

## Project structure

| File | Role |
|---|---|
| `config.py` | `ScraperConfig` and `EmbeddingConfig` dataclasses (targets, headless mode, delays, models…) |
| `schema.py` | Common `VideoRecord` schema, TikTok `itemStruct` parser, deduplicated JSONL store |
| `scraper_tiktokapi.py` | Backend 1: unofficial [TikTokApi](https://github.com/davidteather/TikTok-Api) library (Playwright under the hood) |
| `scraper_selenium.py` | Backend 2: browser simulation with Selenium, parsing with BeautifulSoup |
| `embeddings.py` | Frame/audio extraction and multimodal embeddings |
| `fusion.py` | Multimodal autoencoder that fuses visual, text and audio into one learned latent space |
| `clustering.py` | Clustering (KMeans, HDBSCAN), 2D projection, cluster summaries and interactive map |
| `main.py` | Command-line interface |
| `requirements.txt` | Python dependencies |

## Installation

Python ≥ 3.10 recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium     # needed for the tiktokapi backend
```

System requirements:
- **Google Chrome** (Selenium backend). Selenium ≥ 4.6 downloads the matching chromedriver automatically.
- **ffmpeg** (audio extraction): `brew install ffmpeg` / `sudo apt install ffmpeg`.
- A GPU is optional but strongly recommended for embeddings (CLIP, CLAP, Whisper).

### Recommended: `msToken` cookie

Greatly reduces blocking, especially for the `tiktokapi` backend.

1. Open https://www.tiktok.com in your browser (logged in or not).
2. DevTools → *Application* → *Cookies* → `https://www.tiktok.com` → copy the value of `msToken`.
3. Export it:
   ```bash
   export MS_TOKEN="..."
   export TIKTOK_PROXY="http://user:pass@host:port"   # optional
   ```

## Usage

### Scraping

```bash
# TikTokApi backend, headless, trending + 3 hashtags, 30 videos per source
python main.py scrape --backend tiktokapi --hashtags dance trend fyp -n 30

# Selenium backend with a visible window (debugging / solving a captcha manually)
python main.py scrape --backend selenium --no-headless --hashtags dance --search "new trend"

# Metadata only, no video download (and so no embeddings)
python main.py scrape --backend selenium --hashtags dance --no-download
```

**No videos are kept on disk by default.** `scrape` loads the embedding models once, then for each video: downloads the mp4 to a temporary folder (`data/.tmp_videos/`), computes its embeddings, deletes the mp4. Only `data/metadata.jsonl` and `data/embeddings/` grow, about 12 KB of vectors per video (3 × 512 + 1536 floats) instead of several MB of video, so thousands of videos fit easily.

- Embeddings are saved every 25 videos and when the run ends, even after an error.
- A video that is already embedded (found again through another hashtag, or in a later run) is not downloaded again.
- The embedding options (`--frames`, `--whisper`, `--no-whisper`) apply to `scrape`.

### Embeddings (only with `--keep-videos`)

To keep the mp4 files in `data/videos/` (to look at them, or re-embed them later with other models), scrape with `--keep-videos`, then embed them separately:

```bash
python main.py scrape --backend selenium --hashtags dance --keep-videos
python main.py embed --frames 8              # with Whisper transcription ("small" model)
python main.py embed --frames 8 --no-whisper # faster
```

`embed` re-encodes the videos present in `data/videos/` and keeps the vectors of videos that were embedded on the fly.

### Multimodal fusion (autoencoder)

```bash
python main.py fuse                         # latent space of 32 dims, 300 epochs
python main.py fuse --latent-dim 16 --epochs 500
```

Concatenating the three vectors (`fused.npy`) keeps them side by side but never learns how they relate. `fusion.py` trains an autoencoder, with no labels, that compresses visual + text + audio into one small latent vector per video:

- one encoder per modality; their outputs are averaged over the modalities a video actually has, so a video without audio or text is still encoded;
- one decoder per modality rebuilds all three from the latent vector; the loss is 1 − cosine similarity on the modalities that exist;
- **modality dropout**: during training, modalities are hidden at random from the input but must still be rebuilt. The model has to predict the sound from the image and text, which forces a real fusion instead of copying each input through;
- light Gaussian noise on the input (denoising autoencoder) and weight decay against overfitting.

Outputs in `data/embeddings/`: `latent.npy` (L2-normalized, same row order as `index.parquet`), `autoencoder.pt` (weights + centering means, to encode new videos) and `autoencoder_log.json` (loss curve, reconstruction cosine per modality, from itself and from the other modalities only). The clustering step then treats `latent` as one more modality.

The autoencoder needs a large corpus to learn something general: with a few dozen videos it memorizes them. Retrain it each time the corpus grows.

### Visualization & clustering

```bash
python main.py cluster                                   # auto settings
python main.py cluster --reducer pca --min-cluster-size 3 --k 5
```

For each modality (latent, fused, visual, text, audio), videos are clustered in the original embedding space (PCA → KMeans with k picked by silhouette, and HDBSCAN, which also flags isolated videos as noise), then projected to 2D (UMAP if `umap-learn` is installed, else t-SNE) for display only. Outputs in `data/clusters/`:

| File | Content |
|---|---|
| `map.html` | Interactive sca'"éerztter plots (one tab per modality; color by HDBSCAN, KMeans, source, country or shared sound; hover shows description, hashtags, music, views). Self-contained, works offline |
| `assignments.csv` | One row per video: 2D coordinates and cluster labels for each modality |
| `summary.md` | Per-cluster description: top hashtags, shared sounds, countries, median views, date range, example captions |

### Full pipeline

```bash
python main.py all --backend selenium --hashtags dance -n 10
```

### CLI options

| Option | Default | Description |
|---|---|---|
| `--backend` | `tiktokapi` | `tiktokapi` or `selenium` |
| `--hashtags` | `fyp trend dance` | Hashtags to scrape |
| `--search` | — | Search queries (Selenium only) |
| `-n` | `30` | Videos per source |
| `--no-trending` | off | Skip the trending / explore page |
| `--no-headless` | off | Show the browser window |
| `--no-download` | off | Metadata only: no mp4, no embeddings |
| `--keep-videos` | off | Keep the mp4 files in `data/videos/` instead of deleting them once embedded |
| `--out` | `data` | Output directory |
| `--frames` | `8` | Frames sampled per video |
| `--whisper` / `--no-whisper` | `small` | Whisper model / disable transcription |
| `-v` | off | Verbose logs |

Finer settings (delays, scroll count, user agent, models, audio duration…) are in `config.py`.

## How each backend works

**tiktokapi** — The library drives a Playwright browser to generate TikTok's request signatures, then calls the website's internal endpoints (`trending`, `hashtag`). Fast and returns the full JSON, but more sensitive to TikTok updates (keep the library up to date).

**selenium** —
1. Opens a listing page (`/explore`, `/tag/<hashtag>`, `/search/video?q=…`), scrolls to load thumbnails, and BeautifulSoup extracts the `/@user/video/<id>` links.
2. Loads each video page and reads the embedded JSON `<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__">` → `__DEFAULT_SCOPE__ › webapp.video-detail › itemInfo › itemStruct`. This is much more robust than parsing the visible HTML, whose CSS classes change frequently.
3. Downloads the mp4 using the Selenium session cookies.

Uses `undetected-chromedriver` automatically if installed, otherwise standard Chrome with basic anti-detection options.

## Output data

### `data/metadata.jsonl` (one line per video × source)

| Field | Use for trend detection |
|---|---|
| `video_id`, `url`, `source`, `backend`, `scraped_at` | Identification, traceability |
| `description`, `hashtags`, `language` | Text content |
| `music_id`, `music_title`, `music_author`, `music_original` | **Strong signal**: the same sound often means the same trend |
| `create_time` | Temporal delimitation (emergence, peak, decline) |
| `location_created` | Geographic delimitation (country code) |
| `play_count`, `like_count`, `comment_count`, `share_count`, `collect_count` | Quantitative popularity / virality indicators |
| `author_id`, `author_username` | Diffusion across creators |
| `duration`, `cover_url`, `play_url`, `local_video_path`, `is_ad` | Media and filtering |

Deduplication is done on the `(video_id, source)` pair, so a video found under several hashtags is kept once per source (useful to measure overlap), but embedded only once.

### `data/embeddings/`

| File | Content | Dim. |
|---|---|---|
| `visual.npy` | Mean of CLIP embeddings over N uniformly sampled frames | 512 |
| `text.npy` | Description + hashtags + music title + transcript, multilingual CLIP text encoder (same space as images) | 512 |
| `audio.npy` | CLAP embedding of the first 30 s of audio (48 kHz) | 512 |
| `fused.npy` | L2-normalized concatenation of the three (weights adjustable in `MultimodalEmbedder.embed`) | 1536 |
| `latent.npy` | Autoencoder latent space (after `main.py fuse`) | 32 |
| `index.parquet` | Row ↔ `video_id` mapping + transcript, `music_id`, hashtags, date, country, views | — |

Example:

```python
import numpy as np, pandas as pd
idx = pd.read_parquet("data/embeddings/index.parquet")
X = np.load("data/embeddings/fused.npy")        # row i ↔ idx.iloc[i]
# → HDBSCAN / k-means / cosine similarity to group videos into candidate trends
```

Because images and text share the CLIP space, you can also query the corpus with a text prompt ("people dancing in a kitchen") by encoding it with the text model and comparing it with `visual.npy`.

## Limitations and good practice

- **Captchas are not bypassed.** In visible mode the scraper pauses 60 s so you can solve it manually; in headless mode it stops with an explicit error. If captchas are frequent: increase `min_delay` / `max_delay`, reduce `-n`, use `msToken` and/or a proxy.
- **TikTok changes often.** If the Selenium backend logs `itemStruct absent`, check the JSON path in `_parse_video_page`; if TikTokApi breaks, update it (`pip install -U TikTokApi`).
- **Terms of service.** Scraping goes against TikTok's ToS. For this research project: keep volumes and request rates reasonable, do not redistribute videos, and do not publish creators' personal data (pseudonymize `author_*` in any published dataset or dashboard).
- `play_url` links expire after a few hours: videos are downloaded (and embedded) during the same run.

## Next steps

- Periodic monitoring: schedule `python main.py scrape` (cron) and keep the `scraped_at` history to build time series per `music_id` / hashtag / cluster.
- Trend definition: growth indicators (videos per day, view acceleration, creator diversity) on top of the clusters.
- Extension to X (Twitter) with the same `VideoRecord` schema.
