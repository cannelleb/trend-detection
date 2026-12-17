"""Backend 1 : TikTokApi (librairie non officielle, davidteather/TikTok-Api).

Elle pilote un navigateur Playwright (headless possible) pour générer les
signatures X-Bogus etc., puis appelle les endpoints internes du site web.
Installation :
    pip install TikTokApi
    python -m playwright install chromium

Récupérer `ms_token` : ouvrir tiktok.com dans votre navigateur, DevTools >
Application > Cookies > msToken. Le mettre dans la variable d'env MS_TOKEN.
"""
from __future__ import annotations

import asyncio
import logging
import random
import shutil

from TikTokApi import TikTokApi

from config import ScraperConfig
from schema import JsonlStore, VideoRecord, hand_off, record_from_item_struct

log = logging.getLogger(__name__)


class TikTokApiScraper:
    def __init__(self, cfg: ScraperConfig, sink=None):
        self.cfg = cfg
        self.sink = sink  # encodeur appelé sur chaque vidéo téléchargée (StreamingEmbedder)
        cfg.ensure_dirs()
        self.store = JsonlStore(cfg.meta_path)

    async def _sleep(self) -> None:
        await asyncio.sleep(random.uniform(self.cfg.min_delay, self.cfg.max_delay))

    async def _handle(self, video, source: str) -> VideoRecord | None:
        try:
            rec = record_from_item_struct(video.as_dict, source, "tiktokapi")
        except Exception as e:  # noqa: BLE001
            log.warning("Parsing impossible (%s): %s", source, e)
            return None

        if self.store.has(rec):
            return None

        # vidéo déjà encodée (trouvée via une autre source) : inutile de la retélécharger
        if self.cfg.download_videos and not (self.sink and self.sink.has(rec.video_id)):
            path = self.cfg.videos_dir / f"{rec.video_id}.mp4"
            if not path.exists():
                try:
                    path.write_bytes(await video.bytes())
                    rec.local_video_path = str(path)
                    await self._sleep()
                except Exception as e:  # noqa: BLE001
                    log.warning("Téléchargement échoué %s : %s", rec.video_id, e)
            else:
                rec.local_video_path = str(path)
            hand_off(rec, self.sink, self.cfg.keep_videos)
        self.store.add(rec)
        log.info("[%s] %s | %s", source, rec.video_id, rec.description[:60])
        return rec

    async def run(self) -> list[VideoRecord]:
        cfg = self.cfg
        out: list[VideoRecord] = []
        session_kwargs = dict(
            ms_tokens=[cfg.ms_token] if cfg.ms_token else None,
            num_sessions=1,
            sleep_after=3,
            browser=cfg.browser,
            headless=cfg.headless,
        )
        if cfg.proxy:
            session_kwargs["proxies"] = [{"server": cfg.proxy}]

        async with TikTokApi() as api:
            await api.create_sessions(**session_kwargs)

            if cfg.include_trending:
                async for v in api.trending.videos(count=cfg.videos_per_source):
                    if (r := await self._handle(v, "trending")):
                        out.append(r)

            for tag in cfg.hashtags:
                try:
                    async for v in api.hashtag(name=tag).videos(count=cfg.videos_per_source):
                        if (r := await self._handle(v, f"hashtag:{tag}")):
                            out.append(r)
                except Exception as e:  # noqa: BLE001
                    log.error("Hashtag #%s : %s", tag, e)
                await self._sleep()

        log.info("TikTokApi : %d nouvelles vidéos", len(out))
        return out


def scrape(cfg: ScraperConfig, sink=None) -> list[VideoRecord]:
    try:
        return asyncio.run(TikTokApiScraper(cfg, sink).run())
    finally:
        if not cfg.keep_videos:
            shutil.rmtree(cfg.videos_dir, ignore_errors=True)
