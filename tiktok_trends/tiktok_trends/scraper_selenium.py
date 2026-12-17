"""Backend 2 : Selenium (simulation de navigateur) + BeautifulSoup (parsing).

Principe :
  1. Selenium ouvre une page liste (hashtag, recherche, explore) et scrolle
     pour charger les vignettes ; BeautifulSoup extrait les liens /video/<id>.
  2. Pour chaque vidéo, on charge la page et on lit le JSON embarqué
     <script id="__UNIVERSAL_DATA_FOR_REHYDRATION__"> qui contient l'itemStruct
     complet (desc, hashtags, musique, stats, pays...). C'est bien plus robuste
     que de parser le HTML visible, dont les classes CSS changent souvent.
  3. Le mp4 est téléchargé avec les cookies de la session Selenium.

Installation :
    pip install selenium beautifulsoup4 lxml requests
    (optionnel, moins détecté) pip install undetected-chromedriver
Selenium >= 4.6 télécharge chromedriver tout seul (Selenium Manager).
"""
from __future__ import annotations

import json
import logging
import random
import re
import shutil
import time
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from config import ScraperConfig
from schema import JsonlStore, VideoRecord, hand_off, record_from_item_struct

log = logging.getLogger(__name__)

VIDEO_HREF_RE = re.compile(r"/@([^/]+)/video/(\d+)")
BASE = "https://www.tiktok.com"


def build_driver(cfg: ScraperConfig) -> webdriver.Chrome:
    """Chrome configuré : headless (pas de fenêtre) ou visible."""
    try:  # undetected-chromedriver si installé : moins de blocages
        import undetected_chromedriver as uc

        opts = uc.ChromeOptions()
        _common_options(opts, cfg)
        driver = uc.Chrome(options=opts, headless=cfg.headless)
    except ImportError:
        opts = webdriver.ChromeOptions()
        _common_options(opts, cfg)
        if cfg.headless:
            opts.add_argument("--headless=new")
        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("useAutomationExtension", False)
        driver = webdriver.Chrome(options=opts)
        # masque navigator.webdriver
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"},
        )
    driver.set_page_load_timeout(cfg.page_timeout)
    return driver


def _common_options(opts, cfg: ScraperConfig) -> None:
    opts.add_argument(f"--user-agent={cfg.user_agent}")
    opts.add_argument(f"--lang={cfg.locale}")
    opts.add_argument("--window-size=1366,900")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--mute-audio")
    if cfg.proxy:
        opts.add_argument(f"--proxy-server={cfg.proxy}")


class SeleniumScraper:
    def __init__(self, cfg: ScraperConfig, sink=None):
        self.cfg = cfg
        self.sink = sink  # encodeur appelé sur chaque vidéo téléchargée (StreamingEmbedder)
        cfg.ensure_dirs()
        self.store = JsonlStore(cfg.meta_path)
        self.driver = build_driver(cfg)
        self._cookies_set = False

    # ------------------------------------------------------------ utils
    def _sleep(self, a: float | None = None, b: float | None = None) -> None:
        time.sleep(random.uniform(a or self.cfg.min_delay, b or self.cfg.max_delay))

    def _get(self, url: str) -> None:
        try:
            self.driver.get(url)
        except TimeoutException:
            log.warning("Timeout sur %s (on continue avec ce qui est chargé)", url)
        if not self._cookies_set and self.cfg.ms_token:
            self.driver.add_cookie({"name": "msToken", "value": self.cfg.ms_token, "domain": ".tiktok.com"})
            self._cookies_set = True
        self._dismiss_popups()
        self._check_captcha()

    def _dismiss_popups(self) -> None:
        # bannière cookies : on refuse les cookies non essentiels
        for xpath in (
            "//button[contains(., 'Refuser')]",
            "//button[contains(., 'Decline')]",
            "//div[@data-e2e='modal-close-inner-button']",
        ):
            try:
                self.driver.find_element(By.XPATH, xpath).click()
                time.sleep(0.5)
            except WebDriverException:
                pass

    def _check_captcha(self) -> None:
        """On ne contourne pas les captchas. En mode visible, on laisse
        l'utilisateur le résoudre à la main ; en headless on lève une erreur."""
        if "captcha" not in self.driver.page_source.lower()[:200_000]:
            return
        try:
            self.driver.find_element(By.CSS_SELECTOR, "[id*='captcha'], [class*='captcha']")
        except WebDriverException:
            return
        if self.cfg.headless:
            raise RuntimeError(
                "Captcha TikTok détecté. Relancez avec headless=False pour le résoudre "
                "manuellement, ou ralentissez (min_delay/max_delay)."
            )
        log.warning("Captcha détecté : résolvez-le dans la fenêtre, reprise dans 60 s…")
        time.sleep(60)

    def _scroll_and_collect_links(self, limit: int) -> list[str]:
        links: dict[str, str] = {}
        last_h = 0
        for _ in range(self.cfg.max_scrolls):
            soup = BeautifulSoup(self.driver.page_source, "lxml")
            for a in soup.select("a[href*='/video/']"):
                m = VIDEO_HREF_RE.search(a.get("href", ""))
                if m:
                    links.setdefault(m.group(2), f"{BASE}/@{m.group(1)}/video/{m.group(2)}")
            if len(links) >= limit:
                break
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(self.cfg.scroll_pause + random.random())
            h = self.driver.execute_script("return document.body.scrollHeight")
            if h == last_h:
                break
            last_h = h
        return list(links.values())[:limit]

    # ------------------------------------------------------------ pages vidéo
    def _parse_video_page(self, url: str, source: str) -> VideoRecord | None:
        self._get(url)
        try:
            WebDriverWait(self.driver, self.cfg.page_timeout).until(
                EC.presence_of_element_located((By.ID, "__UNIVERSAL_DATA_FOR_REHYDRATION__"))
            )
        except TimeoutException:
            log.warning("Pas de JSON embarqué sur %s", url)
            return None

        soup = BeautifulSoup(self.driver.page_source, "lxml")
        tag = soup.find("script", id="__UNIVERSAL_DATA_FOR_REHYDRATION__")
        if not tag or not tag.string:
            return None
        data = json.loads(tag.string)
        detail = data.get("__DEFAULT_SCOPE__", {}).get("webapp.video-detail", {})
        item = detail.get("itemInfo", {}).get("itemStruct")
        if not item:
            log.warning("itemStruct absent (%s, statusCode=%s)", url, detail.get("statusCode"))
            return None
        return record_from_item_struct(item, source, "selenium")

    def _download(self, rec: VideoRecord) -> None:
        if not rec.play_url:
            return
        path = self.cfg.videos_dir / f"{rec.video_id}.mp4"
        if path.exists():
            rec.local_video_path = str(path)
            return
        s = requests.Session()
        for c in self.driver.get_cookies():
            s.cookies.set(c["name"], c["value"], domain=c.get("domain"))
        headers = {"User-Agent": self.cfg.user_agent, "Referer": f"{BASE}/"}
        try:
            with s.get(rec.play_url, headers=headers, stream=True, timeout=60) as r:
                r.raise_for_status()
                with path.open("wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            rec.local_video_path = str(path)
        except requests.RequestException as e:
            log.warning("Téléchargement échoué %s : %s", rec.video_id, e)
            path.unlink(missing_ok=True)

    def _process_links(self, links: list[str], source: str) -> list[VideoRecord]:
        out = []
        for url in links:
            try:
                rec = self._parse_video_page(url, source)
            except (WebDriverException, json.JSONDecodeError) as e:
                log.warning("Erreur sur %s : %s", url, e)
                rec = None
            if rec and not self.store.has(rec):
                # vidéo déjà encodée (trouvée via une autre source) : inutile de la retélécharger
                if self.cfg.download_videos and not (self.sink and self.sink.has(rec.video_id)):
                    self._download(rec)
                    hand_off(rec, self.sink, self.cfg.keep_videos)
                self.store.add(rec)
                out.append(rec)
                log.info("[%s] %s | %s", source, rec.video_id, rec.description[:60])
            self._sleep()
        return out

    # ------------------------------------------------------------ sources
    def scrape_hashtag(self, tag: str) -> list[VideoRecord]:
        self._get(f"{BASE}/tag/{quote(tag)}")
        self._sleep()
        links = self._scroll_and_collect_links(self.cfg.videos_per_source)
        return self._process_links(links, f"hashtag:{tag}")

    def scrape_search(self, query: str) -> list[VideoRecord]:
        self._get(f"{BASE}/search/video?q={quote(query)}")
        self._sleep()
        links = self._scroll_and_collect_links(self.cfg.videos_per_source)
        return self._process_links(links, f"search:{query}")

    def scrape_explore(self) -> list[VideoRecord]:
        self._get(f"{BASE}/explore")
        self._sleep()
        links = self._scroll_and_collect_links(self.cfg.videos_per_source)
        return self._process_links(links, "trending")

    def run(self) -> list[VideoRecord]:
        out: list[VideoRecord] = []
        try:
            if self.cfg.include_trending:
                out += self.scrape_explore()
            for tag in self.cfg.hashtags:
                out += self.scrape_hashtag(tag)
            for q in self.cfg.search_queries:
                out += self.scrape_search(q)
        finally:
            self.driver.quit()
            if not self.cfg.keep_videos:
                shutil.rmtree(self.cfg.videos_dir, ignore_errors=True)
        log.info("Selenium : %d nouvelles vidéos", len(out))
        return out


def scrape(cfg: ScraperConfig, sink=None) -> list[VideoRecord]:
    return SeleniumScraper(cfg, sink).run()
