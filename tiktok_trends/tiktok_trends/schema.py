"""Schéma commun : les deux backends renvoient des VideoRecord identiques."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class VideoRecord:
    video_id: str
    url: str
    source: str                       # "hashtag:dance", "trending", "search:xxx"
    backend: str
    scraped_at: str
    description: str = ""
    hashtags: list[str] = field(default_factory=list)
    create_time: int | None = None    # timestamp unix
    author_id: str | None = None
    author_username: str | None = None
    music_id: str | None = None       # signal fort pour les trends (même son = même trend)
    music_title: str | None = None
    music_author: str | None = None
    music_original: bool | None = None
    duration: float | None = None
    play_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    share_count: int | None = None
    collect_count: int | None = None
    location_created: str | None = None   # code pays (délimitation géographique)
    language: str | None = None
    is_ad: bool | None = None
    cover_url: str | None = None
    play_url: str | None = None
    local_video_path: str | None = None
    raw: dict[str, Any] | None = None     # JSON brut, utile pour retraiter plus tard

    def to_json(self, keep_raw: bool = False) -> str:
        d = asdict(self)
        if not keep_raw:
            d.pop("raw", None)
        return json.dumps(d, ensure_ascii=False)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _int(x: Any) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def record_from_item_struct(item: dict[str, Any], source: str, backend: str) -> VideoRecord:
    """Convertit un `itemStruct` TikTok (format web, identique pour TikTokApi
    et pour le JSON embarqué dans les pages) en VideoRecord."""
    author = item.get("author") or {}
    if isinstance(author, str):          # certains formats mettent juste le pseudo
        author = {"uniqueId": author}
    music = item.get("music") or {}
    stats = item.get("statsV2") or item.get("stats") or {}
    video = item.get("video") or {}

    hashtags = [c.get("title") for c in item.get("challenges") or [] if c.get("title")]
    hashtags += [
        t.get("hashtagName") for t in item.get("textExtra") or []
        if t.get("hashtagName") and t.get("hashtagName") not in hashtags
    ]

    username = author.get("uniqueId")
    vid = str(item.get("id"))
    return VideoRecord(
        video_id=vid,
        url=f"https://www.tiktok.com/@{username or '_'}/video/{vid}",
        source=source,
        backend=backend,
        scraped_at=now_iso(),
        description=item.get("desc") or "",
        hashtags=[h.lower() for h in hashtags],
        create_time=_int(item.get("createTime")),
        author_id=author.get("id"),
        author_username=username,
        music_id=str(music.get("id")) if music.get("id") else None,
        music_title=music.get("title"),
        music_author=music.get("authorName"),
        music_original=music.get("original"),
        duration=video.get("duration"),
        play_count=_int(stats.get("playCount")),
        like_count=_int(stats.get("diggCount")),
        comment_count=_int(stats.get("commentCount")),
        share_count=_int(stats.get("shareCount")),
        collect_count=_int(stats.get("collectCount")),
        location_created=item.get("locationCreated"),
        language=item.get("textLanguage"),
        is_ad=item.get("isAd"),
        cover_url=video.get("cover") or video.get("originCover"),
        play_url=video.get("playAddr") or video.get("downloadAddr"),
        raw=item,
    )


def hand_off(rec: VideoRecord, sink, keep_videos: bool) -> None:
    """Passe la vidéo téléchargée à l'encodeur (sink), puis la supprime si on ne garde pas les vidéos.

    sink(meta: dict, video_path) encode la vidéo ; None = pas d'encodage à la volée."""
    path = rec.local_video_path
    if not path:
        return
    if sink is not None:
        sink(json.loads(rec.to_json()), path)
    if not keep_videos:
        Path(path).unlink(missing_ok=True)
        rec.local_video_path = None


class JsonlStore:
    """Stockage append-only, dédupliqué sur video_id + source."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[tuple[str, str]] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self._seen.add((d["video_id"], d["source"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    def has(self, rec: VideoRecord) -> bool:
        return (rec.video_id, rec.source) in self._seen

    def add(self, rec: VideoRecord) -> bool:
        """À appeler APRÈS le téléchargement, pour que local_video_path soit écrit."""
        key = (rec.video_id, rec.source)
        if key in self._seen:
            return False
        self._seen.add(key)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(rec.to_json() + "\n")
        return True
