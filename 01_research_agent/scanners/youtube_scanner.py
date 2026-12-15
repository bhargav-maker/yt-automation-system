"""YouTube long-form & Shorts scrolling with oEmbed fallback, strict niche filter & live frames."""

import logging
import re
import statistics
import threading
import httpx
import scrapetube
from youtube_transcript_api import YouTubeTranscriptApi
from ..broadcaster import SCREEN_FILE, log_activity, mark_playwright_frame
from ..models import DiscoveredVideo

logger = logging.getLogger("research_agent.youtube")

_NICHE_TERMS = {
    "ai", "coding", "code", "python", "javascript", "typescript", "github", "agent", "agents",
    "llm", "gpt", "claude", "gemini", "openai", "anthropic", "video", "editing", "robot",
    "robotics", "tech", "software", "app", "automation", "workflow", "n8n", "dev", "developer",
    "cursor", "copilot", "hugging", "model", "neural", "chip", "gadget", "startup", "saas",
}

_OFF_TOPIC_TERMS = {
    "channel name", "unique name", "gaming name", "vlog", "prank", "cooking", "recipe",
    "astrology", "horoscope", "roast", "makeup", "song", "music video",
}


def is_on_niche(title: str) -> bool:
    low = (title or "").lower()
    if any(bad in low for bad in _OFF_TOPIC_TERMS):
        return False
    words = set(re.findall(r"[a-z0-9]+", low))
    return bool(words & _NICHE_TERMS)


def _parse_views(raw_text: str) -> int:
    text = (raw_text or "").upper().replace(",", "").strip()
    m = re.search(r"([\d.]+)\s*([KMB]?)", text)
    if not m:
        return 0
    val = float(m.group(1))
    mult = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(m.group(2), 1)
    return int(val * mult)


def _oembed_title(video_id: str) -> str:
    try:
        r = httpx.get(
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
            timeout=6.0,
        )
        if r.status_code == 200:
            return r.json().get("title", "")
    except Exception:  # noqa: BLE001
        pass
    return ""


def _extract_title(obj: dict, video_id: str = "") -> str:
    title_obj = obj.get("title", {})
    if isinstance(title_obj, dict):
        runs = title_obj.get("runs")
        if runs:
            return runs[0].get("text", "")
        if title_obj.get("simpleText"):
            return title_obj["simpleText"]
    overlay = obj.get("overlayMetadata", {}).get("primaryText", {}).get("content", "")
    if overlay:
        return overlay
    if isinstance(title_obj, str) and title_obj.strip():
        return title_obj.strip()
    if video_id:
        return _oembed_title(video_id)
    return ""


def _extract_channel(obj: dict) -> str:
    owner = obj.get("ownerText", {}) or obj.get("longBylineText", {})
    if isinstance(owner, dict) and owner.get("runs"):
        return owner["runs"][0].get("text", "creator")
    return "creator"


_BROWSER_LOCK = threading.Lock()


def _capture_live_browser_frame(url: str) -> None:
    """Capture real Playwright browser frames in background without blocking API/bot."""
    def _worker() -> None:
        if not _BROWSER_LOCK.acquire(blocking=False):
            return
        try:
            from playwright.sync_api import sync_playwright  # type: ignore

            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
                )
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.goto(url, wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(800)
                SCREEN_FILE.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(SCREEN_FILE), animations="disabled", timeout=6000)
                mark_playwright_frame()
                page.mouse.wheel(0, 600)
                page.wait_for_timeout(400)
                page.screenshot(path=str(SCREEN_FILE), animations="disabled", timeout=6000)
                mark_playwright_frame()
                browser.close()
        except Exception:  # noqa: BLE001
            pass
        finally:
            _BROWSER_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()


def scroll_channel_videos(
    channel_handle: str, content_type: str = "videos", limit: int = 6, capture_frame: bool = False
) -> list[DiscoveredVideo]:
    """Scroll a YouTube channel's Videos or Shorts tab (with oEmbed fallback for Shorts titles)."""
    handle = channel_handle.lstrip("@")
    results: list[DiscoveredVideo] = []
    tab_url = f"https://www.youtube.com/@{handle}/{content_type}"
    log_activity(f"Scrolling @{handle} ({content_type})", tab_url)
    if capture_frame:
        _capture_live_browser_frame(tab_url)
    try:
        items = list(
            scrapetube.get_channel(
                channel_url=f"https://www.youtube.com/@{handle}",
                content_type=content_type,
                limit=limit,
                sort_by="newest",
            )
        )
        parsed: list[tuple[str, str, int]] = []
        views_list: list[int] = []
        for it in items:
            vid = it.get("videoId", "")
            title = _extract_title(it, vid)
            vtext = str(it.get("viewCountText", {}).get("simpleText", "0"))
            views = _parse_views(vtext)
            views_list.append(views)
            parsed.append((vid, title, views))
        median_views = max(statistics.median(views_list) if views_list else 1, 1)
        fmt = "short" if content_type == "shorts" else "long"
        for vid, title, views in parsed:
            if not vid or not title:
                continue
            url = f"https://www.youtube.com/shorts/{vid}" if fmt == "short" else f"https://www.youtube.com/watch?v={vid}"
            results.append(
                DiscoveredVideo(
                    channel=f"@{handle}",
                    video_id=vid,
                    title=title,
                    url=url,
                    views=views,
                    format_type=fmt,
                    outlier_score=round(views / median_views, 2) if views else 1.0,
                )
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Channel scroll failed for @%s (%s): %s", handle, content_type, exc)
    return results


def auto_discover_youtube_topics(keywords: list[str], max_per_kw: int = 25) -> list[DiscoveredVideo]:
    """Auto-discover rising/new YouTube videos strictly within tech/AI/coding/robotics niche."""
    discovered: list[DiscoveredVideo] = []
    seen_ids: set[str] = set()
    for kw in keywords[:4]:
        search_url = f"https://www.youtube.com/results?search_query={kw.replace(' ', '+')}"
        log_activity("Searching YouTube (20-25 videos)", kw)
        _capture_live_browser_frame(search_url)
        try:
            items = list(scrapetube.get_search(kw, limit=max_per_kw, sort_by="relevance"))
            for it in items:
                vid = it.get("videoId", "")
                title = _extract_title(it, vid)
                if not vid or not title or vid in seen_ids:
                    continue
                if not is_on_niche(title):
                    continue
                seen_ids.add(vid)
                vtext = str(it.get("viewCountText", {}).get("simpleText", "0"))
                views = _parse_views(vtext)
                channel = _extract_channel(it)
                length_txt = str(it.get("lengthText", {}).get("simpleText", ""))
                is_short = length_txt.startswith("0:") or "#short" in title.lower()
                fmt = "short" if is_short else "long"
                url = f"https://www.youtube.com/shorts/{vid}" if is_short else f"https://www.youtube.com/watch?v={vid}"
                discovered.append(
                    DiscoveredVideo(
                        channel=channel,
                        video_id=vid,
                        title=title,
                        url=url,
                        views=views,
                        format_type=fmt,
                        outlier_score=2.5 if views >= 5000 else 1.8,
                        is_rising_or_new=True,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("scrapetube.get_search failed for %s: %s", kw, exc)
    return discovered


def attach_transcripts(videos: list[DiscoveredVideo], max_videos: int = 3) -> None:
    """Attach public transcripts to top videos where available."""
    try:
        ytt = YouTubeTranscriptApi()
        for v in videos[:max_videos]:
            if not v.video_id:
                continue
            try:
                snippets = ytt.fetch(v.video_id)
                v.transcript_excerpt = " ".join(s.text for s in snippets[:25])[:1000]
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
