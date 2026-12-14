"""Playwright browser eyes with live broadcast screenshot capture."""

import logging
from ..broadcaster import SCREEN_FILE, log_activity
from ..models import SourceItem

logger = logging.getLogger("research_agent.browser_eyes")


def scroll_public_feeds(query: str, max_items: int = 5) -> list[SourceItem]:
    """Use headless Chromium via Playwright to scroll YouTube & capture live broadcast frames."""
    items: list[SourceItem] = []
    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        log_activity("Opening Browser Eyes on YouTube", query)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}", timeout=15000)
            page.wait_for_timeout(1200)
            SCREEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(SCREEN_FILE))
            page.mouse.wheel(0, 1200)
            page.wait_for_timeout(1000)
            page.screenshot(path=str(SCREEN_FILE))
            titles = page.locator("a#video-title").all_inner_texts()
            for t in titles[:max_items]:
                if t.strip():
                    items.append(SourceItem(title=t.strip(), url="https://www.youtube.com", source_type="youtube_feed"))
            browser.close()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Playwright browser eyes skipped/unavailable: %s", exc)
    return items
