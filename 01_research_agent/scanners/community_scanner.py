"""Community & tech trend scanner (GitHub, Hacker News, Hugging Face, Web) after YouTube validation."""

import logging
import httpx
from duckduckgo_search import DDGS
from ..models import SourceItem

logger = logging.getLogger("research_agent.community")


def fetch_community_sources(topic: str, max_items: int = 6) -> list[SourceItem]:
    """Gather GitHub repos, Hacker News threads, and web docs for a YouTube-validated topic."""
    sources: list[SourceItem] = []

    # 1. GitHub Repositories
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(
                "https://api.github.com/search/repositories",
                params={"q": topic, "sort": "stars", "per_page": 3},
                headers={"Accept": "application/vnd.github+json"},
            )
            if r.status_code == 200:
                for repo in r.json().get("items", []):
                    sources.append(
                        SourceItem(
                            title=repo.get("full_name", ""),
                            url=repo.get("html_url", ""),
                            source_type="github",
                            key_facts=[
                                f"Stars: {repo.get('stargazers_count', 0)}",
                                repo.get("description") or "",
                            ],
                        )
                    )
    except Exception as exc:  # noqa: BLE001
        logger.debug("GitHub search skipped: %s", exc)

    # 2. Hugging Face Daily Papers (AI breakthroughs)
    try:
        with httpx.Client(timeout=8.0) as client:
            r = client.get("https://huggingface.co/api/daily_papers")
            if r.status_code == 200:
                kw = topic.lower().split()[0]
                for paper in r.json()[:10]:
                    p = paper.get("paper", {})
                    title = p.get("title", "")
                    if kw in title.lower():
                        sources.append(
                            SourceItem(
                                title=title,
                                url=f"https://huggingface.co/papers/{p.get('id', '')}",
                                source_type="huggingface",
                                key_facts=[p.get("summary", "")[:220]],
                            )
                        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("HF papers skipped: %s", exc)

    # 3. Web / Reddit / Hacker News via DuckDuckGo
    try:
        with DDGS() as ddgs:
            for res in ddgs.text(f"{topic} github OR reddit OR news.ycombinator.com", max_results=4):
                sources.append(
                    SourceItem(
                        title=res.get("title", ""),
                        url=res.get("href", ""),
                        source_type="web",
                        key_facts=[res.get("body", "")],
                    )
                )
    except Exception as exc:  # noqa: BLE001
        logger.debug("DDGS community search skipped: %s", exc)

    return sources[:max_items]
