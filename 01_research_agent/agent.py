"""Core 01_research_agent: Competitor-first scroll -> 20-25 YouTube validation -> strict booming gate."""

from datetime import datetime, timezone
import json
import logging
from typing import Any, Callable
import httpx

from .broadcaster import log_activity
from .config import ResearchSettings, get_research_settings
from .models import (
    DiscoveredVideo,
    RecommendedFormat,
    ResearchDecision,
    ResearchPackage,
    SourceItem,
    UserDecisionState,
)
from .scanners.browser_eyes import scroll_public_feeds
from .scanners.community_scanner import fetch_community_sources
from .scanners.youtube_scanner import (
    attach_transcripts,
    auto_discover_youtube_topics,
    scroll_channel_videos,
)

logger = logging.getLogger("research_agent.core")

_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "your",
    "how", "why", "what", "best", "new", "2025", "2026", "in", "to", "of", "a", "an",
}


def _default_llm_fn(settings: ResearchSettings, prompt: str, system_prompt: str = "") -> str:
    base_url = (settings.omniroute_base_url or settings.openrouter_base_url).rstrip("/")
    api_key = (settings.omniroute_api_key or settings.openrouter_api_key).strip()
    if not api_key and not settings.omniroute_base_url:
        return "{}"
    sys_msg = system_prompt or (
        "You are Agent 1 (YouTube Research Agent) for a Coding, Tech, AI & Robotics channel. "
        "Decide recommended_format ('short', 'long', or 'both'), and output strict JSON with keys: "
        "recommended_format, trends, content_gaps, interesting_hooks, recommendations."
    )
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {
        "model": settings.llm_model_research,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }
    try:
        log_activity("Calling OpenRouter LLM", settings.llm_model_research)
        with httpx.Client(timeout=45.0) as client:
            r = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM fallback used (%s)", exc)
        return "{}"


def _safe_json(text: str) -> dict[str, Any]:
    try:
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e != -1 and e > s:
            return json.loads(text[s : e + 1])
    except Exception:  # noqa: BLE001
        pass
    return {}


def _extract_topic_query(title: str) -> str:
    words = [w.strip(".,:!?()[]|-\"'") for w in title.split()]
    clean = [w for w in words if len(w) >= 2 and w.lower() not in _STOPWORDS]
    return " ".join(clean[:4]) if clean else title


class ResearchAgent:
    def __init__(
        self,
        settings: ResearchSettings | None = None,
        llm_fn: Callable[..., str] | None = None,
        youtube_scroll_fn: Callable[[str, str, int], list[DiscoveredVideo]] | None = None,
        discover_fn: Callable[[list[str], int], list[DiscoveredVideo]] | None = None,
        community_fn: Callable[[str, int], list[SourceItem]] | None = None,
        browser_fn: Callable[[str, int], list[SourceItem]] | None = None,
    ) -> None:
        self.settings = settings or get_research_settings()
        self.llm_fn = llm_fn or _default_llm_fn
        self.youtube_scroll_fn = youtube_scroll_fn or scroll_channel_videos
        self.discover_fn = discover_fn or auto_discover_youtube_topics
        self.community_fn = community_fn or fetch_community_sources
        self.browser_fn = browser_fn or scroll_public_feeds
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = self.settings.data_dir / "history.json"
        self.latest_file = self.settings.data_dir / "latest_research.json"
        self.topics_file = self.settings.data_dir / "topics.json"
        self.handoffs_file = self.settings.data_dir / "handoffs.json"

    def _load_history(self) -> list[str]:
        if self.history_file.exists():
            try:
                return json.loads(self.history_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return []
        return []

    def _save_history(self, topic: str) -> None:
        hist = self._load_history()
        norm = topic.strip().lower()
        if norm and norm not in hist:
            hist.append(norm)
            self.history_file.write_text(json.dumps(hist, indent=2), encoding="utf-8")

    def _is_already_covered(self, topic: str) -> bool:
        words = {w.strip(".,:!?()[]") for w in topic.lower().split() if len(w) >= 2} - _STOPWORDS
        for hist in self._load_history():
            h_words = {w.strip(".,:!?()[]") for w in hist.split() if len(w) >= 2} - _STOPWORDS
            if topic.strip().lower() in hist or hist in topic.strip().lower():
                return True
            if len(words & h_words) >= 2:
                return True
        return False

    def list_topics(self) -> list[ResearchPackage]:
        items: list[ResearchPackage] = []
        if self.topics_file.exists():
            try:
                raw = json.loads(self.topics_file.read_text(encoding="utf-8"))
                items = [ResearchPackage.model_validate(x) for x in raw]
            except Exception:  # noqa: BLE001
                items = []
        if not items and self.latest_file.exists():
            try:
                pkg = ResearchPackage.model_validate_json(self.latest_file.read_text(encoding="utf-8"))
                if pkg.decision == ResearchDecision.TRIGGER:
                    items = [pkg]
            except Exception:  # noqa: BLE001
                pass
        return items

    def _save_topics_list(self, items: list[ResearchPackage]) -> None:
        self.topics_file.write_text(
            json.dumps([x.model_dump() for x in items[:25]], indent=2),
            encoding="utf-8",
        )

    def _upsert_topic(self, pkg: ResearchPackage) -> None:
        items = [x for x in self.list_topics() if x.topic_id != pkg.topic_id]
        items.insert(0, pkg)
        self._save_topics_list(items)

    def get_topic(self, topic_id: str) -> ResearchPackage | None:
        for item in self.list_topics():
            if item.topic_id == topic_id:
                return item
        return None

    def _record_handoff(self, pkg: ResearchPackage) -> None:
        handoffs: list[dict] = []
        if self.handoffs_file.exists():
            try:
                handoffs = json.loads(self.handoffs_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                handoffs = []
        handoffs = [h for h in handoffs if h.get("topic_id") != pkg.topic_id]
        handoffs.insert(
            0,
            {
                "topic_id": pkg.topic_id,
                "topic": pkg.topic,
                "format": pkg.recommended_format,
                "from_agent": "01_research_agent",
                "to_agent": "02_competitor_script_agent",
                "status": "QUEUED_IN_AGENT_2",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.handoffs_file.write_text(json.dumps(handoffs[:25], indent=2), encoding="utf-8")

    def get_pipeline_state(self) -> dict:
        handoffs: list[dict] = []
        if self.handoffs_file.exists():
            try:
                handoffs = json.loads(self.handoffs_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                handoffs = []
        active_handoff = handoffs[0] if handoffs else None
        topics = self.list_topics()
        pending_count = sum(1 for t in topics if t.user_decision == UserDecisionState.PENDING_USER_DECISION)
        approved_count = sum(1 for t in topics if t.user_decision == UserDecisionState.MAKE_IT)
        nodes = [
            {"id": 1, "name": "Agent 1: Research", "status": "active", "detail": f"{len(topics)} topics ({pending_count} pending)"},
            {"id": 2, "name": "Agent 2: Script & Hooks", "status": "active" if active_handoff else "idle", "detail": active_handoff["topic"] if active_handoff else "Waiting for approved topic"},
            {"id": 3, "name": "Agent 3: Viral Hooks & Skills", "status": "queued" if active_handoff else "idle", "detail": "Runs alongside Agent 2" if active_handoff else "Standby"},
            {"id": 4, "name": "Agent 4: Voice & Avatar", "status": "idle", "detail": "Waits for Agent 2 + Agent 3"},
            {"id": 5, "name": "Agent 5: Video Editor", "status": "idle", "detail": "FFmpeg + Motion Graphics"},
            {"id": 6, "name": "Agent 6: SEO & Thumbnails", "status": "idle", "detail": "Titles, Tags & A/B Thumbs"},
            {"id": 7, "name": "Agent 7: Analytics & Trends", "status": "idle", "detail": "Post-publish feedback"},
            {"id": 8, "name": "Agent 8: Orchestrator & Publish", "status": "idle", "detail": "Final approval & upload"},
        ]
        return {"nodes": nodes, "handoffs": handoffs[:10], "approved_count": approved_count, "pending_count": pending_count}

    def set_user_decision(
        self, decision: UserDecisionState, topic_id: str | None = None
    ) -> ResearchPackage | None:
        pkg = self.get_topic(topic_id) if topic_id else None
        if pkg is None and self.latest_file.exists():
            latest = ResearchPackage.model_validate_json(self.latest_file.read_text(encoding="utf-8"))
            if not topic_id or latest.topic_id == topic_id:
                pkg = latest
        if pkg is None:
            return None
        pkg.user_decision = decision
        if decision == UserDecisionState.MAKE_IT:
            pkg.handoff_stage = "agent_2_script"
            self._record_handoff(pkg)
            log_activity("Handed off to Agent 2 (Script)", pkg.topic)
        elif decision == UserDecisionState.SKIPPED:
            pkg.handoff_stage = "skipped"
            log_activity("Topic skipped by user", pkg.topic)
        else:
            pkg.handoff_stage = "waiting"
            log_activity("Topic set to WAIT", pkg.topic)

        self._upsert_topic(pkg)
        if self.latest_file.exists():
            try:
                cur_latest = ResearchPackage.model_validate_json(self.latest_file.read_text(encoding="utf-8"))
                if cur_latest.topic_id == pkg.topic_id or not topic_id:
                    self.latest_file.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
            except Exception:  # noqa: BLE001
                self.latest_file.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
        else:
            self.latest_file.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
        return pkg

    def _decide_format(self, topic: str, videos: list[DiscoveredVideo]) -> RecommendedFormat:
        low = topic.lower()
        has_short = any(v.format_type == "short" for v in videos)
        has_long = any(v.format_type == "long" for v in videos)
        if has_short and has_long:
            return "both"
        if any(k in low for k in ("github", "skill", "repo", "library", "plugin", "editing")) and "how to" not in low:
            return "both"
        if has_short and not has_long:
            return "short"
        return "long"

    def _synthesize(
        self,
        topic: str,
        videos: list[DiscoveredVideo],
        sources: list[SourceItem],
        booming: bool,
        reason: str,
        competitor_trigger_video: str = "",
    ) -> ResearchPackage:
        fmt_default = self._decide_format(topic, videos)
        prompt = (
            f"Topic: {topic}\nCompetitor Trigger: {competitor_trigger_video}\n"
            f"Booming: {booming} ({reason})\n"
            f"YouTube Videos ({len(videos)}): {[v.model_dump() for v in videos[:8]]}\n"
            f"Community Sources: {[s.model_dump() for s in sources[:5]]}\n"
            "Return JSON with keys: recommended_format ('short'|'long'|'both'), "
            "trends, content_gaps, interesting_hooks, recommendations."
        )
        raw = self.llm_fn(self.settings, prompt)
        parsed = _safe_json(raw)
        rec_fmt = parsed.get("recommended_format", fmt_default)
        if rec_fmt not in ("short", "long", "both"):
            rec_fmt = fmt_default

        channels = sorted({v.channel for v in videos if v.channel})
        pkg = ResearchPackage(
            decision=ResearchDecision.TRIGGER,
            user_decision=UserDecisionState.PENDING_USER_DECISION,
            topic=topic,
            competitor_trigger_video=competitor_trigger_video,
            reason=reason,
            booming_override=booming,
            recommended_format=rec_fmt,
            youtube_validated=len(videos) > 0,
            discovered_channels=channels,
            videos=videos[:25],
            sources=sources,
            trends=parsed.get("trends") or [f"Active YouTube creator momentum on {topic}"],
            content_gaps=parsed.get("content_gaps")
            or ["Hands-on setup, real benchmark, and reverse-engineering missing in current videos"],
            interesting_hooks=parsed.get("interesting_hooks")
            or [f"Multiple creators just posted about {topic}—here is what they all missed."],
            recommendations=parsed.get("recommendations")
            or [f"Produce as '{rec_fmt}' format with real repo/tool demo."],
        )
        self._save_history(topic)
        self._upsert_topic(pkg)
        self.latest_file.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
        log_activity("Research completed", f"TRIGGER: {topic} ({len(videos)} videos)")
        return pkg

    def run_autonomous_scan(self) -> ResearchPackage:
        """Competitor-first: scroll 18 channels -> search 20-25 YT videos -> strict booming gate."""
        log_activity("Step 1: Scanning your 18 competitor channels")
        competitor_videos: list[DiscoveredVideo] = []
        for ch in self.settings.starter_channels:
            competitor_videos.extend(self.youtube_scroll_fn(ch, "videos", 3))
            competitor_videos.extend(self.youtube_scroll_fn(ch, "shorts", 3))

        candidates = [
            v for v in competitor_videos
            if not self._is_already_covered(v.title)
        ]
        # Sort by outlier_score / views so top recent competitor videos are checked first
        candidates.sort(key=lambda v: (v.outlier_score, v.views), reverse=True)

        best_pool: list[DiscoveredVideo] = []
        best_topic = ""
        best_trigger = ""
        min_channels = max(self.settings.min_channels_for_topic, 3)

        log_activity("Step 2: Checking YouTube across 20-25 videos per candidate")
        for cand in candidates[:5]:
            query = _extract_topic_query(cand.title)
            if not query:
                continue
            yt_pool = self.discover_fn([query], 25)
            # Combine competitor video + discovered YouTube pool
            combined = [cand] + [v for v in yt_pool if v.video_id != cand.video_id]
            unique_channels = len({v.channel for v in combined if v.channel})
            if unique_channels >= min_channels and len(combined) > len(best_pool):
                best_pool = combined[:25]
                best_topic = query
                best_trigger = f"{cand.channel}: {cand.title} ({cand.url})"

        if not best_pool:
            pkg = ResearchPackage(
                decision=ResearchDecision.WAIT,
                user_decision=UserDecisionState.WAIT_APPROVAL,
                reason="No booming topic found across competitor channels + 20-25 YouTube videos yet.",
                youtube_validated=False,
            )
            self.latest_file.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")
            log_activity("Scan finished: WAIT", pkg.reason)
            return pkg

        attach_transcripts(best_pool, max_videos=5)
        sources = self.community_fn(best_topic, 6) + self.browser_fn(best_topic, 4)
        unique_cnt = len({v.channel for v in best_pool if v.channel})
        reason = f"Booming across {unique_cnt} channels ({len(best_pool)} YouTube videos collected)"
        return self._synthesize(
            best_topic, best_pool, sources, booming=True, reason=reason, competitor_trigger_video=best_trigger
        )

    def run_manual_topic(self, topic: str) -> ResearchPackage:
        """Immediate deep research when user asks to research a specific topic."""
        log_activity("Researching user topic (20-25 YT videos)", topic)
        videos = self.discover_fn([topic], 25)
        attach_transcripts(videos, max_videos=5)
        sources = self.community_fn(topic, 6) + self.browser_fn(topic, 4)
        return self._synthesize(
            topic=topic,
            videos=videos[:25],
            sources=sources,
            booming=True,
            reason=f"Requested by you ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        )
