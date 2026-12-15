"""Typed data contracts for 01_research_agent."""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, Field


class ResearchDecision(str, Enum):
    TRIGGER = "TRIGGER"
    WAIT = "WAIT"


class UserDecisionState(str, Enum):
    PENDING_USER_DECISION = "PENDING_USER_DECISION"
    MAKE_IT = "MAKE_IT"
    SKIPPED = "SKIPPED"
    WAIT_APPROVAL = "WAIT_APPROVAL"


RecommendedFormat = Literal["short", "long", "both"]


class DiscoveredVideo(BaseModel):
    channel: str
    video_id: str
    title: str
    url: str
    views: int = 0
    format_type: Literal["short", "long"] = "long"
    outlier_score: float = 1.0
    is_rising_or_new: bool = False
    transcript_excerpt: str = ""


class SourceItem(BaseModel):
    title: str
    url: str
    source_type: str = "web"  # github | hackernews | huggingface | web | instagram
    key_facts: list[str] = Field(default_factory=list)


class ResearchPackage(BaseModel):
    topic_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    handoff_stage: str = "agent_1_research"
    decision: ResearchDecision
    user_decision: UserDecisionState = UserDecisionState.PENDING_USER_DECISION
    topic: str = ""
    competitor_trigger_video: str = ""
    reason: str = ""
    booming_override: bool = False
    recommended_format: RecommendedFormat = "long"
    youtube_validated: bool = False
    discovered_channels: list[str] = Field(default_factory=list)
    videos: list[DiscoveredVideo] = Field(default_factory=list)
    sources: list[SourceItem] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list)
    content_gaps: list[str] = Field(default_factory=list)
    interesting_hooks: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
