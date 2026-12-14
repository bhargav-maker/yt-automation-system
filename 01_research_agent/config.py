"""Configuration for 01_research_agent (forces .env override so fresh keys always apply)."""

from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(".env", override=True)


class ResearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    omniroute_base_url: str = ""
    omniroute_api_key: str = ""
    llm_model_research: str = "openrouter/free"

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    database_url: str = ""

    niche_keywords: list[str] = Field(
        default_factory=lambda: [
            "AI video editing",
            "AI coding agents",
            "new GitHub AI repo",
            "robotics AI 2026",
            "Indian tech AI tools",
        ]
    )
    starter_channels: list[str] = Field(
        default_factory=lambda: [
            "vaibhavsisinty",
            "VenomsTechAI",
            "Yourivanhofwegen",
            "matthew_berman",
            "nicksaraev",
            "aliabdaal",
            "Techplusaivideos",
            "TechPlusGadgetsyt",
            "CodeWithHarry",
            "rachitsingh",
            "ImanGadzhi",
            "iamAImaster",
            "AyushmanPandita",
            "dheerajmehra",
            "dhavalkataria1211",
            "luvsankhla",
            "jasoncooperson",
            "ezsnippat",
        ]
    )
    min_channels_for_topic: int = 2
    outlier_threshold: float = 2.0
    data_dir: Path = Path("01_research_agent/data")


@lru_cache
def get_research_settings() -> ResearchSettings:
    load_dotenv(".env", override=True)
    return ResearchSettings()
