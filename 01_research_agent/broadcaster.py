"""Live broadcast state, status frame renderer, and Playwright screenshot capture."""

from datetime import datetime, timezone
import json
from pathlib import Path

DATA_DIR = Path("01_research_agent/data")
STATUS_FILE = DATA_DIR / "live_status.json"
SCREEN_FILE = DATA_DIR / "live_screen.png"
PW_STAMP_FILE = DATA_DIR / ".pw_frame_ts"


def mark_playwright_frame() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PW_STAMP_FILE.write_text(str(datetime.now(timezone.utc).timestamp()), encoding="utf-8")


def _has_recent_playwright_frame(max_age_sec: float = 8.0) -> bool:
    if not SCREEN_FILE.exists() or not PW_STAMP_FILE.exists():
        return False
    try:
        ts = float(PW_STAMP_FILE.read_text(encoding="utf-8").strip())
        return (datetime.now(timezone.utc).timestamp() - ts) < max_age_sec
    except Exception:  # noqa: BLE001
        return False


def _render_fallback_frame(step: str, detail: str, log_lines: list[str]) -> None:
    """Render a crisp live status PNG frame so the broadcast stream is never blank."""
    try:
        from PIL import Image, ImageDraw  # type: ignore

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (1280, 720), color=(11, 15, 25))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 1260, 700], outline=(56, 189, 248), width=2)
        draw.rectangle([20, 20, 1260, 82], fill=(15, 23, 42))
        utc_now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        draw.text((44, 42), f"LIVE  AGENT 1 — YOUTUBE RESEARCH & PIPELINE STREAM   |   {utc_now}", fill=(56, 189, 248))
        draw.rectangle([40, 102, 1240, 182], fill=(17, 24, 39), outline=(30, 41, 59), width=1)
        draw.text((56, 114), f"NOW: {step[:95]}", fill=(253, 224, 71))
        if detail:
            draw.text((56, 146), f"DETAIL: {detail[:100]}", fill=(226, 232, 240))
        draw.text((44, 204), "RECENT ACTIVITY LOG:", fill=(52, 211, 153))
        y = 234
        for line in log_lines[-13:]:
            draw.text((44, y), line[:115], fill=(148, 163, 184))
            y += 32
        img.save(SCREEN_FILE, format="PNG")
    except Exception:  # noqa: BLE001
        pass


def log_activity(step: str, detail: str = "", render_frame: bool = True) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state = {"current_step": step, "detail": detail, "updated_at": datetime.now(timezone.utc).isoformat(), "log": []}
    if STATUS_FILE.exists():
        try:
            old = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            state["log"] = old.get("log", [])[-24:]
        except Exception:  # noqa: BLE001
            pass
    ts = datetime.now().strftime("%H:%M:%S")
    state["log"].append(f"[{ts}] {step}" + (f" — {detail}" if detail else ""))
    STATUS_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if render_frame and not _has_recent_playwright_frame():
        _render_fallback_frame(step, detail, state["log"])


def get_live_status() -> dict:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"current_step": "Idle (ready)", "detail": "", "log": []}
