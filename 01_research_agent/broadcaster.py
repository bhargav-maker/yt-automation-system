"""Live broadcast state, status frame renderer, and Playwright screenshot capture."""

from datetime import datetime, timezone
import json
from pathlib import Path

DATA_DIR = Path("01_research_agent/data")
STATUS_FILE = DATA_DIR / "live_status.json"
SCREEN_FILE = DATA_DIR / "live_screen.png"


def _render_fallback_frame(step: str, detail: str, log_lines: list[str]) -> None:
    """Render a crisp live status PNG frame if Playwright hasn't captured a browser frame yet."""
    try:
        from PIL import Image, ImageDraw  # type: ignore

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (1280, 720), color=(11, 15, 25))
        draw = ImageDraw.Draw(img)
        draw.rectangle([24, 24, 1256, 696], outline=(56, 189, 248), width=2)
        draw.text((48, 48), "AGENT 1 — LIVE BROADCAST STREAM", fill=(56, 189, 248))
        draw.text((48, 100), f"NOW: {step[:90]}", fill=(253, 224, 71))
        if detail:
            draw.text((48, 140), f"DETAIL: {detail[:95]}", fill=(226, 232, 240))
        y = 210
        for line in log_lines[-14:]:
            draw.text((48, y), line[:110], fill=(148, 163, 184))
            y += 30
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
    if render_frame and not SCREEN_FILE.exists():
        _render_fallback_frame(step, detail, state["log"])


def get_live_status() -> dict:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"current_step": "Idle (ready)", "detail": "", "log": []}
