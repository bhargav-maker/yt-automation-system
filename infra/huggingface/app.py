"""Hugging Face Space entry point running 01_research_agent Live MJPEG UI + Telegram Bot + 24/7 loop."""

import asyncio
import importlib
import logging
import os
import sys
import threading
import time
from pathlib import Path
import gradio as gr
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))

agent_mod = importlib.import_module("01_research_agent.agent")
models_mod = importlib.import_module("01_research_agent.models")
notifier_mod = importlib.import_module("01_research_agent.notifier")
web_ui_mod = importlib.import_module("01_research_agent.web_ui")

ResearchAgent = agent_mod.ResearchAgent
ResearchDecision = models_mod.ResearchDecision
run_telegram_bot = notifier_mod.run_telegram_bot
send_alert = notifier_mod.send_alert
research_fastapi_app = web_ui_mod.app

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hf_space")

research_fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _start_background_services() -> None:
    if os.getenv("TELEGRAM_BOT_TOKEN"):
        threading.Thread(target=run_telegram_bot, daemon=True).start()
        logger.info("Started Telegram Bot background thread.")

    def _daemon_loop():
        ag = ResearchAgent()
        while True:
            try:
                pkg = ag.run_autonomous_scan()
                if pkg.decision == ResearchDecision.TRIGGER:
                    asyncio.run(send_alert(pkg))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Daemon cycle error: %s", exc)
            time.sleep(4 * 3600)

    threading.Thread(target=_daemon_loop, daemon=True).start()


_start_background_services()

try:
    import spaces  # type: ignore
    _gpu_dec = spaces.GPU
except Exception:  # noqa: BLE001
    def _gpu_dec(fn):
        return fn


@_gpu_dec
def _gpu_ping() -> str:
    return "ZeroGPU ready"


with gr.Blocks(title="YT Automation Agent 1") as demo:
    gr.Markdown(
        "# YT Automation — Agent 1 (Research)\n"
        "- Live MJPEG Stream: `/api/stream.mjpg`\n"
        "- Chat API: `/api/chat`\n"
        "- Playlist Chart API: `/api/latest`"
    )
    gpu_btn = gr.Button("Check ZeroGPU")
    gpu_out = gr.Textbox(label="Status")
    gpu_btn.click(_gpu_ping, outputs=gpu_out)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", prevent_thread_lock=True, ssr_mode=False)
    if getattr(demo, "app", None) is not None:
        demo.app.router.routes[0:0] = list(research_fastapi_app.router.routes)
        logger.info("Mounted 01_research_agent FastAPI routes at front of Gradio app.")
    while True:
        time.sleep(60)
