"""CLI & 24/7 loop for 01_research_agent."""

import argparse
import asyncio
import logging
import time

from .agent import ResearchAgent
from .models import ResearchDecision
from .notifier import run_telegram_bot, send_alert

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("research_agent.cli")


def main() -> None:
    parser = argparse.ArgumentParser(description="01_research_agent CLI")
    parser.add_argument("--scan", action="store_true", help="Run one autonomous scroll scan")
    parser.add_argument("--manual", type=str, default="", help="Research a manual topic")
    parser.add_argument("--bot", action="store_true", help="Run interactive Telegram Bot")
    parser.add_argument("--daemon", action="store_true", help="Run 24/7 scheduled scan loop")
    parser.add_argument("--interval-minutes", type=int, default=240, help="Scan interval for --daemon")
    args = parser.parse_args()

    agent = ResearchAgent()

    if args.bot:
        logger.info("Starting Telegram Bot for 01_research_agent...")
        run_telegram_bot()
        return

    if args.manual:
        pkg = agent.run_manual_topic(args.manual)
        print(pkg.model_dump_json(indent=2))
        asyncio.run(send_alert(pkg))
        return

    if args.daemon:
        logger.info("Starting 24/7 autonomous research loop (every %d mins)...", args.interval_minutes)
        while True:
            pkg = agent.run_autonomous_scan()
            logger.info("Scan result: %s (%s)", pkg.decision.value, pkg.topic or pkg.reason)
            if pkg.decision == ResearchDecision.TRIGGER:
                asyncio.run(send_alert(pkg))
            time.sleep(max(args.interval_minutes, 1) * 60)

    # Default: single scan
    pkg = agent.run_autonomous_scan()
    print(pkg.model_dump_json(indent=2))
    if pkg.decision == ResearchDecision.TRIGGER:
        asyncio.run(send_alert(pkg))


if __name__ == "__main__":
    main()
