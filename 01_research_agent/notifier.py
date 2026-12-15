"""Telegram Bot with Voice Transcription (faster-whisper), Strict Greeting Guard, Channel Lookup & Make/Skip/Wait."""

import asyncio
import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Any
from dotenv import set_key
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from .agent import ResearchAgent, _default_llm_fn, _safe_json
from .broadcaster import SCREEN_FILE, get_live_status
from .config import ResearchSettings, get_research_settings
from .models import ResearchDecision, ResearchPackage, UserDecisionState
from .scanners.youtube_scanner import scroll_channel_videos

logger = logging.getLogger("research_agent.telegram")

CHANNEL_ALIASES: dict[str, str] = {
    "vaibhav": "vaibhavsisinty",
    "sisinty": "vaibhavsisinty",
    "venom": "VenomsTechAI",
    "youri": "Yourivanhofwegen",
    "hofwegen": "Yourivanhofwegen",
    "matthew": "matthew_berman",
    "berman": "matthew_berman",
    "nick": "nicksaraev",
    "saraev": "nicksaraev",
    "ali": "aliabdaal",
    "abdaal": "aliabdaal",
    "tech plus ai": "Techplusaivideos",
    "tech plus gadget": "TechPlusGadgetsyt",
    "harry": "CodeWithHarry",
    "codewithharry": "CodeWithHarry",
    "rachit": "rachitsingh",
    "iman": "ImanGadzhi",
    "gadzhi": "ImanGadzhi",
    "ai master": "iamAImaster",
    "ayushman": "AyushmanPandita",
    "dheeraj": "dheerajmehra",
    "dhaval": "dhavalkataria1211",
    "kataria": "dhavalkataria1211",
    "luv": "luvsankhla",
    "sankhla": "luvsankhla",
    "jason": "jasoncooperson",
    "cooperson": "jasoncooperson",
    "ezsnippet": "ezsnippat",
    "neeraj": "ezsnippat",
}

_GREETING_RE = re.compile(
    r"^(hi|hello|hey|yo|good\s*(morning|evening|night|afternoon)|hi\s*sir|hello\s*sir|hey\s*sir|how\s*are\s*you|what'?s\s*up|ok|okay|thanks|thank\s*you)[\s!?.]*$",
    re.IGNORECASE,
)

_whisper_model = None


def _decode_audio_16k(audio_path: str):
    """Decode WAV/OGG/MP3 into 16kHz mono float32 numpy array without PyAV metadata_errors bug."""
    import numpy as np  # type: ignore

    p = str(audio_path)
    if p.lower().endswith(".wav"):
        import wave

        with wave.open(p, "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr != 16000 and len(arr) > 0:
            x_old = np.linspace(0, 1, len(arr), endpoint=False)
            x_new = np.linspace(0, 1, int(len(arr) * 16000 / sr), endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return arr

    import av  # type: ignore

    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    with av.open(p, mode="r") as container:
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                chunks.append(out_frame.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def transcribe_audio_file(audio_path: str) -> str:
    """Transcribe a Telegram voice note locally using free faster-whisper."""
    global _whisper_model
    from faster_whisper import WhisperModel  # type: ignore

    if _whisper_model is None:
        _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    audio_input = _decode_audio_16k(str(audio_path))
    segments, _ = _whisper_model.transcribe(audio_input)
    return " ".join(s.text.strip() for s in segments).strip()


def _persist_chat_id(chat_id: str) -> None:
    env_path = Path(".env")
    if env_path.exists():
        set_key(str(env_path), "TELEGRAM_CHAT_ID", str(chat_id))


def _menu_keyboard(topic_id: str = "") -> InlineKeyboardMarkup:
    suf = f":{topic_id}" if topic_id else ""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Make It", callback_data=f"make_it{suf}"),
                InlineKeyboardButton("❌ Don't Make", callback_data=f"skip_it{suf}"),
                InlineKeyboardButton("⏳ Wait", callback_data=f"wait_it{suf}"),
            ],
            [
                InlineKeyboardButton("🔍 Scan Competitors", callback_data="scan"),
                InlineKeyboardButton("📊 Playlist (25)", callback_data="playlist"),
                InlineKeyboardButton("📺 Live Screen", callback_data="screen"),
            ],
        ]
    )


def format_playlist_chart(pkg: ResearchPackage) -> str:
    if pkg.decision == ResearchDecision.WAIT:
        return (
            f"⏳ *Agent 1 Status: WAIT*\n{pkg.reason}\n\n"
            "Chat naturally (e.g. *'Go to Vaibhav channel and see newest video'* or *'Did you find any topic?'*)."
        )

    lines = [
        "Hi sir! *Agent 1 (Research)* found a topic:",
        f"🎯 *Topic:* {pkg.topic}",
        f"🎬 *Format:* `{pkg.recommended_format.upper()}` | Status: `{pkg.user_decision.value}`",
        f"📈 *Why:* _{pkg.reason}_",
    ]
    if pkg.competitor_trigger_video:
        lines.append(f"🔥 *Competitor Trigger:* {pkg.competitor_trigger_video}")

    lines.append("")
    lines.append(f"📺 *YouTube Playlist Chart ({len(pkg.videos)} videos):*")
    for i, v in enumerate(pkg.videos[:10], start=1):
        views_str = f"{v.views:,} views" if v.views else "New"
        badge = "Short" if v.format_type == "short" else "Long"
        safe_title = v.title.replace("[", "(").replace("]", ")")[:60]
        lines.append(f"{i}. [{safe_title}]({v.url}) — `{badge}` · {views_str} · _{v.channel}_")

    if pkg.sources:
        lines.append("")
        lines.append("🔗 *GitHub / Community Links:*")
        for s in pkg.sources[:3]:
            safe_st = s.title.replace("[", "(").replace("]", ")")[:55]
            lines.append(f"• [{safe_st}]({s.url})")

    lines.append("")
    lines.append("Choose: *Make It*, *Don't Make*, or *Wait* below.")
    return "\n".join(lines)


def classify_user_intent(
    user_message: str, settings: ResearchSettings, latest_summary: str, llm_fn=None
) -> dict[str, Any]:
    """Strict pre-LLM greeting/channel guard + OpenRouter LLM intent classification."""
    txt = (user_message or "").strip()
    low = txt.lower()

    # 1. Strict guard: greetings & casual check-ins NEVER trigger YouTube search
    if _GREETING_RE.match(low) or len(low) <= 3:
        return {
            "intent": "CHAT",
            "channel_handle": "",
            "topic": "",
            "reply": f"Hi sir! I am doing great and watching your 18 channels. {latest_summary}",
        }

    # 2. Explicit channel lookup (e.g., "Go to Vaibhav's channel and see the newest video")
    for alias, handle in CHANNEL_ALIASES.items():
        if alias in low and any(w in low for w in ("channel", "newest", "latest", "video", "short", "check", "go to", "see")):
            return {"intent": "CHECK_CHANNEL", "channel_handle": handle, "topic": "", "reply": ""}

    # 3. Status questions
    if any(q in low for q in ("did you find", "any topic", "any new", "status", "what are you doing", "what happened")):
        return {"intent": "STATUS_QUERY", "channel_handle": "", "topic": "", "reply": latest_summary}

    if any(w in low for w in ("screen", "broadcast", "live stream", "live video", "stream")):
        return {"intent": "SHOW_SCREEN", "channel_handle": "", "topic": "", "reply": ""}

    if "playlist" in low or "chart" in low:
        return {"intent": "SHOW_PLAYLIST", "channel_handle": "", "topic": "", "reply": ""}

    if low in ("scan", "scan now", "check competitors", "scan competitors"):
        return {"intent": "RUN_SCAN", "channel_handle": "", "topic": "", "reply": ""}

    # 4. Ask OpenRouter LLM for nuanced natural-language messages
    fn = llm_fn or _default_llm_fn
    sys_prompt = (
        "You are an intent classifier for a YouTube Research Assistant. "
        "Return ONLY strict JSON with keys: "
        "intent ('STATUS_QUERY' | 'CHECK_CHANNEL' | 'RUN_SCAN' | 'RESEARCH_TOPIC' | 'SHOW_PLAYLIST' | 'SHOW_SCREEN' | 'CHAT'), "
        "channel_handle (string), topic (string, ONLY if user explicitly wants to research a tech/AI/coding topic), "
        "reply (friendly 1-2 sentence reply if CHAT or STATUS_QUERY). "
        "NEVER classify greetings, complaints, or status questions as RESEARCH_TOPIC."
    )
    raw = fn(settings, f"Status: {latest_summary}\nUser: {txt}", sys_prompt)
    parsed = _safe_json(raw)
    if parsed.get("intent"):
        return parsed

    return {"intent": "CHAT", "channel_handle": "", "topic": "", "reply": f"Got it sir! {latest_summary}"}


def _load_chat_memory(agent: ResearchAgent) -> list[dict[str, str]]:
    mem_file = agent.settings.data_dir / "chat_memory.json"
    if mem_file.exists():
        try:
            return json.loads(mem_file.read_text(encoding="utf-8"))[-16:]
        except Exception:  # noqa: BLE001
            pass
    return []


def _append_chat_memory(agent: ResearchAgent, role: str, content: str) -> None:
    mem_file = agent.settings.data_dir / "chat_memory.json"
    hist = _load_chat_memory(agent)
    hist.append({"role": role, "content": content[:800]})
    mem_file.write_text(json.dumps(hist[-16:], indent=2), encoding="utf-8")


def _record_tg_msg_topic(agent: ResearchAgent, message_id: int, topic_id: str) -> None:
    if not topic_id:
        return
    f = agent.settings.data_dir / "tg_msg_topics.json"
    data = {}
    if f.exists():
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
    data[str(message_id)] = topic_id
    # keep latest 100 message mappings
    keys = list(data.keys())[-100:]
    f.write_text(json.dumps({k: data[k] for k in keys}, indent=2), encoding="utf-8")


def _lookup_tg_msg_topic(agent: ResearchAgent, reply_msg_id: int | None) -> str | None:
    if not reply_msg_id:
        return None
    f = agent.settings.data_dir / "tg_msg_topics.json"
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8")).get(str(reply_msg_id))
        except Exception:  # noqa: BLE001
            pass
    return None


def _conversational_reply(user_text: str, agent: ResearchAgent, summary: str, fallback: str = "") -> str:
    hist = _load_chat_memory(agent)
    topics = agent.list_topics()[:5]
    topics_ctx = "\n".join(
        f"- [{t.topic_id}] {t.topic} ({t.recommended_format}, {t.user_decision.value}, stage={t.handoff_stage})"
        for t in topics
    ) or "None yet."
    hist_ctx = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in hist[-8:]) or "(new chat)"
    sys_prompt = (
        "You are Agent 1 (YouTube Research & Strategy Partner) talking to Bhargav ('sir'). "
        "You monitor 18 tech/AI/coding channels, analyze trends, and hand off approved topics to Agent 2 (Scripting). "
        "Be natural, thoughtful, analytical, and concise in plain English. Remember prior turns and topics."
    )
    prompt = (
        f"Current Status: {summary}\nRecent Topics:\n{topics_ctx}\n"
        f"Conversation Memory:\n{hist_ctx}\n\nUser now says: {user_text}\nReply helpfully:"
    )
    ans = _default_llm_fn(agent.settings, prompt, sys_prompt).strip()
    if ans and "llm error" not in ans.lower() and not ans.startswith("{"):
        return ans
    return fallback or f"Hi sir! {summary}"


def process_user_message(
    text: str, agent: ResearchAgent, topic_id: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Shared conversational handler with memory + per-topic decision support."""
    st = get_live_status()
    if agent.latest_file.exists():
        pkg = ResearchPackage.model_validate_json(agent.latest_file.read_text(encoding="utf-8"))
        summary = (
            f"Latest topic: '{pkg.topic}' [{pkg.topic_id}] ({len(pkg.videos)} videos, decision={pkg.user_decision.value})."
            if pkg.decision == ResearchDecision.TRIGGER
            else f"Status is WAIT ({pkg.reason})."
        )
    else:
        summary = f"Current step: {st.get('current_step')}."

    low = (text or "").strip().lower()
    _append_chat_memory(agent, "user", text)

    # Direct approval/rejection in natural chat (honors replied-to topic_id!)
    if low in ("make it", "make", "approve", "yes make it", "do it", "proceed"):
        updated = agent.set_user_decision(UserDecisionState.MAKE_IT, topic_id=topic_id)
        reply = (
            f"✅ Approved *{updated.topic}* (`{updated.topic_id}`) and handed off to **Agent 2 (Script & Hooks)**!"
            if updated
            else "No topic available to approve yet."
        )
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": "DECISION", "topic_id": updated.topic_id if updated else ""}

    if low in ("skip", "skip it", "dont make", "don't make", "reject", "no"):
        updated = agent.set_user_decision(UserDecisionState.SKIPPED, topic_id=topic_id)
        reply = f"❌ Skipped *{updated.topic}* (`{updated.topic_id}`)." if updated else "No topic available to skip."
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": "DECISION", "topic_id": updated.topic_id if updated else ""}

    if low in ("wait", "wait approval", "hold"):
        updated = agent.set_user_decision(UserDecisionState.WAIT_APPROVAL, topic_id=topic_id)
        reply = f"⏳ Kept *{updated.topic}* (`{updated.topic_id}`) on Wait." if updated else "No topic on hold."
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": "DECISION", "topic_id": updated.topic_id if updated else ""}

    res = classify_user_intent(text, agent.settings, summary)
    intent = res.get("intent", "CHAT")

    if intent in ("STATUS_QUERY", "CHAT"):
        if _GREETING_RE.match(low) or len(low) <= 3:
            reply = res.get("reply") or f"Hi sir! I am watching your 18 channels. {summary}"
        else:
            reply = _conversational_reply(text, agent, summary, fallback=res.get("reply") or summary)
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": intent}

    if intent == "CHECK_CHANNEL":
        handle = (res.get("channel_handle") or "").lstrip("@")
        shorts = scroll_channel_videos(handle, "shorts", 5, capture_frame=True)
        vids = scroll_channel_videos(handle, "videos", 5, capture_frame=False)
        combined = shorts + vids
        if not combined:
            reply = f"Checked @{handle}, could not fetch recent videos right now."
            _append_chat_memory(agent, "assistant", reply)
            return reply, {"intent": intent, "videos": []}
        lines = [f"📺 *Newest from @{handle}:*"]
        for i, v in enumerate(combined[:6], start=1):
            vw = f"{v.views:,} views" if v.views else "Recent"
            lines.append(f"{i}. [{v.title}]({v.url}) — `{v.format_type}` · {vw}")
        reply = "\n".join(lines)
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": intent, "videos": [v.model_dump() for v in combined[:6]]}

    if intent == "RUN_SCAN":
        pkg = agent.run_autonomous_scan()
        reply = format_playlist_chart(pkg)
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": intent, "topic_id": pkg.topic_id, "package": pkg.model_dump()}

    if intent == "SHOW_PLAYLIST":
        if agent.latest_file.exists():
            pkg = ResearchPackage.model_validate_json(agent.latest_file.read_text(encoding="utf-8"))
            reply = format_playlist_chart(pkg)
            _append_chat_memory(agent, "assistant", reply)
            return reply, {"intent": intent, "topic_id": pkg.topic_id, "package": pkg.model_dump()}
        reply = "No playlist yet—say 'scan competitors' or give me a tech topic!"
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": intent}

    if intent == "SHOW_SCREEN":
        reply = f"📺 Live stream active. Current step: {st.get('current_step')}"
        _append_chat_memory(agent, "assistant", reply)
        return reply, {"intent": intent}

    topic = res.get("topic") or text
    pkg = agent.run_manual_topic(topic)
    reply = format_playlist_chart(pkg)
    _append_chat_memory(agent, "assistant", reply)
    return reply, {"intent": intent, "topic_id": pkg.topic_id, "package": pkg.model_dump()}


async def detect_chat_id_from_updates(bot_token: str) -> str:
    from telegram import Bot

    bot = Bot(token=bot_token)
    updates = await bot.get_updates(limit=10)
    for u in reversed(updates):
        if u.effective_chat:
            cid = str(u.effective_chat.id)
            _persist_chat_id(cid)
            return cid
    return ""


async def send_alert(pkg: ResearchPackage) -> bool:
    settings = get_research_settings()
    if not settings.telegram_bot_token:
        return False
    chat_id = settings.telegram_chat_id or await detect_chat_id_from_updates(settings.telegram_bot_token)
    if not chat_id:
        return False
    from telegram import Bot

    bot = Bot(token=settings.telegram_bot_token)
    sent = await bot.send_message(
        chat_id=chat_id,
        text=format_playlist_chart(pkg),
        parse_mode="Markdown",
        disable_web_page_preview=True,
        reply_markup=_menu_keyboard(pkg.topic_id),
    )
    _record_tg_msg_topic(ResearchAgent(settings=settings), sent.message_id, pkg.topic_id)
    return True


def run_telegram_bot() -> None:
    settings = get_research_settings()
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing in .env")

    agent = ResearchAgent(settings=settings)

    async def send_live_screen(chat_id: int, context: ContextTypes.DEFAULT_TYPE) -> None:
        st = get_live_status()
        caption = f"📺 *Agent 1 Live Broadcast*\nNow: `{st.get('current_step')}`\n{st.get('detail', '')}"
        if SCREEN_FILE.exists():
            with open(SCREEN_FILE, "rb") as img:
                await context.bot.send_photo(chat_id=chat_id, photo=img, caption=caption, parse_mode="Markdown")
        else:
            await context.bot.send_message(chat_id=chat_id, text=caption, parse_mode="Markdown")

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat:
            _persist_chat_id(str(update.effective_chat.id))
        await update.message.reply_text(
            "Hi sir! I am **Agent 1 (Research)**.\n"
            "Send text OR a **voice message** in plain English (e.g. *'Go to Vaibhav channel and see newest video'*).",
            parse_mode="Markdown",
            reply_markup=_menu_keyboard(),
        )

    async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        q = update.callback_query
        await q.answer()
        chat_id = q.message.chat_id
        action, _, topic_id = (q.data or "").partition(":")
        target_id = topic_id or None
        if action == "make_it":
            pkg = agent.set_user_decision(UserDecisionState.MAKE_IT, topic_id=target_id)
            msg = (
                f"✅ Approved '{pkg.topic}' (`{pkg.topic_id}`) -> Handed off to **Agent 2 (Script & Hooks)**!"
                if pkg
                else "No topic selected yet."
            )
            await q.message.reply_text(msg, parse_mode="Markdown", reply_markup=_menu_keyboard(pkg.topic_id if pkg else ""))
        elif action == "skip_it":
            pkg = agent.set_user_decision(UserDecisionState.SKIPPED, topic_id=target_id)
            await q.message.reply_text(
                f"❌ Skipped '{pkg.topic if pkg else 'topic'}'.",
                reply_markup=_menu_keyboard(pkg.topic_id if pkg else ""),
            )
        elif action == "wait_it":
            pkg = agent.set_user_decision(UserDecisionState.WAIT_APPROVAL, topic_id=target_id)
            await q.message.reply_text(
                f"⏳ Marked '{pkg.topic if pkg else 'topic'}' as Wait for Approval.",
                reply_markup=_menu_keyboard(pkg.topic_id if pkg else ""),
            )
        elif action == "scan":
            await q.message.reply_text("🔍 Scanning your 18 channels + YouTube (20-25 videos)...")
            pkg = await asyncio.to_thread(agent.run_autonomous_scan)
            sent = await q.message.reply_text(
                format_playlist_chart(pkg),
                parse_mode="Markdown",
                disable_web_page_preview=True,
                reply_markup=_menu_keyboard(pkg.topic_id),
            )
            _record_tg_msg_topic(agent, sent.message_id, pkg.topic_id)
        elif action == "playlist":
            reply, meta = await asyncio.to_thread(process_user_message, "show playlist", agent)
            tid = meta.get("topic_id", "")
            sent = await q.message.reply_text(
                reply, parse_mode="Markdown", disable_web_page_preview=True, reply_markup=_menu_keyboard(tid)
            )
            if tid:
                _record_tg_msg_topic(agent, sent.message_id, tid)
        elif action == "screen":
            await send_live_screen(chat_id, context)

    async def handle_natural_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat:
            _persist_chat_id(str(update.effective_chat.id))
        txt = (update.message.text or "").strip()
        reply_to_id = update.message.reply_to_message.message_id if update.message.reply_to_message else None
        replied_topic_id = _lookup_tg_msg_topic(agent, reply_to_id)
        reply, meta = await asyncio.to_thread(process_user_message, txt, agent, replied_topic_id)
        if meta.get("intent") == "SHOW_SCREEN":
            await send_live_screen(update.effective_chat.id, context)
        else:
            tid = meta.get("topic_id", "")
            sent = await update.message.reply_text(
                reply, parse_mode="Markdown", disable_web_page_preview=True, reply_markup=_menu_keyboard(tid)
            )
            if tid:
                _record_tg_msg_topic(agent, sent.message_id, tid)

    async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat:
            _persist_chat_id(str(update.effective_chat.id))
        voice = update.message.voice or update.message.audio
        if not voice:
            return
        tg_file = await context.bot.get_file(voice.file_id)
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            tmp_path = tmp.name
        await tg_file.download_to_drive(tmp_path)
        text = await asyncio.to_thread(transcribe_audio_file, tmp_path)
        Path(tmp_path).unlink(missing_ok=True)
        if not text:
            await update.message.reply_text("Could not hear that clearly—please try again.", reply_markup=_menu_keyboard())
            return
        await update.message.reply_text(f"🎙️ Heard: _{text}_", parse_mode="Markdown")
        reply, meta = await asyncio.to_thread(process_user_message, text, agent)
        if meta.get("intent") == "SHOW_SCREEN":
            await send_live_screen(update.effective_chat.id, context)
        else:
            await update.message.reply_text(reply, parse_mode="Markdown", disable_web_page_preview=True, reply_markup=_menu_keyboard())

    app = Application.builder().token(settings.telegram_bot_token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_natural_chat))
    app.run_polling(drop_pending_updates=True, stop_signals=None)
