"""Live MJPEG Video Stream + Chat Box + Playlist Chart Web UI for 01_research_agent."""

import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .agent import ResearchAgent
from .broadcaster import SCREEN_FILE, get_live_status, log_activity
from .models import ResearchPackage, UserDecisionState
from .notifier import process_user_message

app = FastAPI(title="01_research_agent Live Broadcast")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
agent = ResearchAgent()


class ManualTopicReq(BaseModel):
    topic: str


class ChatReq(BaseModel):
    message: str


class DecisionReq(BaseModel):
    decision: UserDecisionState
    topic_id: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "agent": "01_research_agent", "streaming": True}


@app.get("/api/live")
def live():
    return get_live_status()


@app.get("/api/screen.png")
def screen():
    if not SCREEN_FILE.exists():
        log_activity("Agent 1 Stream Ready", "Waiting for scan or chat command")
    return FileResponse(SCREEN_FILE, media_type="image/png")


@app.get("/api/stream.mjpg")
async def stream_mjpg():
    """Continuous MJPEG video stream of Agent 1's browser screen."""
    if not SCREEN_FILE.exists():
        log_activity("Agent 1 Stream Ready", "Waiting for scan or chat command")

    async def _gen():
        while True:
            if SCREEN_FILE.exists():
                frame = SCREEN_FILE.read_bytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/png\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(0.8)

    return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/latest")
def get_latest():
    if agent.latest_file.exists():
        return ResearchPackage.model_validate_json(agent.latest_file.read_text(encoding="utf-8")).model_dump()
    return {"decision": "WAIT", "reason": "No scan run yet."}


@app.post("/api/chat")
def chat_endpoint(req: ChatReq):
    reply, meta = process_user_message(req.message, agent)
    return {"reply": reply, **meta}


@app.post("/api/scan")
def run_scan():
    return agent.run_autonomous_scan().model_dump()


@app.post("/api/manual")
def run_manual(req: ManualTopicReq):
    return agent.run_manual_topic(req.topic).model_dump()


@app.get("/api/topics")
def get_topics():
    return {"topics": [t.model_dump() for t in agent.list_topics()]}


@app.get("/api/pipeline")
def get_pipeline():
    return agent.get_pipeline_state()


@app.post("/api/decision")
def set_decision(req: DecisionReq):
    pkg = agent.set_user_decision(req.decision, topic_id=req.topic_id)
    return pkg.model_dump() if pkg else {"detail": "No package"}


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html><html><head><title>Agent 1 Live Stream, Chat & Playlist</title>
    <style>
      body{font-family:system-ui;background:#0B0F19;color:#E2E8F0;padding:24px;margin:0;}
      .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px;}
      .card{background:#111827;border:1px solid #1E293B;border-radius:10px;padding:16px;}
      a{color:#38BDF8;text-decoration:none;} a:hover{text-decoration:underline;}
      input,button{padding:10px 14px;border-radius:8px;border:1px solid #334155;background:#0F172A;color:#fff;}
      button{background:#0284C7;border:none;cursor:pointer;font-weight:600;}
      table{width:100%;border-collapse:collapse;font-size:13px;} th,td{padding:8px;border-bottom:1px solid #1E293B;text-align:left;}
      .chatbox{background:#0F172A;border:1px solid #334155;border-radius:8px;padding:12px;height:180px;overflow:auto;white-space:pre-wrap;font-size:13px;margin-bottom:10px;}
    </style></head><body>
    <h1 style="color:#38BDF8;margin-top:0;">📺 Agent 1 Live Video Stream, Chat &amp; Playlist</h1>
    <div class="grid">
      <div class="card">
        <h2>🔴 Live Agent Video Stream</h2>
        <p id="step" style="color:#FDE047;font-weight:600;">Connecting...</p>
        <img src="/api/stream.mjpg" style="width:100%;border-radius:8px;border:1px solid #334155;background:#000;" />
        <pre id="logs" style="font-size:12px;color:#94A3B8;max-height:140px;overflow:auto;"></pre>
      </div>
      <div class="card">
        <h2>💬 Chat With Agent 1</h2>
        <div id="chatLog" class="chatbox">Ask anything in plain English (e.g. "Hi sir", "Go to Vaibhav's channel and see newest video", or "Check AI video editing")...</div>
        <div style="display:flex;gap:8px;margin-bottom:14px;">
          <input id="chatIn" placeholder="Type message to Agent 1..." style="flex:1;" onkeydown="if(event.key==='Enter')sendChat()" />
          <button onclick="sendChat()">Send</button>
          <button onclick="scan()" style="background:#059669;">Scan 18 Channels</button>
        </div>
        <h2>📊 Playlist Chart</h2>
        <p id="topicHeader"></p>
        <table><thead><tr><th>Title</th><th>Type</th><th>Views</th><th>Channel</th></tr></thead><tbody id="playlist"></tbody></table>
      </div>
    </div>
    <script>
      async function sendChat(){
        const inp = document.getElementById('chatIn'); const msg = inp.value.trim(); if(!msg) return;
        inp.value = ''; const log = document.getElementById('chatLog');
        log.textContent += '\\n\\nYou: ' + msg + '\\nAgent 1: Thinking...';
        log.scrollTop = log.scrollHeight;
        const r = await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:msg})});
        const d = await r.json();
        log.textContent = log.textContent.replace('Agent 1: Thinking...', 'Agent 1: ' + d.reply);
        log.scrollTop = log.scrollHeight;
        refreshPlaylist();
      }
      async function refreshLive(){
        const r = await fetch('/api/live'); const d = await r.json();
        document.getElementById('step').textContent = d.current_step + (d.detail ? ' — ' + d.detail : '');
        document.getElementById('logs').textContent = (d.log || []).join('\\n');
      }
      async function refreshPlaylist(){
        const r = await fetch('/api/latest'); const p = await r.json();
        document.getElementById('topicHeader').innerHTML = '<b>' + (p.topic || p.decision) + '</b> (' + (p.recommended_format || '-') + ')';
        const tb = document.getElementById('playlist'); tb.innerHTML = '';
        (p.videos || []).forEach(v => {
          tb.innerHTML += `<tr><td><a href="${v.url}" target="_blank">${v.title}</a></td><td>${v.format_type}</td><td>${(v.views||0).toLocaleString()}</td><td>${v.channel}</td></tr>`;
        });
      }
      async function scan(){ await fetch('/api/scan',{method:'POST'}); refreshPlaylist(); }
      refreshLive(); refreshPlaylist();
      setInterval(refreshLive, 2000);
      setInterval(refreshPlaylist, 8000);
    </script></body></html>"""
