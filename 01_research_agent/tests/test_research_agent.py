"""Tests for 01_research_agent: Competitor-first booming gate, natural intent, channel check, Make/Skip/Wait."""

import importlib
from pathlib import Path

agent_mod = importlib.import_module("01_research_agent.agent")
cfg_mod = importlib.import_module("01_research_agent.config")
models_mod = importlib.import_module("01_research_agent.models")
notifier_mod = importlib.import_module("01_research_agent.notifier")

ResearchAgent = agent_mod.ResearchAgent
ResearchSettings = cfg_mod.ResearchSettings
DiscoveredVideo = models_mod.DiscoveredVideo
ResearchDecision = models_mod.ResearchDecision
UserDecisionState = models_mod.UserDecisionState
SourceItem = models_mod.SourceItem
classify_user_intent = notifier_mod.classify_user_intent


def _make_agent(tmp_path: Path, comp_videos=None, yt_pool=None):
    settings = ResearchSettings(
        data_dir=tmp_path / "data",
        openrouter_api_key="",
        starter_channels=["VenomsTechAI", "CodeWithHarry"],
        min_channels_for_topic=3,
    )
    return ResearchAgent(
        settings=settings,
        llm_fn=lambda s, p, sp="": '{"recommended_format": "both", "trends": ["T1"], "content_gaps": ["G1"], "interesting_hooks": ["H1"], "recommendations": ["R1"]}',
        youtube_scroll_fn=lambda ch, ct, lim: (comp_videos or []) if (ch == "VenomsTechAI" and ct == "videos") else [],
        discover_fn=lambda kws, lim: yt_pool or [],
        community_fn=lambda t, lim: [SourceItem(title="Repo", url="https://github.com/a/b", source_type="github")],
        browser_fn=lambda t, lim: [],
    )


def test_weak_single_channel_returns_wait(tmp_path: Path):
    comp = [DiscoveredVideo(channel="VenomsTechAI", video_id="c1", title="Random Niche Tool", url="https://youtube.com/watch?v=c1", views=5000)]
    yt_pool = [DiscoveredVideo(channel="VenomsTechAI", video_id="c1", title="Random Niche Tool", url="https://youtube.com/watch?v=c1", views=5000)]
    ag = _make_agent(tmp_path, comp_videos=comp, yt_pool=yt_pool)
    pkg = ag.run_autonomous_scan()
    assert pkg.decision == ResearchDecision.WAIT


def test_competitor_first_booming_20_videos_and_user_decisions(tmp_path: Path):
    comp = [DiscoveredVideo(channel="VenomsTechAI", video_id="c1", title="AI Video Editing Agents 2026", url="https://youtube.com/watch?v=c1", views=90000, outlier_score=3.2)]
    yt_pool = [
        DiscoveredVideo(channel=f"Creator{i}", video_id=f"v{i}", title=f"AI Video Editing {i}", url=f"https://youtube.com/watch?v=v{i}", views=20000 + i * 1000)
        for i in range(1, 23)
    ]
    ag = _make_agent(tmp_path, comp_videos=comp, yt_pool=yt_pool)
    pkg = ag.run_autonomous_scan()
    assert pkg.decision == ResearchDecision.TRIGGER
    assert pkg.user_decision == UserDecisionState.PENDING_USER_DECISION
    assert len(pkg.videos) >= 20
    assert "VenomsTechAI" in pkg.competitor_trigger_video

    updated = ag.set_user_decision(UserDecisionState.MAKE_IT)
    assert updated is not None and updated.user_decision == UserDecisionState.MAKE_IT


def test_natural_english_and_channel_lookup_intent(tmp_path: Path):
    settings = ResearchSettings(data_dir=tmp_path / "data", openrouter_api_key="")
    res1 = classify_user_intent("Did you find any topic?", settings, "Status is WAIT", llm_fn=lambda s, p, sp="": "{}")
    assert res1["intent"] == "STATUS_QUERY"
    assert res1["topic"] == ""

    res2 = classify_user_intent("Go to Vaibhav Sisinty channel and see latest video", settings, "Status is WAIT", llm_fn=lambda s, p, sp="": "{}")
    assert res2["intent"] == "CHECK_CHANNEL"
    assert res2["channel_handle"] == "vaibhavsisinty"

    res3 = classify_user_intent("Hi sir", settings, "Status is WAIT", llm_fn=lambda s, p, sp="": "{}")
    assert res3["intent"] == "CHAT"
    assert res3["topic"] == ""


def test_niche_filter_blocks_off_niche_topics():
    yt_mod = importlib.import_module("01_research_agent.scanners.youtube_scanner")
    assert yt_mod.is_on_niche("Unique Name for YouTube Channels") is False
    assert yt_mod.is_on_niche("Best Cooking Recipe 2026") is False
    assert yt_mod.is_on_niche("AI Video Editing Agents with Python") is True
    assert yt_mod.is_on_niche("Claude Code Workflow Tutorial") is True


def test_process_user_message_greeting_and_web_api(tmp_path: Path, monkeypatch):
    web_mod = importlib.import_module("01_research_agent.web_ui")
    from fastapi.testclient import TestClient

    ag = _make_agent(tmp_path)
    reply, meta = notifier_mod.process_user_message("Hi sir", ag)
    assert "Hi sir" in reply
    assert meta["intent"] == "CHAT"

    monkeypatch.setattr(web_mod, "agent", ag)
    client = TestClient(web_mod.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["streaming"] is True

    r_chat = client.post("/api/chat", json={"message": "Hi sir"})
    assert r_chat.status_code == 200
    assert "Hi sir" in r_chat.json()["reply"]
    assert r_chat.json()["intent"] == "CHAT"

    r_screen = client.get("/api/screen.png")
    assert r_screen.status_code == 200
    assert r_screen.headers["content-type"].startswith("image/png")


def test_per_topic_decision_handoff_and_memory(tmp_path: Path, monkeypatch):
    web_mod = importlib.import_module("01_research_agent.web_ui")
    from fastapi.testclient import TestClient

    ag = _make_agent(tmp_path)
    t1 = ag.run_manual_topic("AI Video Editing Agents")
    t2 = ag.run_manual_topic("Python FastAPI Automation")
    assert t1.topic_id != t2.topic_id

    monkeypatch.setattr(web_mod, "agent", ag)
    client = TestClient(web_mod.app)

    # Approve Topic 1 specifically — Topic 2 must stay PENDING_USER_DECISION!
    r_dec = client.post("/api/decision", json={"decision": "MAKE_IT", "topic_id": t1.topic_id})
    assert r_dec.status_code == 200
    assert r_dec.json()["topic_id"] == t1.topic_id
    assert r_dec.json()["handoff_stage"] == "agent_2_script"

    topics = client.get("/api/topics").json()["topics"]
    by_id = {t["topic_id"]: t for t in topics}
    assert by_id[t1.topic_id]["user_decision"] == "MAKE_IT"
    assert by_id[t2.topic_id]["user_decision"] == "PENDING_USER_DECISION"

    pipe = client.get("/api/pipeline").json()
    assert pipe["nodes"][1]["status"] == "active"
    assert pipe["handoffs"][0]["to_agent"] == "02_competitor_script_agent"

    # Memory persistence check
    notifier_mod.process_user_message("Hello Agent 1", ag)
    mem = notifier_mod._load_chat_memory(ag)
    assert any(m["content"] == "Hello Agent 1" for m in mem)
