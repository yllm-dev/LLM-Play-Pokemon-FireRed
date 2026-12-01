from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import Settings
from emulator.mock_backend import MockGbaEmulator
from studio.recorder import FfmpegMp4Recorder, compose_broadcast_frame
from studio.server import create_app


def test_studio_rest_websocket_broadcast_and_trajectory(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        recordings_dir=tmp_path / "recordings",
        walkthrough_dir=Path("./walkthrough/guides"),
    )
    app = create_app(settings=settings, force_mock=True, start_paused=True, auto_run_loop=False)

    with TestClient(app) as client:
        # Both Console & OBS Broadcast HTML routes serve 200 OK
        r_console = client.get("/")
        assert r_console.status_code == 200
        assert "POKÉMON FIRERED" in r_console.text

        r_broadcast = client.get("/?mode=broadcast")
        assert r_broadcast.status_code == 200

        # Health & State
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["backend"] == "mock"

        # WebSocket receives live state snapshot + live updates on step
        with client.websocket_connect("/ws/studio") as ws:
            initial_msg = ws.receive_json()
            assert initial_msg["type"] == "studio_state"
            assert initial_msg["frame_native_b64"]

            step_res = client.post("/api/control/step")
            assert step_res.status_code == 200

            # Drain planner streaming + final step message
            latest = None
            for _ in range(10):
                msg = ws.receive_json()
                latest = msg
                if msg.get("step", 0) >= 1 and not msg.get("planner_streaming"):
                    break
            assert latest is not None
            assert latest["step"] >= 1
            assert latest["decision"] is not None
            assert latest["decision"]["action_probabilities"]

        # Manual action + runtime options + SaveState/LoadState
        m_res = client.post("/api/control/manual_action", json={"action": "UP"})
        assert m_res.status_code == 200 and m_res.json()["ok"] is True

        opt_res = client.post(
            "/api/control/settings",
            json={"speed_multiplier": 2.0, "enable_grid_overlay": False, "enable_wram_probe": False},
        )
        assert opt_res.status_code == 200
        assert opt_res.json()["options"]["enable_wram_probe"] is False

        save_res = client.post("/api/savestates/slot1/save")
        assert save_res.status_code == 200
        slots = client.get("/api/savestates").json()["slots"]
        assert any(s["slot"] == "slot1" for s in slots)
        load_res = client.post("/api/savestates/slot1/load")
        assert load_res.status_code == 200

        # Walkthrough API
        wt_list = client.get("/api/walkthrough").json()["documents"]
        assert len(wt_list) >= 4
        doc0 = client.get(f"/api/walkthrough/{wt_list[0]['doc_id']}").json()
        assert "markdown" in doc0

        # Trajectory JSONL + keyframe PNG written automatically
        traj_path = Path(health["trajectory_file"])
        assert traj_path.is_file()
        lines = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 1
        assert lines[0]["keyframe"] is not None
        assert (traj_path.parent / lines[0]["keyframe"]).is_file()


def test_realtime_binary_video_websocket_streams_while_paused(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        recordings_dir=tmp_path / "recordings",
        walkthrough_dir=Path("./walkthrough/guides"),
    )
    app = create_app(
        settings=settings,
        force_mock=True,
        start_paused=True,
        auto_run_loop=False,
        enable_realtime_ticker=True,
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/video") as ws_video:
            frame1 = ws_video.receive_bytes()
            assert frame1.startswith(b"\x89PNG\r\n\x1a\n")
            # Trigger manual movement while AI is paused -> live video stream pushes updated PNG immediately
            m_res = client.post("/api/control/manual_action", json={"action": "UP"})
            assert m_res.status_code == 200
            frame2 = ws_video.receive_bytes()
            assert frame2.startswith(b"\x89PNG\r\n\x1a\n")
        health = client.get("/api/health").json()
        assert health["ticker_running"] is True
        assert health["frames_ticked"] >= 5


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed")
def test_ffmpeg_1080p60_composite_mp4_recording(tmp_path: Path) -> None:
    emu = MockGbaEmulator(saves_dir=tmp_path / "saves")
    state = {
        "step": 42,
        "scene": "overworld",
        "backend": "mock",
        "ai_mode": "mock",
        "last_action": "UP",
        "planner_active": False,
        "wram": emu.read_wram_snapshot().model_dump(),
        "quest_state": {
            "chapter_id": "04_pewter_city_brock_gym",
            "sub_goal": "Defeat Gym Leader Brock for the Boulder Badge",
        },
        "decision": {
            "action": "UP",
            "action_confidence": 0.91,
            "needs_planner_prob": 0.08,
            "action_probabilities": {
                "UP": 0.91,
                "DOWN": 0.01,
                "LEFT": 0.03,
                "RIGHT": 0.03,
                "A": 0.02,
            },
        },
        "planner": {
            "reasoning": "Walk straight north to challenge Brock with Bulbasaur Vine Whip.",
            "tool_calls": [{"name": "search_walkthrough"}, {"name": "update_quest_state"}],
        },
        "telemetry": {
            "last_sys1_latency_ms": 44.0,
            "avg_sys1_latency_ms": 48.0,
            "sys2_wakeups": 3,
            "total_input_tokens": 18400,
            "total_cached_tokens": 16900,
            "current_cache_hit_rate": 93.4,
            "avg_cache_hit_rate": 91.8,
        },
    }

    # Verify compositor geometry directly
    composed = compose_broadcast_frame(emu.get_frame_image(), state)
    assert composed.size == (1920, 1080)

    recorder = FfmpegMp4Recorder(recordings_dir=tmp_path / "recordings", default_fps=60)
    out_mp4 = tmp_path / "recordings" / "test_1080p60.mp4"
    recorder.start(output_path=out_mp4, fps=60, initial_frame=emu.get_frame_image(), initial_state=state)
    assert recorder.is_recording

    for act in ("UP", "UP", "RIGHT"):
        emu.execute_action(act)
        state["step"] += 1
        state["last_action"] = act
        state["wram"] = emu.read_wram_snapshot().model_dump()
        recorder.update_from_state(emu.get_frame_image(), state)
        time.sleep(0.22)

    summary = recorder.stop()
    assert summary["recording"] is False
    assert summary["frames_written"] >= 25
    assert out_mp4.is_file() and summary["size_bytes"] > 5000

    # Verify generated MP4 metadata using ffprobe
    probe_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(out_mp4),
        ],
        text=True,
    )
    probe = json.loads(probe_raw)
    stream = probe["streams"][0]
    assert stream["codec_name"] == "h264"
    assert int(stream["width"]) == 1920
    assert int(stream["height"]) == 1080
    assert stream["pix_fmt"] == "yuv420p"
    assert float(probe["format"]["duration"]) > 0.3
