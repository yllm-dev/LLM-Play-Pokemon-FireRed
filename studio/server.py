from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai.loop import DualBrainLoop
from config import Settings, load_settings
from emulator import GbaEmulator, create_emulator
from studio.realtime import RealtimeEmulatorTicker, VideoStreamHub
from studio.recorder import FfmpegMp4Recorder
from studio.state import StudioStateStore
from studio.trajectory import TrajectoryLogger
from walkthrough.index import WalkthroughIndex

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"


class ManualActionBody(BaseModel):
    action: str = Field(..., description="GBA button name: UP/DOWN/LEFT/RIGHT/A/B/START/SELECT/WAIT")


class ForcePlannerBody(BaseModel):
    reason: str = Field(default="manual_studio_trigger")


class RuntimeOptionsBody(BaseModel):
    speed_multiplier: float | None = None
    enable_grid_overlay: bool | None = None
    enable_wram_probe: bool | None = None
    spectator_wram_hud: bool | None = None
    enable_walkthrough: bool | None = None
    harness_nav_mode: str | None = None
    planner_reasoning_effort: str | None = None


class WalkthroughSaveBody(BaseModel):
    markdown: str


class WalkthroughInjectBody(BaseModel):
    doc_id: str = Field(..., description="Unique identifier for the injected reference document")
    title: str = Field(default="", description="Human-readable title")
    markdown: str = Field(..., description="Markdown contents to index into BM25 immediately")
    persist: bool = Field(default=False, description="When true, also write to walkthrough guides directory")


class RecordingStartBody(BaseModel):
    filename: str | None = None
    fps: int | None = None


@dataclass
class StudioContext:
    settings: Settings
    emulator: GbaEmulator
    walkthrough: WalkthroughIndex
    loop: DualBrainLoop
    state_store: StudioStateStore
    video_hub: VideoStreamHub
    ticker: RealtimeEmulatorTicker
    trajectory: TrajectoryLogger
    recorder: FfmpegMp4Recorder
    loop_task: asyncio.Task[None] | None = None


def create_app(
    settings: Settings | None = None,
    *,
    force_mock: bool = False,
    start_paused: bool = False,
    auto_run_loop: bool = True,
    fresh_start: bool = False,
    verbose_diagnostics: bool = True,
    enable_realtime_ticker: bool = True,
) -> FastAPI:
    """Build the FastAPI Web Studio server with 60Hz live video WebSocket and async dual-brain loop."""
    cfg = settings or load_settings()
    if force_mock:
        mock_updates: dict[str, Any] = {}
        if cfg.ai_mode == "auto":
            mock_updates["ai_mode"] = "mock"
            mock_updates["emulator_backend"] = "mock"
        if cfg.saves_dir == Path("./saves"):
            mock_updates["saves_dir"] = Path("./saves/mock")
        if mock_updates:
            cfg = cfg.model_copy(update=mock_updates)

    emulator = create_emulator(cfg, force_mock=force_mock)
    extra_dirs = [cfg.mechanics_dir] if cfg.mechanics_dir.is_dir() else None
    walkthrough = WalkthroughIndex(cfg.walkthrough_dir, extra_dirs=extra_dirs)
    state_store = StudioStateStore()
    video_hub = VideoStreamHub()
    trajectory = TrajectoryLogger(cfg.recordings_dir)
    recorder = FfmpegMp4Recorder(
        recordings_dir=cfg.recordings_dir,
        ffmpeg_bin=cfg.ffmpeg_bin,
        default_fps=cfg.recording_fps,
    )

    loop_holder: list[DualBrainLoop] = []

    def _on_live_frame(rgb_arr: Any, latest_state: dict[str, Any]) -> None:
        if recorder.is_recording and latest_state:
            recorder.update_live_game_frame(rgb_arr, latest_state)

    ticker = RealtimeEmulatorTicker(
        emulator=emulator,
        video_hub=video_hub,
        get_speed=lambda: loop_holder[0].speed_multiplier if loop_holder else 1.0,
        get_latest_state=lambda: state_store.latest,
        on_live_frame=_on_live_frame,
        stream_fps=cfg.video_stream_fps,
    )

    async def _on_loop_event(payload: dict[str, Any]) -> None:
        payload["recording"] = recorder.status()
        await state_store.publish(payload)
        latest_rec = payload.get("latest_record")
        if isinstance(latest_rec, dict) and not payload.get("planner_streaming"):
            trajectory.log_step(
                latest_rec,
                frame_img=loop.last_native_frame,
                quest_state=payload.get("quest_state"),
            )
        if recorder.is_recording:
            recorder.update_from_state(loop.last_native_frame, payload)

    loop = DualBrainLoop(
        settings=cfg,
        emulator=emulator,
        walkthrough=walkthrough,
        on_event=_on_loop_event,
        action_executor=ticker.execute_action_realtime if enable_realtime_ticker else None,
        async_planner=cfg.async_dual_brain and auto_run_loop,
    )
    loop_holder.append(loop)
    loop.paused = start_paused
    loop.verbose_diagnostics = verbose_diagnostics

    # Auto-resume `autosave_latest` if enabled and compatible with the active emulator backend
    if not fresh_start and not force_mock and cfg.auto_resume_on_start:
        meta = emulator.read_slot_meta("autosave_latest")
        if meta is not None and (not meta.backend or meta.backend == emulator.backend_name):
            try:
                loop.load_checkpoint("autosave_latest")
                logger.info(
                    "Auto-resumed `autosave_latest` at Step #%d (%s)",
                    loop.step_count,
                    loop.odometry.pose.area_label,
                )
            except Exception:
                logger.warning("Could not auto-resume `autosave_latest`; starting fresh.", exc_info=True)

    ctx = StudioContext(
        settings=cfg,
        emulator=emulator,
        walkthrough=walkthrough,
        loop=loop,
        state_store=state_store,
        video_hub=video_hub,
        ticker=ticker,
        trajectory=trajectory,
        recorder=recorder,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initial = ctx.loop.build_studio_payload()
        initial["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(initial)
        if enable_realtime_ticker:
            ctx.ticker.start()
        if auto_run_loop:
            ctx.loop_task = asyncio.create_task(ctx.loop.run_forever(), name="dual-brain-loop")
        try:
            yield
        finally:
            ctx.loop.stop()
            if ctx.loop_task is not None:
                ctx.loop_task.cancel()
                try:
                    await ctx.loop_task
                except asyncio.CancelledError:
                    pass
            await ctx.ticker.stop()
            if ctx.recorder.is_recording:
                ctx.recorder.stop()
            await ctx.loop.aclose()
            ctx.emulator.close()

    app = FastAPI(
        title="Pokémon FireRed Dual-Brain AI Broadcast Studio",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": ctx.emulator.backend_name,
            "adapter_name": ctx.loop.adapter.adapter_name,
            "harness_nav_mode": ctx.loop.harness_nav_mode,
            "enable_walkthrough": ctx.loop.enable_walkthrough,
            "ai_mode": ctx.loop.effective_ai_mode,
            "async_dual_brain": ctx.loop.async_planner,
            "ticker_running": ctx.ticker.is_running,
            "frames_ticked": ctx.ticker.frames_ticked,
            "step": ctx.loop.step_count,
            "paused": ctx.loop.paused,
            "ws_clients": ctx.state_store.client_count,
            "video_clients": ctx.video_hub.client_count,
            "recording": ctx.recorder.status(),
            "trajectory_file": str(ctx.trajectory.jsonl_path),
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        snap = ctx.state_store.latest or ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        return snap

    @app.post("/api/control/toggle_pause")
    async def toggle_pause() -> dict[str, Any]:
        ctx.loop.set_paused(not ctx.loop.paused)
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"paused": ctx.loop.paused, "state": snap}

    @app.post("/api/control/pause")
    async def pause() -> dict[str, Any]:
        ctx.loop.set_paused(True)
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"paused": True, "state": snap}

    @app.post("/api/control/resume")
    async def resume() -> dict[str, Any]:
        ctx.loop.set_paused(False)
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"paused": False, "state": snap}

    @app.post("/api/control/step")
    async def single_step() -> dict[str, Any]:
        ctx.loop.set_paused(True)
        record = await ctx.loop.step_once()
        return {"step": record.step, "action": record.action, "scene": record.scene}

    @app.post("/api/control/manual_action")
    async def manual_action(body: ManualActionBody) -> dict[str, Any]:
        snap = await ctx.loop.manual_action(body.action)
        return {"ok": True, "action": body.action.upper(), "step": snap["step"]}

    @app.post("/api/control/force_planner")
    async def force_planner(body: ForcePlannerBody) -> dict[str, Any]:
        ctx.loop.request_force_planner(body.reason)
        if ctx.loop.paused:
            await ctx.loop.step_once()
        return {"queued": True, "reason": body.reason}

    @app.post("/api/control/settings")
    async def update_settings(body: RuntimeOptionsBody) -> dict[str, Any]:
        ctx.loop.update_runtime_options(
            speed_multiplier=body.speed_multiplier,
            enable_grid_overlay=body.enable_grid_overlay,
            enable_wram_probe=body.enable_wram_probe,
            spectator_wram_hud=body.spectator_wram_hud,
            enable_walkthrough=body.enable_walkthrough,
            harness_nav_mode=body.harness_nav_mode,
            planner_reasoning_effort=body.planner_reasoning_effort,
        )
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"options": snap["options"]}

    @app.post("/api/control/reset")
    async def reset_game() -> dict[str, Any]:
        ctx.ticker.abort_pending_actions()
        ctx.emulator.reset()
        ctx.loop.odometry.reset()
        ctx.loop.stuck_detector.reset()
        ctx.loop.skill_runner.clear("game_reset")
        ctx.loop._reset_navigation_memory()
        ctx.loop.has_planned_once = False
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"reset": True}

    @app.get("/api/savestates")
    async def list_savestates() -> dict[str, Any]:
        return {"slots": [s.model_dump() for s in ctx.emulator.list_save_slots()]}

    @app.post("/api/savestates/{slot}/save")
    async def save_slot(slot: str) -> dict[str, Any]:
        try:
            info = ctx.loop.save_checkpoint(slot, is_autosave=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"saved": info.model_dump()}

    @app.post("/api/savestates/{slot}/load")
    async def load_slot(slot: str) -> dict[str, Any]:
        try:
            ctx.ticker.abort_pending_actions()
            info = ctx.loop.load_checkpoint(slot)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        snap = ctx.loop.build_studio_payload()
        snap["recording"] = ctx.recorder.status()
        await ctx.state_store.publish(snap)
        return {"loaded": info.model_dump()}

    @app.get("/api/walkthrough")
    async def list_walkthrough() -> dict[str, Any]:
        return {"documents": ctx.walkthrough.list_documents()}

    @app.post("/api/walkthrough/inject")
    async def inject_walkthrough_doc(body: WalkthroughInjectBody) -> dict[str, Any]:
        try:
            doc = ctx.walkthrough.inject_document(
                doc_id=body.doc_id,
                title=body.title,
                markdown=body.markdown,
                persist=body.persist,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "sections": len(doc.sections),
            "total_documents": len(ctx.walkthrough.documents),
        }

    @app.get("/api/walkthrough/{doc_id}")
    async def get_walkthrough_doc(doc_id: str) -> dict[str, Any]:
        if doc_id not in ctx.walkthrough.documents:
            raise HTTPException(status_code=404, detail=f"Walkthrough `{doc_id}` not found")
        doc = ctx.walkthrough.documents[doc_id]
        return {"doc_id": doc.doc_id, "title": doc.title, "markdown": doc.raw_markdown}

    @app.put("/api/walkthrough/{doc_id}")
    async def update_walkthrough_doc(doc_id: str, body: WalkthroughSaveBody) -> dict[str, Any]:
        try:
            doc = ctx.walkthrough.save_document_markdown(doc_id, body.markdown)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"doc_id": doc.doc_id, "title": doc.title, "sections": len(doc.sections)}

    @app.get("/api/recording/status")
    async def recording_status() -> dict[str, Any]:
        return ctx.recorder.status()

    @app.post("/api/recording/start")
    async def recording_start(body: RecordingStartBody | None = None) -> dict[str, Any]:
        b = body or RecordingStartBody()
        out_path = (ctx.settings.recordings_dir / b.filename) if b.filename else None
        status = ctx.recorder.start(
            output_path=out_path,
            fps=b.fps or ctx.settings.recording_fps,
            initial_frame=ctx.loop.last_native_frame,
            initial_state=ctx.state_store.latest or ctx.loop.build_studio_payload(),
        )
        return status

    @app.post("/api/recording/stop")
    async def recording_stop() -> dict[str, Any]:
        return ctx.recorder.stop()

    @app.websocket("/ws/studio")
    async def studio_websocket(ws: WebSocket) -> None:
        await ctx.state_store.register(ws)
        try:
            while True:
                # Keep socket open; also allow lightweight ping/manual input messages over WS
                msg = await ws.receive_json()
                if isinstance(msg, dict) and msg.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            await ctx.state_store.unregister(ws)
        except Exception:
            await ctx.state_store.unregister(ws)

    @app.websocket("/ws/video")
    async def video_websocket(ws: WebSocket) -> None:
        await ctx.video_hub.register(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            await ctx.video_hub.unregister(ws)
        except Exception:
            await ctx.video_hub.unregister(ws)

    return app
