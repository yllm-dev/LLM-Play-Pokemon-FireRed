from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import WebSocket
from PIL import Image

from emulator.base import ACTION_TO_BUTTON, GbaButton, GbaEmulator, WramSnapshot

logger = logging.getLogger(__name__)


def encode_fast_png(rgb_arr: np.ndarray) -> bytes:
    """Fast lossless PNG encoding (`compress_level=1`, ~0.19ms and ~1.5KB on GBA frames)."""
    buf = io.BytesIO()
    Image.fromarray(rgb_arr, mode="RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class VideoStreamHub:
    """Dedicated binary WebSocket broadcaster pushing smooth 30-60 FPS lossless GBA PNG frames."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._latest_png: bytes = b""
        self._lock = asyncio.Lock()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def latest_png(self) -> bytes:
        return self._latest_png

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)
            first_frame = self._latest_png
        if first_frame:
            try:
                await ws.send_bytes(first_frame)
            except Exception:
                await self.unregister(ws)

    async def unregister(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast_png(self, png_bytes: bytes) -> None:
        self._latest_png = png_bytes
        if not self._clients:
            return
        async with self._lock:
            targets = list(self._clients)
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_bytes(png_bytes)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)


@dataclass
class _QueuedAction:
    action: str
    button: GbaButton | None
    hold_remaining: int
    settle_remaining: int
    pre_wram: WramSnapshot | None
    future: asyncio.Future[int]
    frames_executed: int = 0
    fade_frames_done: int = 0
    is_mock_fired: bool = False


class RealtimeEmulatorTicker:
    """Asynchronous 60Hz GBA hardware clock decoupled from System 1 & System 2 AI calls.

    - Continuously advances idle GBA frames at `60 * speed_multiplier` Hz so overworld
      animations, swaying flowers, dialog arrows, NPC cutscenes (e.g. Prof. Oak), and
      manual controls never freeze while AI models think over the network.
    - Plays queued GBA button presses frame-by-frame across real-time ticks instead of
      teleporting tiles in synchronous bursts.
    - Streams live lossless PNG frames to `VideoStreamHub` and `FfmpegMp4Recorder`.
    """

    def __init__(
        self,
        *,
        emulator: GbaEmulator,
        video_hub: VideoStreamHub,
        get_speed: Callable[[], float],
        get_latest_state: Callable[[], dict[str, Any]],
        on_live_frame: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        stream_fps: int = 60,
    ) -> None:
        self.emulator = emulator
        self.video_hub = video_hub
        self._get_speed = get_speed
        self._get_latest_state = get_latest_state
        self._on_live_frame = on_live_frame
        self.stream_fps = max(10, min(60, stream_fps))

        self._queue: deque[_QueuedAction] = deque()
        self._active: _QueuedAction | None = None
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_sent_rgb: np.ndarray | None = None
        self._last_send_ts: float = 0.0
        self.frames_ticked: int = 0

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="gba-60hz-ticker")

    async def stop(self) -> None:
        self._stop_event.set()
        self.abort_pending_actions()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def abort_pending_actions(self) -> None:
        """Cancel in-flight button holds cleanly (used on SaveState load or ROM reset)."""
        if self._active is not None:
            if not self._active.future.done():
                self._active.future.set_result(self._active.frames_executed)
            self._active = None
        while self._queue:
            item = self._queue.popleft()
            if not item.future.done():
                item.future.set_result(0)

    def _compute_timing(self, action: str, scene_hint: str) -> tuple[GbaButton | None, int, int]:
        act = action.upper().strip()
        if act == "WAIT" or act not in ACTION_TO_BUTTON:
            return None, 0, 20
        btn = ACTION_TO_BUTTON[act]
        if act in {"UP", "DOWN", "LEFT", "RIGHT"}:
            if scene_hint == "overworld":
                return btn, 12, 16
            return btn, 3, 16
        if act in {"A", "B"}:
            return btn, 3, 30
        return btn, 3, 18

    async def execute_action_realtime(self, action: str, scene_hint: str = "overworld") -> int:
        """Enqueue a GBA button sequence onto the 60Hz clock and await its smooth completion."""
        if not self.is_running:
            return self.emulator.execute_action(action, scene_hint=scene_hint)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[int] = loop.create_future()
        btn, hold_f, settle_f = self._compute_timing(action, scene_hint)
        is_real_gba = self.emulator.backend_name != "mock"
        pre_wram = self.emulator.read_wram_snapshot() if is_real_gba else None

        # On MockGbaEmulator (discrete step simulator), keep total ticks short so tests & mock demo stay snappy
        if not is_real_gba:
            hold_f = 1 if btn is not None else 0
            settle_f = 3

        item = _QueuedAction(
            action=action.upper().strip(),
            button=btn,
            hold_remaining=hold_f,
            settle_remaining=settle_f,
            pre_wram=pre_wram,
            future=fut,
        )
        self._queue.append(item)
        return await fut

    def _step_one_frame(self) -> np.ndarray:
        """Advance exactly 1 GBA frame cooperatively on the event loop thread (~0.12ms)."""
        is_real_gba = self.emulator.backend_name != "mock"

        if self._active is None and self._queue:
            self._active = self._queue.popleft()
            self.emulator.last_action = self._active.action
            if is_real_gba and self._active.pre_wram is None:
                self._active.pre_wram = self.emulator.read_wram_snapshot()

        active = self._active
        if active is not None:
            if not is_real_gba:
                # Mock backend processes an action discretely once, then ticks idle frames
                if not active.is_mock_fired:
                    active.is_mock_fired = True
                    self.emulator.execute_action(active.action)
                    active.hold_remaining = 0
                elif active.settle_remaining > 0:
                    self.emulator.step_frames(1, None)
                    active.settle_remaining -= 1
                active.frames_executed += 1
                if active.hold_remaining <= 0 and active.settle_remaining <= 0:
                    if not active.future.done():
                        active.future.set_result(active.frames_executed)
                    self._active = None
            else:
                if active.hold_remaining > 0:
                    held = {active.button} if active.button is not None else None
                    self.emulator.step_frames(1, held_buttons=held)
                    active.hold_remaining -= 1
                    active.frames_executed += 1
                elif active.settle_remaining > 0:
                    self.emulator.step_frames(1, held_buttons=None)
                    active.settle_remaining -= 1
                    active.frames_executed += 1
                else:
                    # Automatic door/stairs/battle black-fade settle ticks
                    rgb = self.emulator.get_frame_rgb()
                    cur_wram = self.emulator.read_wram_snapshot()
                    map_changed = bool(
                        active.pre_wram is not None
                        and active.pre_wram.in_game
                        and cur_wram.in_game
                        and cur_wram.map_key != active.pre_wram.map_key
                    )
                    in_black_fade = float(rgb.mean()) < 12.0
                    if active.fade_frames_done < 80 and (
                        in_black_fade or (map_changed and active.fade_frames_done < 30)
                    ):
                        self.emulator.step_frames(1, held_buttons=None)
                        active.fade_frames_done += 1
                        active.frames_executed += 1
                    else:
                        if not active.future.done():
                            active.future.set_result(active.frames_executed)
                        self._active = None
                        self.emulator.step_frames(1, held_buttons=None)
        else:
            # Continuous idle GBA clock: flowers sway, water ripples, NPC cutscenes advance smoothly!
            self.emulator.step_frames(1, held_buttons=None)

        self.frames_ticked += 1
        return self.emulator.get_frame_rgb()

    async def _run_loop(self) -> None:
        min_frame_interval = 1.0 / self.stream_fps
        keepalive_interval = 0.10  # 10 Hz heartbeat when pixels are completely static

        # Seed initial PNG immediately for newly connecting video clients
        initial_rgb = self.emulator.get_frame_rgb()
        await self.video_hub.broadcast_png(encode_fast_png(initial_rgb))
        self._last_sent_rgb = initial_rgb.copy()
        self._last_send_ts = time.perf_counter()

        next_tick = time.perf_counter()
        while not self._stop_event.is_set():
            speed = max(0.25, min(8.0, float(self._get_speed())))
            # At speeds > 1x, run multiple emulator frames per 60Hz display tick for smooth fast-forward
            sub_steps = max(1, int(round(speed))) if speed >= 1.5 else 1
            tick_interval = (1.0 / 60.0) if speed >= 1.5 else (1.0 / (60.0 * speed))

            rgb = initial_rgb
            for _ in range(sub_steps):
                rgb = self._step_one_frame()

            now = time.perf_counter()
            changed = self._last_sent_rgb is None or not np.array_equal(rgb, self._last_sent_rgb)
            elapsed_since_send = now - self._last_send_ts

            if self.video_hub.client_count > 0 and (
                (changed and elapsed_since_send >= min_frame_interval * 0.85)
                or elapsed_since_send >= keepalive_interval
            ):
                png = encode_fast_png(rgb)
                await self.video_hub.broadcast_png(png)
                self._last_sent_rgb = rgb.copy()
                self._last_send_ts = now

            if self._on_live_frame is not None and (changed or elapsed_since_send >= keepalive_interval):
                self._on_live_frame(rgb, self._get_latest_state())

            next_tick += tick_interval
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            else:
                next_tick = time.perf_counter()
                await asyncio.sleep(0)
