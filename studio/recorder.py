from __future__ import annotations

import logging
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from emulator.wram_probe import KANTO_BADGE_NAMES

logger = logging.getLogger(__name__)

OUT_WIDTH = 1920
OUT_HEIGHT = 1080


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int, max_lines: int) -> list[str]:
    clean = " ".join((text or "").split())
    if not clean:
        return []
    lines: list[str] = []
    cur = ""
    for ch in clean:
        cur += ch
        if len(cur) >= max_chars:
            lines.append(cur)
            cur = ""
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines


def compose_broadcast_frame(
    game_frame: Image.Image,
    state: dict[str, Any],
) -> Image.Image:
    """Compose a crisp 1920x1080 esports-style broadcast frame pairing GBA video with live AI HUD."""
    canvas = Image.new("RGB", (OUT_WIDTH, OUT_HEIGHT), (10, 14, 23))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(24)
    font_h = _load_font(18)
    font_body = _load_font(15)
    font_sm = _load_font(13)

    # Top broadcast header bar
    draw.rectangle([0, 0, OUT_WIDTH, 56], fill=(15, 22, 36))
    draw.line([(0, 56), (OUT_WIDTH, 56)], fill=(34, 211, 238), width=2)
    draw.text((28, 15), "POKEMON FIRERED // DUAL-BRAIN AI BROADCAST", fill=(226, 244, 255), font=font_title)

    step = int(state.get("step", 0))
    scene = str(state.get("scene", "overworld")).upper()
    ai_mode = str(state.get("ai_mode", "mock")).upper()
    backend = str(state.get("backend", "mock")).upper()
    badge_txt = f"STEP {step:05d}  |  SCENE: {scene}  |  EMU: {backend}  |  AI: {ai_mode}"
    draw.text((1040, 19), badge_txt, fill=(56, 189, 248), font=font_h)

    # -------------------------------------------------------------------------
    # LEFT STAGE: 960x640 (4x nearest-neighbor) GBA Viewport + Keypad + Party
    # -------------------------------------------------------------------------
    vp_x, vp_y, vp_w, vp_h = 36, 78, 960, 640
    draw.rectangle([vp_x - 3, vp_y - 3, vp_x + vp_w + 3, vp_y + vp_h + 3], outline=(34, 211, 238), width=3)
    scaled_game = game_frame.convert("RGB").resize((vp_w, vp_h), Image.Resampling.NEAREST)
    canvas.paste(scaled_game, (vp_x, vp_y))

    # Bottom-left card: Virtual GBA Keypad Echo + Map/Party/Badges
    card_y = 738
    draw.rectangle([36, card_y, 996, 1052], fill=(16, 23, 38), outline=(42, 60, 92), width=2)

    last_act = str(state.get("last_action", "WAIT")).upper()
    draw.text((56, card_y + 14), f"GBA INPUT ECHO  [{last_act}]", fill=(56, 189, 248), font=font_h)

    # Virtual D-Pad
    dpad_cx, dpad_cy = 148, card_y + 132
    dpad_cells = [
        ("UP", dpad_cx - 22, dpad_cy - 64, 44, 44),
        ("DOWN", dpad_cx - 22, dpad_cy + 20, 44, 44),
        ("LEFT", dpad_cx - 66, dpad_cy - 22, 44, 44),
        ("RIGHT", dpad_cx + 22, dpad_cy - 22, 44, 44),
    ]
    draw.rectangle([dpad_cx - 22, dpad_cy - 22, dpad_cx + 22, dpad_cy + 22], fill=(32, 44, 66))
    for lbl, bx, by, bw, bh in dpad_cells:
        active = last_act == lbl
        fill = (34, 211, 238) if active else (28, 39, 58)
        fg = (10, 14, 23) if active else (180, 200, 224)
        draw.rectangle([bx, by, bx + bw, by + bh], fill=fill, outline=(74, 96, 134), width=2)
        draw.text((bx + 14, by + 13), lbl[0], fill=fg, font=font_h)

    # A / B / START / SELECT
    for lbl, cx, cy, r in [("B", 272, card_y + 142, 26), ("A", 342, card_y + 114, 26)]:
        active = last_act == lbl
        fill = (245, 158, 11) if active else (36, 48, 72)
        fg = (10, 14, 23) if active else (226, 236, 250)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=(120, 145, 185), width=2)
        draw.text((cx - 7, cy - 10), lbl, fill=fg, font=font_h)

    for lbl, bx, by in [("SELECT", 220, card_y + 220), ("START", 312, card_y + 220)]:
        active = last_act == lbl
        fill = (16, 185, 129) if active else (30, 41, 59)
        fg = (10, 14, 23) if active else (186, 204, 228)
        draw.rounded_rectangle([bx, by, bx + 80, by + 28], radius=10, fill=fill, outline=(74, 96, 134), width=2)
        draw.text((bx + 12, by + 6), lbl, fill=fg, font=font_sm)

    # Party & Badges column inside bottom-left card
    wram = state.get("wram") or {}
    loc_text = f"{wram.get('map_name', 'Unknown')} ({wram.get('x', 0)}, {wram.get('y', 0)})"
    draw.text((436, card_y + 14), f"LOCATION: {loc_text}", fill=(250, 204, 21), font=font_h)

    party = wram.get("party") or []
    for idx in range(min(4, len(party))):
        mon = party[idx]
        py = card_y + 52 + idx * 44
        hp = int(mon.get("hp", 0))
        mhp = max(1, int(mon.get("max_hp", 1)))
        ratio = max(0.0, min(1.0, hp / mhp))
        draw.text(
            (436, py),
            f"{mon.get('species_name', 'Mon')} Lv.{mon.get('level', 1)}  {hp}/{mhp}",
            fill=(226, 238, 252),
            font=font_body,
        )
        draw.rectangle([436, py + 22, 956, py + 34], fill=(30, 41, 59), outline=(64, 84, 118))
        bar_color = (16, 185, 129) if ratio > 0.5 else ((245, 158, 11) if ratio > 0.25 else (239, 68, 68))
        draw.rectangle([438, py + 24, 438 + int(516 * ratio), py + 32], fill=bar_color)

    # 8 Kanto Badges strip
    earned = set(wram.get("badges") or [])
    draw.text((436, card_y + 236), "BADGES:", fill=(148, 163, 184), font=font_sm)
    for b_idx, b_name in enumerate(KANTO_BADGE_NAMES):
        bx = 516 + b_idx * 56
        by = card_y + 232
        has_it = b_name in earned
        fill = (250, 204, 21) if has_it else (28, 37, 56)
        outline = (254, 240, 138) if has_it else (71, 85, 105)
        draw.rounded_rectangle([bx, by, bx + 48, by + 34], radius=6, fill=fill, outline=outline, width=2)
        draw.text((bx + 7, by + 10), b_name[:3].upper(), fill=(15, 23, 42) if has_it else (110, 128, 156), font=font_sm)

    # -------------------------------------------------------------------------
    # RIGHT PANEL: System 1 Radar + System 2 Thinking/Quest + Telemetry
    # -------------------------------------------------------------------------
    rx = 1024
    rw = 860

    # 1. System 1 Decisions Radar Card
    draw.rectangle([rx, 78, rx + rw, 448], fill=(16, 23, 38), outline=(42, 60, 92), width=2)
    draw.text((rx + 22, 94), "SYSTEM 1 // DECISIONS API RADAR (max_tokens=0)", fill=(34, 211, 238), font=font_h)

    decision = state.get("decision") or {}
    probs: dict[str, float] = decision.get("action_probabilities") or {}
    winner = str(decision.get("action", last_act)).upper()
    conf = float(decision.get("action_confidence", 0.0))
    need_p = float(decision.get("needs_planner_prob", 0.0))

    draw.text(
        (rx + 22, 124),
        f"WINNER: {winner}   |   CONFIDENCE: {conf * 100:.1f}%   |   NEEDS_PLANNER: {need_p * 100:.1f}%",
        fill=(250, 204, 21) if conf < 0.35 or need_p > 0.60 else (16, 185, 129),
        font=font_body,
    )

    actions_order = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "WAIT"]
    for idx, act_key in enumerate(actions_order):
        p = float(probs.get(act_key, 0.0))
        by = 158 + idx * 30
        is_win = act_key == winner
        draw.text((rx + 24, by + 2), f"{act_key:<6}", fill=(255, 255, 255) if is_win else (164, 184, 210), font=font_body)
        bar_x0, bar_w = rx + 114, 620
        draw.rectangle([bar_x0, by + 2, bar_x0 + bar_w, by + 22], fill=(24, 34, 52))
        fill_c = (34, 211, 238) if is_win else (71, 108, 158)
        draw.rectangle([bar_x0, by + 2, bar_x0 + int(bar_w * max(0.0, min(1.0, p))), by + 22], fill=fill_c)
        draw.text((bar_x0 + bar_w + 14, by + 2), f"{p * 100:5.1f}%", fill=(226, 240, 255), font=font_body)

    # 2. System 2 Slow Thinking & Quest Tracker Card
    draw.rectangle([rx, 466, rx + rw, 868], fill=(16, 23, 38), outline=(124, 58, 237) if state.get("planner_active") else (42, 60, 92), width=2)
    p_status = "THINKING..." if state.get("planner_active") else "STANDBY"
    draw.text((rx + 22, 482), f"SYSTEM 2 // PLANNER & WALKTHROUGH  [{p_status}]", fill=(192, 132, 252), font=font_h)

    quest = state.get("quest_state") or {}
    sub_goal = str(quest.get("sub_goal", ""))
    chapter = str(quest.get("chapter_id", ""))
    draw.text((rx + 22, 514), f"CHAPTER: {chapter}", fill=(56, 189, 248), font=font_body)
    y_cursor = 540
    for line in _wrap_text(f"SUB-GOAL: {sub_goal}", 64, 2):
        draw.text((rx + 22, y_cursor), line, fill=(250, 204, 21), font=font_body)
        y_cursor += 22

    planner_info = state.get("planner") or {}
    reasoning = str(planner_info.get("reasoning") or planner_info.get("summary") or "Awaiting next System 2 wakeup...")
    y_cursor += 8
    draw.text((rx + 22, y_cursor), "REASONING TRACE:", fill=(148, 163, 184), font=font_sm)
    y_cursor += 22
    for line in _wrap_text(reasoning, 76, 8):
        draw.text((rx + 22, y_cursor), line, fill=(214, 224, 240), font=font_sm)
        y_cursor += 20

    # Tool badges
    tcalls = planner_info.get("tool_calls") or []
    if tcalls:
        tools_line = "TOOLS: " + " -> ".join(str(t.get("name", "")) for t in tcalls[-4:])
        draw.text((rx + 22, 836), tools_line[:76], fill=(52, 211, 153), font=font_sm)

    # 3. Telemetry & Prefix Cache Card
    draw.rectangle([rx, 886, rx + rw, 1052], fill=(16, 23, 38), outline=(42, 60, 92), width=2)
    draw.text((rx + 22, 902), "REAL-TIME TELEMETRY & PREFIX CACHE", fill=(16, 185, 129), font=font_h)
    tel = state.get("telemetry") or {}
    lat = float(tel.get("last_sys1_latency_ms", 0.0))
    avg_lat = float(tel.get("avg_sys1_latency_ms", 0.0))
    wakeups = int(tel.get("sys2_wakeups", 0))
    hit_cur = float(tel.get("current_cache_hit_rate", 0.0))
    hit_avg = float(tel.get("avg_cache_hit_rate", 0.0))
    in_tok = int(tel.get("total_input_tokens", 0))
    cached_tok = int(tel.get("total_cached_tokens", 0))
    cost_usd = float(tel.get("total_cost_usd", 0.0))
    last_save = str(tel.get("last_autosave_slot", "") or "-")
    last_save_step = int(tel.get("last_autosave_step", 0))

    draw.text(
        (rx + 22, 938),
        f"SYS1: {lat:.0f}ms (avg {avg_lat:.0f}ms) | SYS2: {wakeups} | COST: ${cost_usd:.4f} | SAVE: #{last_save_step} ({last_save})",
        fill=(226, 240, 255),
        font=font_body,
    )
    draw.text(
        (rx + 22, 970),
        f"TOKENS: {in_tok:,} in / {cached_tok:,} cached   |   CACHE HIT: {hit_cur:.1f}% (avg {hit_avg:.1f}%)",
        fill=(52, 211, 153),
        font=font_body,
    )
    # Prefix Cache meter bar
    draw.rectangle([rx + 22, 1008, rx + rw - 22, 1030], fill=(24, 34, 52), outline=(51, 65, 85))
    draw.rectangle(
        [rx + 24, 1010, rx + 24 + int((rw - 48) * max(0.0, min(1.0, hit_cur / 100.0))), 1028],
        fill=(16, 185, 129),
    )

    return canvas


class FfmpegMp4Recorder:
    """Real-time 1920x1080 60fps H.264 `.mp4` composite video recorder via FFmpeg stdin pipe."""

    def __init__(
        self,
        recordings_dir: str | Path = "./recordings",
        ffmpeg_bin: str = "ffmpeg",
        default_fps: int = 60,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self.ffmpeg_bin = ffmpeg_bin
        self.default_fps = default_fps

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._latest_rgb: bytes = Image.new("RGB", (OUT_WIDTH, OUT_HEIGHT), (10, 14, 23)).tobytes()
        self._output_path: Path | None = None
        self._fps: int = default_fps
        self._frames_written: int = 0
        self._started_at: float = 0.0
        self._last_compose_ts: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._stop_flag.is_set()

    def status(self) -> dict[str, Any]:
        elapsed = (time.monotonic() - self._started_at) if self.is_recording else 0.0
        return {
            "recording": self.is_recording,
            "output_path": str(self._output_path) if self._output_path else "",
            "fps": self._fps,
            "frames_written": self._frames_written,
            "duration_sec": round(elapsed, 2),
        }

    def update_from_state(self, game_frame: Image.Image, state: dict[str, Any]) -> None:
        """Render a fresh 1920x1080 composite frame and swap it atomically for the 60Hz writer thread."""
        if not self.is_recording:
            return
        composed = compose_broadcast_frame(game_frame, state)
        raw = composed.tobytes()
        with self._lock:
            self._latest_rgb = raw
        self._last_compose_ts = time.perf_counter()

    def update_live_game_frame(self, rgb_array: Any, state: dict[str, Any], max_hz: float = 30.0) -> None:
        """Throttled real-time frame update invoked by the 60Hz GBA ticker during MP4 recording."""
        if not self.is_recording:
            return
        now = time.perf_counter()
        if (now - self._last_compose_ts) < (1.0 / max(1.0, max_hz)):
            return
        img = rgb_array if isinstance(rgb_array, Image.Image) else Image.fromarray(rgb_array, mode="RGB")
        self.update_from_state(img, state)

    def start(
        self,
        output_path: str | Path | None = None,
        fps: int | None = None,
        initial_frame: Image.Image | None = None,
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.is_recording:
            return self.status()

        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        if output_path is None:
            stamp = datetime.now(UTC).strftime("broadcast_%Y%m%d_%H%M%S.mp4")
            self._output_path = self.recordings_dir / stamp
        else:
            self._output_path = Path(output_path)
            self._output_path.parent.mkdir(parents=True, exist_ok=True)

        self._fps = int(fps or self.default_fps)
        self._frames_written = 0
        self._stop_flag.clear()

        if initial_frame is not None and initial_state is not None:
            self._latest_rgb = compose_broadcast_frame(initial_frame, initial_state).tobytes()

        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{OUT_WIDTH}x{OUT_HEIGHT}",
            "-r",
            str(self._fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self._output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._writer_loop, name="ffmpeg-recorder", daemon=True)
        self._thread.start()
        return self.status()

    def _writer_loop(self) -> None:
        interval = 1.0 / max(1, self._fps)
        next_tick = time.perf_counter()
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin

        while not self._stop_flag.is_set():
            with self._lock:
                frame_bytes = self._latest_rgb
            try:
                stdin.write(frame_bytes)
                self._frames_written += 1
            except BrokenPipeError:
                break
            except Exception:
                logger.exception("FFmpeg stdin write error")
                break

            next_tick += interval
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                # Re-sync if host momentarily lagged
                next_tick = time.perf_counter()

    def stop(self) -> dict[str, Any]:
        if self._proc is None:
            return {
                "recording": False,
                "output_path": "",
                "frames_written": 0,
                "duration_sec": 0.0,
                "size_bytes": 0,
            }

        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

        proc = self._proc
        self._proc = None

        if proc.stdin is not None:
            try:
                proc.stdin.flush()
                proc.stdin.close()
            except Exception:
                pass
        stderr_out = b""
        try:
            if proc.stderr is not None:
                stderr_out = proc.stderr.read()
            proc.wait(timeout=15.0)
        except Exception:
            proc.kill()

        if proc.returncode not in (0, None):
            logger.warning("FFmpeg exited with code %s: %s", proc.returncode, stderr_out.decode("utf-8", "ignore"))

        size_bytes = self._output_path.stat().st_size if (self._output_path and self._output_path.is_file()) else 0
        return {
            "recording": False,
            "output_path": str(self._output_path) if self._output_path else "",
            "fps": self._fps,
            "frames_written": self._frames_written,
            "duration_sec": round(self._frames_written / max(1, self._fps), 2),
            "size_bytes": size_bytes,
        }
