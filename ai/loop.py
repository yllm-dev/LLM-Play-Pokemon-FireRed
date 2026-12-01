from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
from PIL import Image

from ai.decisions_client import BaseDecisionsClient, DecisionsClient, MockDecisionsClient
from ai.models import (
    DecisionResult,
    PlannerResult,
    QuestState,
    SceneType,
    StepRecord,
    TelemetrySummary,
    TokenUsageMetrics,
    ToolCallTrace,
)
from ai.planner_client import BasePlannerClient, MockPlannerClient, PlannerClient
from config import Settings
from emulator.base import GbaEmulator, SaveSlotInfo, WramSnapshot
from emulator.vision import compute_dhash, compute_ui_signature, encode_png_base64, prepare_ai_frame
from walkthrough.index import WalkthroughIndex

logger = logging.getLogger(__name__)


def _outer_screen_changed(pre_img: Image.Image, post_img: Image.Image, threshold: float = 0.004) -> bool:
    """Detect whether pixels outside the player's center `(7, 5)` tile changed (e.g. NPC cutscene walking)."""
    a = np.asarray(pre_img, dtype=np.int16)
    b = np.asarray(post_img, dtype=np.int16)
    if a.shape != b.shape or a.shape[0] < 96 or a.shape[1] < 128:
        return False
    diff = np.abs(a - b)
    # Mask out the player's 16x16 center tile at col=7 (x=112..128), row=5 (y=80..96)
    diff[80:96, 112:128, :] = 0
    return float(diff.mean() / 255.0) > threshold


def _player_sprite_unchanged(pre_img: Image.Image, post_img: Image.Image, threshold: float = 0.002) -> bool:
    """Detect whether the player's center sprite box `(76:96, 112:128)` stayed identical (already facing that dir)."""
    a = np.asarray(pre_img, dtype=np.int16)
    b = np.asarray(post_img, dtype=np.int16)
    if a.shape != b.shape or a.shape[0] < 96 or a.shape[1] < 128:
        return False
    diff = np.abs(a[76:96, 112:128, :] - b[76:96, 112:128, :])
    return float(diff.mean() / 255.0) <= threshold


def compute_call_cost_usd(
    usage: TokenUsageMetrics,
    settings: Settings,
    *,
    is_planner: bool,
    is_free: bool = False,
) -> float:
    """Estimate USD cost for a single System 1 or System 2 API call using configured 1M-token rates."""
    if is_free:
        return 0.0
    if not is_planner:
        uncached = max(0, usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens)
        return (
            uncached * settings.sys1_price_input_per_m
            + usage.cached_tokens * settings.sys1_price_cached_per_m
            + usage.cache_write_tokens * settings.sys1_price_cache_write_per_m
            + usage.output_tokens * settings.sys1_price_output_per_m
        ) / 1_000_000.0

    miss = max(0, usage.input_tokens - usage.cached_tokens)
    return (
        miss * settings.sys2_price_input_miss_per_m
        + usage.cached_tokens * settings.sys2_price_input_hit_per_m
        + usage.output_tokens * settings.sys2_price_output_per_m
    ) / 1_000_000.0


class StuckDetector:
    """Detects movement stagnation, 2-tile oscillation, and non-overworld UI/naming freezes."""

    def __init__(self, threshold: int = 4) -> None:
        self.threshold = max(2, threshold)
        self._pos_window: deque[tuple[str, int, int]] = deque(maxlen=max(12, threshold * 2))
        self._hash_window: deque[str] = deque(maxlen=max(12, threshold * 2))
        self._ui_hash_window: deque[str] = deque(maxlen=max(12, threshold * 2))
        self.no_progress_streak: int = 0
        self.last_reason: str = ""

    def reset(self) -> None:
        self._pos_window.clear()
        self._hash_window.clear()
        self._ui_hash_window.clear()
        self.no_progress_streak = 0
        self.last_reason = ""

    def record(
        self,
        *,
        action: str,
        scene: SceneType,
        frame_dhash: str,
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
    ) -> tuple[bool, str]:
        """Record latest observation and return `(is_stuck, reason)`."""
        # Non-overworld screens (menus, naming keyboard, static dialogs): detect visual stagnation & 2-state loops
        if scene != "overworld":
            self.no_progress_streak = 0
            if action != "WAIT":
                self._ui_hash_window.append(frame_dhash)
                if len(self._ui_hash_window) >= 4 and len(set(list(self._ui_hash_window)[-4:])) == 1:
                    self.last_reason = "stuck_ui_visual_static(4_steps)"
                    return True, self.last_reason
                if len(self._ui_hash_window) >= 6 and len(set(list(self._ui_hash_window)[-6:])) <= 2:
                    self.last_reason = "stuck_ui_oscillation(6_steps)"
                    return True, self.last_reason
            self.last_reason = ""
            return False, ""

        self._ui_hash_window.clear()

        is_move = action in {"UP", "DOWN", "LEFT", "RIGHT"}
        use_wram = enable_wram_probe and wram is not None and wram.in_game

        if use_wram and wram is not None:
            cur_pos = (wram.map_key, wram.x, wram.y)
            if self._pos_window and is_move and self._pos_window[-1] == cur_pos:
                self.no_progress_streak += 1
            elif is_move:
                self.no_progress_streak = 0
            self._pos_window.append(cur_pos)

            if self.no_progress_streak >= self.threshold:
                self.last_reason = f"stuck_wall_collision({self.no_progress_streak}_steps)"
                return True, self.last_reason

            if len(self._pos_window) >= self.threshold:
                tail = list(self._pos_window)[-self.threshold :]
                unique = len(set(tail))
                if unique == 1:
                    self.last_reason = f"stuck_wall_collision({self.threshold}_steps)"
                    return True, self.last_reason
                if unique == 2:
                    self.last_reason = f"stuck_coord_oscillation({self.threshold}_steps)"
                    return True, self.last_reason
        else:
            # Pure-Vision mode: rely strictly on perceptual frame dHash repetition / oscillation
            if self._hash_window and is_move and self._hash_window[-1] == frame_dhash:
                self.no_progress_streak += 1
            elif is_move:
                self.no_progress_streak = 0
            self._hash_window.append(frame_dhash)

            if self.no_progress_streak >= self.threshold:
                self.last_reason = f"stuck_visual_static({self.no_progress_streak}_steps)"
                return True, self.last_reason

            if len(self._hash_window) >= self.threshold:
                tail_h = list(self._hash_window)[-self.threshold :]
                unique_h = len(set(tail_h))
                if unique_h == 1:
                    self.last_reason = f"stuck_visual_static({self.threshold}_steps)"
                    return True, self.last_reason
                if unique_h == 2:
                    self.last_reason = f"stuck_visual_oscillation({self.threshold}_steps)"
                    return True, self.last_reason

        self.last_reason = ""
        return False, ""


StateEventCallback = Callable[[dict[str, Any]], Awaitable[None]]
ActionExecutor = Callable[[str, str], Awaitable[int]]


class DualBrainLoop:
    """Orchestrates System 1 (Decisions API) + System 2 (Thinking Planner) over `GbaEmulator`."""

    def __init__(
        self,
        *,
        settings: Settings,
        emulator: GbaEmulator,
        walkthrough: WalkthroughIndex,
        decisions_client: BaseDecisionsClient | None = None,
        planner_client: BasePlannerClient | None = None,
        on_event: StateEventCallback | None = None,
        action_executor: ActionExecutor | None = None,
        async_planner: bool = False,
    ) -> None:
        self.settings = settings
        self.emulator = emulator
        self.walkthrough = walkthrough
        self.on_event = on_event
        self.action_executor = action_executor
        self.async_planner = async_planner

        self.effective_ai_mode = settings.resolve_effective_ai_mode()
        self.decisions_client: BaseDecisionsClient = (
            decisions_client
            if decisions_client is not None
            else (
                DecisionsClient(settings)
                if self.effective_ai_mode == "live"
                else MockDecisionsClient(settings)
            )
        )
        self.planner_client: BasePlannerClient = (
            planner_client
            if planner_client is not None
            else (
                PlannerClient(settings)
                if self.effective_ai_mode == "live"
                else MockPlannerClient(settings)
            )
        )

        self.quest_state = QuestState()
        self.recent_steps: list[StepRecord] = []
        self.telemetry = TelemetrySummary()
        self.stuck_detector = StuckDetector(threshold=settings.stuck_steps_threshold)

        # Runtime interactive flags (controllable live from Web Studio)
        self.paused: bool = False
        self.speed_multiplier: float = 1.0
        self.enable_grid_overlay: bool = settings.enable_grid_overlay
        self.enable_wram_probe: bool = settings.enable_wram_probe

        self.step_count: int = 0
        self.last_scene: SceneType = "overworld"
        self.last_map_key: str | None = None
        self.has_planned_once: bool = False
        self._pending_forced_plan_reason: str | None = None
        self.planner_active: bool = False

        self.last_decision: DecisionResult | None = None
        self.last_planner: PlannerResult | None = None
        self.live_reasoning: str = ""
        self.live_tool_calls: list[ToolCallTrace] = []
        self.live_snippets: list[str] = []
        self.last_native_frame: Image.Image = self.emulator.get_frame_image()
        self.last_ai_frame: Image.Image = self.last_native_frame
        self.last_wram: WramSnapshot = self.emulator.read_wram_snapshot()
        self._known_badge_mask: int = self.last_wram.badge_mask if self.last_wram.in_game else 0
        self._last_map_autosave_step: int = 0
        self.verbose_diagnostics: bool = True
        self.diag_log: deque[str] = deque(maxlen=40)
        self._bg_planner_task: asyncio.Task[PlannerResult] | None = None

        # Generic short-term spatial/interaction memory & async planner coordination
        self._blocked_dir_counts: dict[tuple[str, int, int, str], int] = {}
        self._exhausted_dialog_keys: set[tuple[str, int, int, str]] = set()
        self._active_dialog_origin: tuple[tuple[str, int, int, str], tuple[Any, ...]] | None = None
        self._current_tile_facing: str = "INITIAL"
        self._ui_noop_counts: dict[str, dict[str, int]] = {}
        self._awaiting_bg_plan: bool = False
        self._steps_since_last_plan: int = 999
        self._bg_plan_epoch: int = 0
        self._last_party_count: int | None = self.last_wram.party_count if self.last_wram.in_game else None

        self._step_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

    def _reset_navigation_memory(self) -> None:
        self._blocked_dir_counts.clear()
        self._exhausted_dialog_keys.clear()
        self._active_dialog_origin = None
        self._current_tile_facing = "INITIAL"
        self._ui_noop_counts.clear()

    @staticmethod
    def _progress_signature(wram: WramSnapshot) -> tuple[Any, ...]:
        if not wram.in_game:
            return ("not_in_game",)
        hp_sig = tuple((p.species_name, p.level, p.hp, p.max_hp) for p in wram.party)
        return (wram.map_key, wram.party_count, wram.badge_mask, wram.money, hp_sig)

    def _build_navigation_memory_context(self, wram: WramSnapshot, frame_dhash: str) -> str:
        notes: list[str] = []
        if self.enable_wram_probe and wram.in_game:
            blocked = [
                d
                for d in ("UP", "DOWN", "LEFT", "RIGHT")
                if self._blocked_dir_counts.get((wram.map_key, wram.x, wram.y, d), 0) >= 2
            ]
            if blocked:
                notes.append(
                    f"Blocked overworld directions from current tile ({wram.x},{wram.y}): "
                    f"{', '.join(blocked)} — choose an open direction instead."
                )
            if (wram.map_key, wram.x, wram.y, self._current_tile_facing) in self._exhausted_dialog_keys:
                notes.append(
                    f"Already interacted/talked at ({wram.x},{wram.y}) facing {self._current_tile_facing} "
                    "with no state progress — if in overworld, move away instead of pressing A again."
                )
        ui_noops = [a for a, cnt in self._ui_noop_counts.get(frame_dhash, {}).items() if cnt >= 2]
        if ui_noops:
            notes.append(
                f"Buttons with zero visual effect on this exact UI frame: {', '.join(ui_noops)} — pick another button."
            )
        return "\n".join(notes)

    def _apply_reflex_action_mask(
        self,
        decision: DecisionResult,
        wram: WramSnapshot,
        frame_dhash: str,
    ) -> str | None:
        if decision.scene == "overworld" and self.enable_wram_probe and wram.in_game:
            disallowed = {
                d
                for d in ("UP", "DOWN", "LEFT", "RIGHT")
                if self._blocked_dir_counts.get((wram.map_key, wram.x, wram.y, d), 0) >= 2
            }
            if (wram.map_key, wram.x, wram.y, self._current_tile_facing) in self._exhausted_dialog_keys:
                disallowed.add("A")
            if decision.action in disallowed:
                candidates = [c for c in ("DOWN", "RIGHT", "LEFT", "UP", "A", "B") if c not in disallowed]
                if candidates:
                    orig = decision.action
                    replacement = max(candidates, key=lambda c: decision.action_probabilities.get(c, 0.0))
                    decision.action = replacement
                    decision.action_confidence = max(
                        decision.action_confidence,
                        decision.action_probabilities.get(replacement, 0.0),
                        0.48,
                    )
                    return f"reflex_masked({orig}->{replacement})"
        elif decision.scene != "overworld":
            disallowed_ui = {a for a, cnt in self._ui_noop_counts.get(frame_dhash, {}).items() if cnt >= 2}
            if decision.action in disallowed_ui:
                candidates = [c for c in ("START", "DOWN", "B", "A", "RIGHT", "LEFT", "UP") if c not in disallowed_ui]
                if candidates:
                    orig = decision.action
                    replacement = max(candidates, key=lambda c: decision.action_probabilities.get(c, 0.0))
                    decision.action = replacement
                    decision.action_confidence = max(
                        decision.action_confidence,
                        decision.action_probabilities.get(replacement, 0.0),
                        0.50,
                    )
                    return f"ui_noop_masked({orig}->{replacement})"
        return None

    async def _execute_action(self, action: str, scene_hint: str) -> int:
        if self.action_executor is not None:
            return await self.action_executor(action, scene_hint)
        return self.emulator.execute_action(
            action,
            scene_hint=scene_hint,
            speed_multiplier=self.speed_multiplier,
        )

    def _is_planner_running(self) -> bool:
        return self._bg_planner_task is not None and not self._bg_planner_task.done()

    @staticmethod
    def _is_confident_grid_move(decision: DecisionResult) -> bool:
        """Detect 2D Manhattan path ties where probability splits across 2 valid orthogonal moves."""
        if decision.scene != "overworld" or decision.action not in {"UP", "DOWN", "LEFT", "RIGHT"}:
            return False
        if decision.needs_planner_prob >= 0.40:
            return False
        dir_probs = sorted(
            (decision.action_probabilities.get(d, 0.0) for d in ("UP", "DOWN", "LEFT", "RIGHT")),
            reverse=True,
        )
        return (dir_probs[0] + dir_probs[1]) >= 0.60 and dir_probs[0] >= 0.25

    def _spawn_bg_planner(
        self,
        trigger_reason: str,
        ai_image_b64: str,
        wram: WramSnapshot,
        *,
        preempt: bool = False,
    ) -> bool:
        """Launch System 2 asynchronously in the background without freezing GBA video or System 1."""
        if self._is_planner_running():
            if not preempt:
                return False
            self._bg_plan_epoch += 1
            if self._bg_planner_task is not None:
                self._bg_planner_task.cancel()

        self._bg_plan_epoch += 1
        my_epoch = self._bg_plan_epoch
        origin_map_key = wram.map_key if (self.enable_wram_probe and wram.in_game) else None

        async def _runner() -> PlannerResult:
            try:
                res = await self._run_planner(
                    trigger_reason,
                    ai_image_b64,
                    wram,
                    plan_epoch=my_epoch,
                    origin_map_key=origin_map_key,
                )
                if my_epoch == self._bg_plan_epoch:
                    if self.verbose_diagnostics:
                        tools_txt = ", ".join(t.name for t in res.tool_calls) or "none"
                        p_hit = res.usage.cache_hit_rate * 100.0
                        plan_line = (
                            f"  [SYS2 DONE] trigger={trigger_reason} | rounds={res.rounds_used} | "
                            f"tools=[{tools_txt}] | lat={res.latency_ms:.0f}ms | "
                            f"cache={p_hit:.1f}% | sub_goal={self.quest_state.sub_goal[:96]}"
                        )
                        self.diag_log.append(plan_line)
                        logger.info("%s", plan_line)
                    await self._emit(self.build_studio_payload(planner_streaming=False, include_frames=False))
                return res
            except asyncio.CancelledError:
                if my_epoch != self._bg_plan_epoch:
                    logger.info("Preempted obsolete background System 2 planner (trigger=%s)", trigger_reason)
                    return PlannerResult(trigger_reason=trigger_reason)
                raise
            except Exception:
                logger.exception("Background System 2 planner failed for trigger=%s", trigger_reason)
                if my_epoch == self._bg_plan_epoch:
                    self.live_reasoning = f"[System 2 error on {trigger_reason}; continuing with System 1]"
                    await self._emit(self.build_studio_payload(planner_streaming=False, include_frames=False))
                return PlannerResult(trigger_reason=trigger_reason)

        self._bg_planner_task = asyncio.create_task(_runner(), name="sys2-async-planner")
        return True

    def _is_sys1_free(self) -> bool:
        return self.effective_ai_mode == "mock" or (
            self.settings.is_local_endpoint(self.settings.decisions_base_url)
            and not self.settings.decisions_api_key.strip()
        )

    def _is_sys2_free(self) -> bool:
        return self.effective_ai_mode == "mock" or (
            self.settings.is_local_endpoint(self.settings.planner_base_url)
            and not self.settings.planner_api_key.strip()
        )

    def save_checkpoint(self, slot: str, *, is_autosave: bool = False) -> SaveSlotInfo:
        """Persist GBA SaveState + SRAM + companion AI context (`QuestState`, step count, telemetry)."""
        if is_autosave:
            self.telemetry.autosave_count += 1
            self.telemetry.last_autosave_slot = slot
            self.telemetry.last_autosave_step = self.step_count

        ai_context: dict[str, Any] = {
            "step_count": self.step_count,
            "quest_state": self.quest_state.model_dump(),
            "telemetry": self.telemetry.model_dump(),
            "last_scene": self.last_scene,
            "last_map_key": self.last_map_key,
        }
        return self.emulator.save_state(slot, step=self.step_count, ai_context=ai_context)

    def load_checkpoint(self, slot: str) -> SaveSlotInfo:
        """Restore GBA SaveState and companion AI context (if stored in slot metadata)."""
        info = self.emulator.load_state(slot)
        self.last_native_frame = self.emulator.get_frame_image()
        self.last_wram = self.emulator.read_wram_snapshot()
        self.stuck_detector.reset()
        self._reset_navigation_memory()
        self._awaiting_bg_plan = False
        self._steps_since_last_plan = 999

        ctx = info.ai_context
        if isinstance(ctx, dict):
            self.step_count = int(ctx.get("step_count", info.step or self.step_count))
            if isinstance(ctx.get("quest_state"), dict):
                self.quest_state = QuestState.model_validate(ctx["quest_state"])
            if isinstance(ctx.get("telemetry"), dict):
                self.telemetry = TelemetrySummary.model_validate(ctx["telemetry"])
                self.telemetry.total_steps = self.step_count
            if ctx.get("last_scene"):
                self.last_scene = ctx["last_scene"]
            self.last_map_key = ctx.get("last_map_key") or (
                self.last_wram.map_key if self.last_wram.in_game else None
            )
            self.has_planned_once = True
        elif self.last_wram.in_game:
            self.last_map_key = self.last_wram.map_key

        self._known_badge_mask = self.last_wram.badge_mask if self.last_wram.in_game else 0
        self._last_party_count = self.last_wram.party_count if self.last_wram.in_game else None
        self.last_ai_frame = prepare_ai_frame(
            self.last_native_frame,
            scale=self.settings.vision_scale,
            enable_grid_overlay=self.enable_grid_overlay,
            scene_hint=self.last_scene,
        )
        return info

    def _maybe_autosave(self, prev_map_key: str | None, post_wram: WramSnapshot) -> str | None:
        if not self.settings.autosave_enabled:
            return None

        # 1. Permanent Gym Badge milestone checkpoint
        if (
            self.settings.autosave_on_badge
            and post_wram.in_game
            and (post_wram.badge_mask & ~self._known_badge_mask) != 0
        ):
            self._known_badge_mask = post_wram.badge_mask
            newest = post_wram.badges[-1].lower() if post_wram.badges else "new"
            badge_slot = f"badge_{len(post_wram.badges)}_{newest}"
            self.save_checkpoint(badge_slot, is_autosave=True)
            self.save_checkpoint("autosave_latest", is_autosave=True)
            logger.info("Milestone auto-save written: %s (step %d)", badge_slot, self.step_count)
            return badge_slot

        # 2. Periodic rolling checkpoint (`autosave_latest` -> rotates `autosave_prev`)
        if self.step_count > 0 and self.step_count % self.settings.autosave_interval_steps == 0:
            self.save_checkpoint("autosave_latest", is_autosave=True)
            logger.info("Periodic auto-save written: autosave_latest (step %d)", self.step_count)
            return "autosave_latest"

        # 3. Throttled map transition checkpoint
        if (
            self.settings.autosave_on_map_change
            and post_wram.in_game
            and prev_map_key is not None
            and post_wram.map_key != prev_map_key
            and (self.step_count - self._last_map_autosave_step) >= 15
        ):
            self._last_map_autosave_step = self.step_count
            self.save_checkpoint("autosave_map", is_autosave=True)
            logger.info("Map transition auto-save written: autosave_map -> %s", post_wram.map_name)
            return "autosave_map"

        return None

    def request_force_planner(self, reason: str = "manual_studio_trigger") -> None:
        self._pending_forced_plan_reason = reason

    def update_runtime_options(
        self,
        *,
        speed_multiplier: float | None = None,
        enable_grid_overlay: bool | None = None,
        enable_wram_probe: bool | None = None,
        planner_reasoning_effort: str | None = None,
    ) -> None:
        if speed_multiplier is not None:
            self.speed_multiplier = max(0.25, min(8.0, float(speed_multiplier)))
        if enable_grid_overlay is not None:
            self.enable_grid_overlay = bool(enable_grid_overlay)
        if enable_wram_probe is not None:
            self.enable_wram_probe = bool(enable_wram_probe)
        if planner_reasoning_effort is not None:
            cleaned = planner_reasoning_effort.strip().lower()
            if cleaned in {"disabled", "none", "off", "low", "medium", "high", "max", ""}:
                self.settings.planner_reasoning_effort = cleaned
                self.settings.planner_thinking_enabled = cleaned not in {"disabled", "none", "off"}
                if hasattr(self.planner_client, "settings"):
                    self.planner_client.settings.planner_reasoning_effort = cleaned
                    self.planner_client.settings.planner_thinking_enabled = (
                        self.settings.planner_thinking_enabled
                    )

    async def manual_action(self, action: str) -> dict[str, Any]:
        """Allow the human operator in Console mode to directly press a GBA button."""
        self._awaiting_bg_plan = False
        async with self._step_lock:
            act_u = action.upper()
            self._active_dialog_origin = None
            if act_u in {"UP", "DOWN", "LEFT", "RIGHT"}:
                self._current_tile_facing = act_u
            await self._execute_action(action, scene_hint=self.last_scene)
            self.last_native_frame = self.emulator.get_frame_image()
            self.last_ai_frame = prepare_ai_frame(
                self.last_native_frame,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=self.last_scene,
            )
            self.last_wram = self.emulator.read_wram_snapshot()
            self.step_count += 1
            rec = StepRecord(
                step=self.step_count,
                scene=self.last_scene,
                action=action.upper(),
                confidence=1.0,
                needs_planner_prob=0.0,
                action_probabilities={action.upper(): 1.0},
                wram=self.last_wram if self.enable_wram_probe else None,
                frame_dhash=compute_dhash(self.last_native_frame),
            )
            self.recent_steps.append(rec)
            self.recent_steps = self.recent_steps[-20:]
            self.telemetry.total_steps = self.step_count
            snap = self.build_studio_payload(latest_record=rec)
            await self._emit(snap)
            return snap

    def _evaluate_pre_triggers(self, wram: WramSnapshot) -> str | None:
        if self._pending_forced_plan_reason:
            reason = self._pending_forced_plan_reason
            self._pending_forced_plan_reason = None
            self._steps_since_last_plan = 999
            return reason
        if not self.has_planned_once:
            return "cold_start"
        if self.enable_wram_probe and wram.in_game:
            if self.last_map_key is not None and wram.map_key != self.last_map_key:
                self._steps_since_last_plan = 999
                return f"map_transition({self.last_map_key}->{wram.map_key}:{wram.map_name})"
            if self._last_party_count is not None and wram.party_count != self._last_party_count:
                self._steps_since_last_plan = 999
                return f"party_changed({self._last_party_count}->{wram.party_count})"
        return None

    def _evaluate_post_triggers(
        self,
        decision: DecisionResult,
        stuck: bool,
        stuck_reason: str,
        prev_scene: SceneType,
    ) -> str | None:
        if decision.refused_questions:
            return f"decision_refusal({','.join(decision.refused_questions)})"
        if stuck:
            return stuck_reason
        if decision.scene == "trainer_battle" and prev_scene != "trainer_battle":
            return "key_trainer_or_gym_battle"
        if self._steps_since_last_plan >= self.settings.planner_cooldown_steps:
            if (
                decision.action_confidence < self.settings.confidence_threshold
                and not self._is_confident_grid_move(decision)
            ):
                return f"low_confidence({decision.action_confidence:.2f}<{self.settings.confidence_threshold:.2f})"
            if decision.needs_planner_prob > self.settings.needs_planner_threshold:
                return f"needs_planner({decision.needs_planner_prob:.2f}>{self.settings.needs_planner_threshold:.2f})"
        return None

    async def _run_planner(
        self,
        trigger_reason: str,
        ai_image_b64: str,
        wram: WramSnapshot,
        *,
        plan_epoch: int | None = None,
        origin_map_key: str | None = None,
    ) -> PlannerResult:
        self.planner_active = True
        self.live_reasoning = f"Waking System 2 ({trigger_reason})..."
        await self._emit(
            self.build_studio_payload(planner_streaming=True, include_frames=not self.async_planner)
        )

        async def _on_update(reasoning: str, traces: list[ToolCallTrace], snippets: list[str]) -> None:
            if plan_epoch is not None and plan_epoch != self._bg_plan_epoch:
                return
            self.live_reasoning = reasoning
            self.live_tool_calls = list(traces)
            self.live_snippets = list(snippets)
            await self._emit(
                self.build_studio_payload(planner_streaming=True, include_frames=not self.async_planner)
            )

        try:
            result = await self.planner_client.plan(
                walkthrough=self.walkthrough,
                quest_state=self.quest_state,
                recent_steps=self.recent_steps[-8:],
                wram=wram if self.enable_wram_probe else None,
                enable_wram_probe=self.enable_wram_probe,
                trigger_reason=trigger_reason,
                image_b64=ai_image_b64,
                current_step=self.step_count,
                on_update=_on_update,
            )
            self.telemetry.record_usage(
                result.usage,
                result.latency_ms,
                is_planner=True,
                cost_usd=compute_call_cost_usd(
                    result.usage,
                    self.settings,
                    is_planner=True,
                    is_free=self._is_sys2_free(),
                ),
            )
            is_stale_epoch = plan_epoch is not None and plan_epoch != self._bg_plan_epoch
            is_stale_map = (
                self.async_planner
                and self.enable_wram_probe
                and origin_map_key is not None
                and self.last_wram.in_game
                and self.last_wram.map_key != origin_map_key
            )
            if is_stale_epoch or is_stale_map:
                logger.info(
                    "Discarded stale async System 2 plan (trigger=%s, origin_map=%s, current_map=%s)",
                    trigger_reason,
                    origin_map_key,
                    self.last_wram.map_key if self.last_wram.in_game else "none",
                )
                if is_stale_map and not is_stale_epoch:
                    self._pending_forced_plan_reason = (
                        f"map_changed_during_plan({origin_map_key}->{self.last_wram.map_key}:{self.last_wram.map_name})"
                    )
            else:
                self.has_planned_once = True
                self.last_planner = result
                self.live_reasoning = result.reasoning_content or result.final_summary
                self.live_tool_calls = result.tool_calls
                self.live_snippets = result.retrieved_snippets
                if result.updated_quest is not None:
                    self.quest_state = result.updated_quest
                self.stuck_detector.reset()
                self._steps_since_last_plan = 0
            return result
        finally:
            if plan_epoch is None or plan_epoch == self._bg_plan_epoch:
                self.planner_active = False
                self._awaiting_bg_plan = False

    async def step_once(self) -> StepRecord:
        """Execute one complete System 1 (+ on-demand System 2) perception-decision-action cycle."""
        # If previously holding for an async System 2 plan, wait cleanly outside `_step_lock`
        # instead of spinning redundant `/v1/decisions` API calls.
        while (
            self.async_planner
            and self._awaiting_bg_plan
            and self._is_planner_running()
            and not self.paused
            and not self._stop_event.is_set()
        ):
            await asyncio.sleep(0.05)

        async with self._step_lock:
            native_img = self.emulator.get_frame_image()
            wram = self.emulator.read_wram_snapshot()
            frame_dhash = compute_dhash(native_img)
            ui_sig = compute_ui_signature(native_img)
            ai_img = prepare_ai_frame(
                native_img,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=self.last_scene,
            )
            _, ai_b64 = encode_png_base64(ai_img)

            self.last_native_frame = native_img
            self.last_ai_frame = ai_img
            self.last_wram = wram

            planner_triggered = False
            planner_reason = ""

            # 1. Pre-decision System 2 triggers (cold start, map change, party milestone, manual replan)
            prev_map_key = self.last_map_key
            pre_trigger = self._evaluate_pre_triggers(wram)
            if wram.in_game:
                self.last_map_key = wram.map_key
                self._last_party_count = wram.party_count
            if pre_trigger is not None:
                planner_triggered = True
                planner_reason = pre_trigger
                if self.async_planner:
                    # Mark as scheduled so cold_start does not fire every frame while task runs;
                    # preempt any stale older map/state background planner immediately!
                    self.has_planned_once = True
                    self._spawn_bg_planner(pre_trigger, ai_b64, wram, preempt=True)
                else:
                    await self._run_planner(pre_trigger, ai_b64, wram)

            # 2. System 1 Fast Intuition Decision (single `/v1/decisions` forward pass)
            chapter_md = self.walkthrough.get_document_markdown(self.quest_state.chapter_id)
            nav_extra_context = self._build_navigation_memory_context(wram, ui_sig)
            decision = await self.decisions_client.decide(
                walkthrough_chapter_md=chapter_md,
                quest_state=self.quest_state,
                recent_steps=self.recent_steps[-8:],
                wram=wram if self.enable_wram_probe else None,
                enable_wram_probe=self.enable_wram_probe,
                image_b64=ai_b64,
                extra_context=nav_extra_context,
            )

            # Complete pending overworld dialog tracking once we return to overworld
            if decision.scene == "overworld" and self._active_dialog_origin is not None:
                origin_key, start_sig = self._active_dialog_origin
                self._active_dialog_origin = None
                if (
                    wram.in_game
                    and (wram.map_key, wram.x, wram.y) == origin_key[:3]
                    and self._progress_signature(wram) == start_sig
                ):
                    self._exhausted_dialog_keys.add(origin_key)

            mask_warning = self._apply_reflex_action_mask(decision, wram, ui_sig)
            self.last_decision = decision
            self.telemetry.record_usage(
                decision.usage,
                decision.latency_ms,
                is_planner=False,
                cost_usd=compute_call_cost_usd(
                    decision.usage,
                    self.settings,
                    is_planner=False,
                    is_free=self._is_sys1_free(),
                ),
            )

            prev_scene = self.last_scene
            self.last_scene = decision.scene

            # 3. Stuck detection + post-decision System 2 triggers
            is_stuck, stuck_reason = self.stuck_detector.record(
                action=decision.action,
                scene=decision.scene,
                frame_dhash=ui_sig if decision.scene != "overworld" else frame_dhash,
                wram=wram,
                enable_wram_probe=self.enable_wram_probe,
            )

            if not planner_triggered:
                post_trigger = self._evaluate_post_triggers(decision, is_stuck, stuck_reason, prev_scene)
                if post_trigger is not None:
                    if self.async_planner:
                        if self._spawn_bg_planner(post_trigger, ai_b64, wram):
                            planner_triggered = True
                            planner_reason = post_trigger
                    else:
                        planner_triggered = True
                        planner_reason = post_trigger
                        await self._run_planner(post_trigger, ai_b64, wram)
                        # Re-evaluate System 1 once with freshly updated QuestState for an informed action
                        chapter_md = self.walkthrough.get_document_markdown(self.quest_state.chapter_id)
                        nav_extra_context = self._build_navigation_memory_context(wram, ui_sig)
                        decision = await self.decisions_client.decide(
                            walkthrough_chapter_md=chapter_md,
                            quest_state=self.quest_state,
                            recent_steps=self.recent_steps[-8:],
                            wram=wram if self.enable_wram_probe else None,
                            enable_wram_probe=self.enable_wram_probe,
                            image_b64=ai_b64,
                            extra_context=nav_extra_context,
                        )
                        re_mask_warning = self._apply_reflex_action_mask(decision, wram, ui_sig)
                        if re_mask_warning is not None:
                            mask_warning = re_mask_warning
                        self.last_decision = decision
                        self.last_scene = decision.scene
                        self.telemetry.record_usage(
                            decision.usage,
                            decision.latency_ms,
                            is_planner=False,
                            cost_usd=compute_call_cost_usd(
                                decision.usage,
                                self.settings,
                                is_planner=False,
                                is_free=self._is_sys1_free(),
                            ),
                        )

            # 4. Execute chosen GBA action (or hold cleanly while uncertain + background System 2 is thinking)
            executed_action = decision.action
            held_for_plan = False
            if self.async_planner and self._is_planner_running():
                in_grace = self._steps_since_last_plan < self.settings.planner_cooldown_steps
                safe_to_continue = (
                    not is_stuck
                    and not decision.refused_questions
                    and (
                        in_grace
                        or decision.action_confidence >= self.settings.async_continue_confidence
                        or self._is_confident_grid_move(decision)
                        or (
                            decision.scene in {"dialog", "cutscene_or_title"}
                            and decision.action in {"A", "B", "START", "WAIT"}
                            and decision.action_confidence >= 0.40
                        )
                    )
                )
                if safe_to_continue:
                    await self._execute_action(decision.action, decision.scene)
                else:
                    # Low confidence / stuck while System 2 is actively calculating detour:
                    # mark `_awaiting_bg_plan` so `run_forever`/`step_once` wait cleanly without spinning System 1!
                    self._awaiting_bg_plan = True
                    held_for_plan = True
                    executed_action = "WAIT"
                    await asyncio.sleep(0.05)
            else:
                await self._execute_action(decision.action, decision.scene)

            if executed_action != "WAIT":
                self._steps_since_last_plan += 1

            # Capture settled post-action frame & WRAM for the live broadcast studio
            post_native = self.emulator.get_frame_image()
            post_wram = self.emulator.read_wram_snapshot()
            post_ai = prepare_ai_frame(
                post_native,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=self.last_scene,
            )
            self.last_native_frame = post_native
            self.last_ai_frame = post_ai
            self.last_wram = post_wram

            self.step_count += 1
            self.telemetry.total_steps = self.step_count
            saved_slot = self._maybe_autosave(prev_map_key=prev_map_key, post_wram=post_wram)

            post_dhash = compute_dhash(post_native)
            post_ui_sig = compute_ui_signature(post_native)
            pre_pos_str = f"{wram.map_name}@({wram.x},{wram.y})" if wram.in_game else "Title/Cutscene"
            post_pos_str = f"{post_wram.map_name}@({post_wram.x},{post_wram.y})" if post_wram.in_game else "Title/Cutscene"

            diag_warnings: list[str] = []
            if mask_warning:
                diag_warnings.append(mask_warning)
            if wram.in_game and post_wram.in_game and wram.map_key != post_wram.map_key:
                outcome = "WARPED"
            elif wram.in_game and post_wram.in_game and (wram.x, wram.y) != (post_wram.x, post_wram.y):
                outcome = "MOVED"
            elif (
                decision.scene == "overworld"
                and executed_action in {"UP", "DOWN", "LEFT", "RIGHT"}
                and wram.in_game
                and (wram.x, wram.y) == (post_wram.x, post_wram.y)
            ):
                if _outer_screen_changed(native_img, post_native):
                    outcome = "ANIMATING"
                    self.stuck_detector.no_progress_streak = 0
                else:
                    outcome = "BLOCKED"
                    diag_warnings.append("move_blocked_by_obstacle_or_npc")
            elif held_for_plan or (executed_action == "WAIT" and self._is_planner_running()):
                outcome = "HOLD_FOR_PLAN"
            elif frame_dhash != post_dhash or ui_sig != post_ui_sig:
                outcome = "VISUAL_ADVANCE"
            else:
                outcome = "VISUAL_STATIC"
                if executed_action in {"A", "B"}:
                    diag_warnings.append("screen_unchanged_after_confirm")

            # Update short-term spatial/NPC/UI navigation memory from observed action outcome
            if wram.in_game and post_wram.in_game and wram.map_key != post_wram.map_key:
                self._reset_navigation_memory()
            elif wram.in_game and post_wram.in_game and (wram.x, wram.y) != (post_wram.x, post_wram.y):
                self._current_tile_facing = (
                    executed_action if executed_action in {"UP", "DOWN", "LEFT", "RIGHT"} else "INITIAL"
                )
                px, py = post_wram.x, post_wram.y
                self._blocked_dir_counts = {
                    k: v
                    for k, v in self._blocked_dir_counts.items()
                    if k[0] == post_wram.map_key and abs(k[1] - px) + abs(k[2] - py) <= 4
                }
                self._exhausted_dialog_keys = {
                    k
                    for k in self._exhausted_dialog_keys
                    if k[0] == post_wram.map_key and abs(k[1] - px) + abs(k[2] - py) <= 4
                }
            elif decision.scene == "overworld" and wram.in_game:
                if executed_action in {"UP", "DOWN", "LEFT", "RIGHT"}:
                    if outcome == "BLOCKED":
                        delta = 2 if _player_sprite_unchanged(native_img, post_native) else 1
                        bkey = (wram.map_key, wram.x, wram.y, executed_action)
                        self._blocked_dir_counts[bkey] = self._blocked_dir_counts.get(bkey, 0) + delta
                    self._current_tile_facing = executed_action
                elif executed_action == "A":
                    origin_key = (wram.map_key, wram.x, wram.y, self._current_tile_facing)
                    if outcome == "VISUAL_STATIC":
                        self._exhausted_dialog_keys.add(origin_key)
                    else:
                        self._active_dialog_origin = (origin_key, self._progress_signature(wram))

            if decision.scene != "overworld" and executed_action != "WAIT" and outcome == "VISUAL_STATIC":
                bucket = self._ui_noop_counts.setdefault(ui_sig, {})
                bucket[executed_action] = bucket.get(executed_action, 0) + 1
                if len(self._ui_noop_counts) > 16:
                    oldest_key = next(iter(self._ui_noop_counts))
                    self._ui_noop_counts.pop(oldest_key, None)

            if decision.action_confidence < 0.45:
                diag_warnings.append(f"low_conf({decision.action_confidence:.2f})")
            if self.stuck_detector.no_progress_streak >= 2:
                diag_warnings.append(f"stuck_streak={self.stuck_detector.no_progress_streak}")

            top_actions = [
                f"{k}:{v * 100:.0f}%"
                for k, v in sorted(
                    decision.action_probabilities.items(),
                    key=lambda kv: kv[1],
                    reverse=True,
                )[:3]
                if v > 0.005
            ]

            record = StepRecord(
                step=self.step_count,
                scene=decision.scene,
                action=executed_action,
                confidence=decision.action_confidence,
                needs_planner_prob=decision.needs_planner_prob,
                action_probabilities=decision.action_probabilities,
                top_actions=top_actions,
                latency_ms=decision.latency_ms,
                wram=post_wram if self.enable_wram_probe else None,
                pre_pos=pre_pos_str,
                post_pos=post_pos_str,
                outcome=outcome,
                diag_warnings=diag_warnings,
                frame_dhash=post_dhash,
                stuck_score=self.stuck_detector.no_progress_streak,
                planner_triggered=planner_triggered,
                planner_reason=planner_reason,
                sys1_usage=decision.usage,
            )
            self.recent_steps.append(record)
            self.recent_steps = self.recent_steps[-20:]

            diag_line = self._format_step_diagnostic(record, saved_slot=saved_slot)
            self.diag_log.append(diag_line)
            if self.verbose_diagnostics:
                logger.info("%s", diag_line)
                if planner_triggered and not self.async_planner and self.last_planner is not None:
                    p = self.last_planner
                    tools_txt = ", ".join(t.name for t in p.tool_calls) or "none"
                    p_hit = p.usage.cache_hit_rate * 100.0
                    plan_line = (
                        f"  [SYS2 PLAN] trigger={planner_reason} | rounds={p.rounds_used} | "
                        f"tools=[{tools_txt}] | lat={p.latency_ms:.0f}ms | "
                        f"cache={p_hit:.1f}% | sub_goal={self.quest_state.sub_goal[:96]}"
                    )
                    self.diag_log.append(plan_line)
                    logger.info("%s", plan_line)
                elif planner_triggered and self.async_planner:
                    spawn_line = f"  [SYS2 ASYNC] launched background planner (trigger={planner_reason})"
                    self.diag_log.append(spawn_line)
                    logger.info("%s", spawn_line)

            await self._emit(self.build_studio_payload(latest_record=record))
            return record

    def _format_step_diagnostic(self, record: StepRecord, *, saved_slot: str | None = None) -> str:
        top_txt = ",".join(record.top_actions)
        hit = record.sys1_usage.cache_hit_rate * 100.0
        warn_txt = f" WARN=[{','.join(record.diag_warnings)}]" if record.diag_warnings else ""
        save_txt = f" [SAVE:{saved_slot}]" if saved_slot else ""
        return (
            f"[#{record.step:04d}] {record.scene:<10} | {record.pre_pos} --({record.action})--> "
            f"{record.post_pos} [{record.outcome}] | conf={record.confidence:.2f} top=[{top_txt}] | "
            f"plan_p={record.needs_planner_prob:.2f} | {record.latency_ms:.0f}ms cache={hit:.0f}% "
            f"cost=${self.telemetry.total_cost_usd:.4f}{save_txt}{warn_txt}"
        )

    def build_studio_payload(
        self,
        latest_record: StepRecord | None = None,
        planner_streaming: bool = False,
        include_frames: bool = True,
    ) -> dict[str, Any]:
        """Build complete JSON-serializable state snapshot for WebSocket broadcast and MP4 HUD."""
        native_b64 = ""
        ai_b64 = ""
        if include_frames:
            _, native_b64 = encode_png_base64(self.last_native_frame)
            _, ai_b64 = encode_png_base64(self.last_ai_frame)
        return {
            "type": "studio_state",
            "step": self.step_count,
            "paused": self.paused,
            "planner_active": self.planner_active,
            "planner_streaming": planner_streaming,
            "async_dual_brain": self.async_planner,
            "backend": self.emulator.backend_name,
            "ai_mode": self.effective_ai_mode,
            "options": {
                "speed_multiplier": self.speed_multiplier,
                "enable_grid_overlay": self.enable_grid_overlay,
                "enable_wram_probe": self.enable_wram_probe,
                "planner_reasoning_effort": (
                    "disabled"
                    if not self.settings.planner_thinking_enabled
                    else (self.settings.planner_reasoning_effort or "low")
                ),
                "confidence_threshold": self.settings.confidence_threshold,
                "needs_planner_threshold": self.settings.needs_planner_threshold,
            },
            "frame_native_b64": native_b64,
            "frame_ai_b64": ai_b64,
            "last_action": self.emulator.last_action,
            "scene": self.last_scene,
            "wram": self.last_wram.model_dump(),
            "quest_state": self.quest_state.model_dump(),
            "decision": self.last_decision.model_dump() if self.last_decision else None,
            "planner": {
                "active": self.planner_active,
                "reasoning": self.live_reasoning,
                "summary": self.last_planner.final_summary if self.last_planner else "",
                "trigger_reason": self.last_planner.trigger_reason if self.last_planner else "",
                "tool_calls": [t.model_dump() for t in self.live_tool_calls],
                "retrieved_snippets": list(self.live_snippets),
                "model": self.last_planner.model if self.last_planner else self.settings.planner_model,
            },
            "telemetry": self.telemetry.model_dump(),
            "recent_steps": [r.model_dump() for r in self.recent_steps[-8:]],
            "diagnostics": list(self.diag_log),
            "latest_record": latest_record.model_dump() if latest_record else None,
        }

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                await self.on_event(payload)
            except Exception:
                logger.exception("Error in DualBrainLoop event callback")

    async def run_forever(self) -> None:
        """Continuous autopilot loop respecting pause state and speed multiplier."""
        self._stop_event.clear()
        while not self._stop_event.is_set():
            if self.paused:
                await asyncio.sleep(0.1)
                continue
            if self.async_planner and self._awaiting_bg_plan and self._is_planner_running():
                await asyncio.sleep(0.08)
                continue
            try:
                await self.step_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error during DualBrainLoop step; pausing for safety")
                self.paused = True
                await self._emit(self.build_studio_payload())
                continue
            delay = self.settings.step_delay_seconds / max(0.25, self.speed_multiplier)
            if delay > 0:
                await asyncio.sleep(delay)

    def stop(self) -> None:
        self._stop_event.set()

    async def aclose(self) -> None:
        self.stop()
        if self._bg_planner_task is not None and not self._bg_planner_task.done():
            self._bg_planner_task.cancel()
            try:
                await self._bg_planner_task
            except asyncio.CancelledError:
                pass
            self._bg_planner_task = None
        if (
            self.settings.autosave_enabled
            and self.step_count > 0
            and self.step_count > self.telemetry.last_autosave_step
        ):
            try:
                self.save_checkpoint("autosave_latest", is_autosave=True)
                logger.info("Exit auto-save written: autosave_latest (step %d)", self.step_count)
            except Exception:
                logger.exception("Failed to write exit auto-save")
        await self.decisions_client.aclose()
        await self.planner_client.aclose()
