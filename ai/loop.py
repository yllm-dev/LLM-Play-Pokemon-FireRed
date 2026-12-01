from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
from PIL import Image

from adapters import GameAdapter, create_game_adapter
from ai.decisions_client import BaseDecisionsClient, DecisionsClient, MockDecisionsClient
from ai.models import (
    ALL_SCENES,
    CampaignPlan,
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
from harness import (
    DirectedGridPathfinder,
    MechanicalSkillRunner,
    SkillSpec,
    VisualOdometry,
    VisualPose,
    WorldMemory,
    detect_choice_box_with_dialog,
    detect_text_entry_screen,
    inspect_text_entry_keyboard,
)
from walkthrough.index import WalkthroughIndex

logger = logging.getLogger(__name__)

_OPPOSITE_DIR: dict[str, str] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}

_ADAPTER_SCENE_MAP: dict[str, SceneType] = {
    "overworld": "overworld",
    "battle": "wild_battle",
    "wild_battle": "wild_battle",
    "trainer_battle": "trainer_battle",
    "dialog": "dialog",
    "menu": "menu",
    "title": "cutscene_or_title",
    "cutscene_or_title": "cutscene_or_title",
}


def _outer_screen_changed(pre_img: Image.Image, post_img: Image.Image, threshold: float = 0.035) -> bool:
    """Detect genuine screen-wide cutscenes/camera pans while ignoring player rotation and wandering NPCs."""
    a = np.asarray(pre_img, dtype=np.int16)
    b = np.asarray(post_img, dtype=np.int16)
    if a.shape != b.shape or a.shape[0] < 96 or a.shape[1] < 128:
        return False
    diff = np.abs(a - b)
    # Mask the full 16x32 player sprite column (head/hat in row 4 `64:80` + body/feet in row 5 `80:96`)
    diff[64:96, 112:128, :] = 0
    if float(diff.mean() / 255.0) > threshold:
        return True
    # Count how many 16x16 tiles changed meaningfully: 1-2 wandering NPCs affect <=8 tiles,
    # whereas camera scrolling, fades, or cutscene text boxes affect >=20 of the 150 tiles.
    if diff.shape[0] == 160 and diff.shape[1] == 240:
        tile_diffs = diff.reshape(10, 16, 15, 16, diff.shape[2]).mean(axis=(1, 3, 4)) / 255.0
        return int(np.sum(tile_diffs > 0.025)) >= 20
    return False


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
        self._ui_action_window: deque[str] = deque(maxlen=8)
        self._wait_streak: int = 0
        self.no_progress_streak: int = 0
        self.last_reason: str = ""

    def reset(self) -> None:
        self._pos_window.clear()
        self._hash_window.clear()
        self._ui_hash_window.clear()
        self._ui_action_window.clear()
        self._wait_streak = 0
        self.no_progress_streak = 0
        self.last_reason = ""

    def record(
        self,
        *,
        action: str,
        scene: SceneType,
        frame_dhash: str,
        wram: WramSnapshot | None = None,
        enable_wram_probe: bool = False,
        pose: VisualPose | None = None,
    ) -> tuple[bool, str]:
        """Record latest observation and return `(is_stuck, reason)`."""
        if action.upper() == "WAIT":
            self._wait_streak += 1
            if self._wait_streak >= 3:
                self.last_reason = "stuck_repeated_wait(3_steps)"
                return True, self.last_reason
        else:
            self._wait_streak = 0

        # Non-overworld screens (menus, naming keyboard, static dialogs): detect visual stagnation & 2-state loops
        if scene != "overworld":
            self.no_progress_streak = 0
            if action != "WAIT":
                self._ui_hash_window.append(frame_dhash)
                self._ui_action_window.append(action.upper())
                if action.upper() in {"START", "SELECT"} and len(self._ui_action_window) >= 3:
                    tail_act = list(self._ui_action_window)[-3:]
                    if len(set(tail_act)) == 1:
                        self.last_reason = f"stuck_ui_repeated_{action.lower()}(3_steps)"
                        return True, self.last_reason
                if len(self._ui_hash_window) >= 4 and len(set(list(self._ui_hash_window)[-4:])) == 1:
                    self.last_reason = "stuck_ui_visual_static(4_steps)"
                    return True, self.last_reason
                if len(self._ui_hash_window) >= 6 and len(set(list(self._ui_hash_window)[-6:])) <= 2:
                    self.last_reason = "stuck_ui_oscillation(6_steps)"
                    return True, self.last_reason
            self.last_reason = ""
            return False, ""

        self._ui_hash_window.clear()
        self._ui_action_window.clear()

        is_move = action in {"UP", "DOWN", "LEFT", "RIGHT"}
        cur_pos: tuple[str, int, int] | None = None
        if pose is not None and pose.in_overworld and pose.area_id:
            cur_pos = (pose.area_id, pose.x, pose.y)
        elif enable_wram_probe and wram is not None and wram.in_game:
            cur_pos = (wram.map_key, wram.x, wram.y)

        if cur_pos is not None:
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
            # Pure-Vision fallback without local pose: rely strictly on perceptual frame dHash repetition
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
        adapter: GameAdapter | None = None,
        on_event: StateEventCallback | None = None,
        action_executor: ActionExecutor | None = None,
        async_planner: bool = False,
    ) -> None:
        self.settings = settings
        self.emulator = emulator
        self.walkthrough = walkthrough
        self.adapter: GameAdapter = (
            adapter if adapter is not None else create_game_adapter(settings, emulator=emulator)
        )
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

        # Pure-Screen + Controller-Only Harness Core (ZERO WRAM in AI or Harness):
        # 16px VisualOdometry -> Directed WorldMemory -> A* Pathfinder -> Mechanical Skill Runner
        self.odometry = VisualOdometry()
        self.world_memory = WorldMemory()
        self.pathfinder = DirectedGridPathfinder()
        self.skill_runner = MechanicalSkillRunner()
        self.campaign_plan = CampaignPlan()

        self.quest_state = QuestState()
        self.recent_steps: list[StepRecord] = []
        self.telemetry = TelemetrySummary()
        self.stuck_detector = StuckDetector(threshold=settings.stuck_steps_threshold)

        # Runtime interactive flags (controllable live from Web Studio)
        # Iron Law: `enable_wram_probe` is permanently False for AI & Harness; `spectator_wram_hud`
        # controls ONLY the passive OBS viewer scoreboard in `build_studio_payload()`.
        self.paused: bool = False
        self.speed_multiplier: float = 1.0
        self.enable_grid_overlay: bool = settings.enable_grid_overlay
        self.enable_wram_probe: bool = False
        self.spectator_wram_hud: bool = bool(settings.spectator_wram_hud and self.adapter.supports_wram)
        self.enable_walkthrough: bool = settings.enable_walkthrough
        self.harness_nav_mode: str = settings.harness_nav_mode

        self.step_count: int = 0
        self.last_scene: SceneType = "overworld"
        self.last_map_key: str | None = None
        self.has_planned_once: bool = False
        self._pending_forced_plan_reason: str | None = None
        self.planner_active: bool = False
        self.director_active: bool = False

        self.last_decision: DecisionResult | None = None
        self.last_planner: PlannerResult | None = None
        self.live_reasoning: str = ""
        self.live_tool_calls: list[ToolCallTrace] = []
        self.live_snippets: list[str] = []
        self.last_native_frame: Image.Image = self.emulator.get_frame_image()
        self.last_ai_frame: Image.Image = self.last_native_frame
        self.last_wram: WramSnapshot = WramSnapshot(
            in_game=False,
            map_name="Screen-Only Mode",
            source="vision_only",
        )
        self._known_badge_mask: int = 0
        self._last_map_autosave_step: int = 0
        self.verbose_diagnostics: bool = True
        self.diag_log: deque[str] = deque(maxlen=40)
        self._bg_planner_task: asyncio.Task[PlannerResult] | None = None
        self._bg_director_task: asyncio.Task[PlannerResult] | None = None

        # Generic short-term spatial/interaction memory & async planner coordination (pure-screen)
        self._blocked_dir_counts: dict[tuple[str, int, int, str], int] = {}
        self._visited_tiles: set[tuple[int, int]] = set()
        self._blocked_tiles: set[tuple[int, int]] = set()
        self._exhausted_dialog_keys: set[tuple[str, int, int, str]] = set()
        self._active_dialog_origin: tuple[str, int, int, str] | None = None
        self._current_tile_facing: str = "INITIAL"
        self._ui_noop_counts: dict[str, dict[str, int]] = {}
        self._ui_transitions: dict[tuple[str, str], str] = {}
        self._last_ui_transition: tuple[str, str, str] | None = None
        self._deferred_planner_reason: str | None = None
        self._awaiting_bg_plan: bool = False
        self._steps_since_last_plan: int = 999
        self._bg_plan_epoch: int = 0
        self._was_on_text_entry: bool = False

        self._step_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

    def _reset_navigation_memory(self) -> None:
        self._blocked_dir_counts.clear()
        self._visited_tiles.clear()
        self._blocked_tiles.clear()
        self._exhausted_dialog_keys.clear()
        self._active_dialog_origin = None
        self._current_tile_facing = "INITIAL"
        self._ui_noop_counts.clear()
        self._ui_transitions.clear()
        self._last_ui_transition = None
        self._was_on_text_entry = False

    def _disallowed_ui_actions(self, ui_sig: str) -> set[str]:
        disallowed = {a for a, cnt in self._ui_noop_counts.get(ui_sig, {}).items() if cnt >= 2}
        # Anti-ping-pong boundary rule: if a directional key `d` hit a hard UI boundary on `ui_sig`
        # after we arrived via `d` (or already looped via `OPPOSITE[d]`), also exclude `OPPOSITE[d]`
        # so the cursor confirms/cancels instead of bouncing endlessly between two rows.
        for d in list(disallowed):
            opp = _OPPOSITE_DIR.get(d)
            if opp is None:
                continue
            arrived_via_d = (
                self._last_ui_transition is not None
                and self._last_ui_transition[1] == d
                and self._last_ui_transition[2] == ui_sig
            )
            if arrived_via_d or (ui_sig, opp) in self._ui_transitions:
                disallowed.add(opp)
        return disallowed

    def _current_affordances(self) -> dict[str, Any] | None:
        pose = self.odometry.pose
        if not (pose.in_overworld and pose.area_id):
            return None
        return self.world_memory.get_visual_affordances(
            pose.area_id,
            pose.x,
            pose.y,
            current_step=self.step_count,
            planned_tiles=self.skill_runner.planned_tiles,
        )

    def _detect_live_scene(self, native_img: Image.Image) -> SceneType:
        if self.emulator.backend_name == "mock":
            mock_mode = str(getattr(self.emulator, "mode", "") or "")
            if mock_mode in ALL_SCENES:
                return mock_mode  # type: ignore[return-value]
            if mock_mode in _ADAPTER_SCENE_MAP:
                return _ADAPTER_SCENE_MAP[mock_mode]
        raw_scene = self.adapter.classify_scene(np.asarray(native_img), None)
        return _ADAPTER_SCENE_MAP.get(raw_scene, "overworld")

    def _build_navigation_memory_context(
        self,
        ui_sig: str,
        raw_rgb: np.ndarray | None = None,
    ) -> str:
        notes: list[str] = []
        if raw_rgb is not None:
            kb_obs = inspect_text_entry_keyboard(raw_rgb)
            if kb_obs is not None:
                notes.append(
                    f"Text-Entry Naming Keyboard Active (pure-screen): page={kb_obs.page}, "
                    f"cursor={kb_obs.cursor}, has_typed_chars={kb_obs.has_typed_chars}. "
                    f'Call `enter_text(text="{self.settings.player_name}", clear_existing=True, submit=True)` '
                    "for closed-loop typing instead of hand-counting D-pad presses."
                )
        pose = self.odometry.pose
        if pose.in_overworld and pose.area_id:
            notes.append(
                f"Visual Odometry Pose (screen-derived local coords): "
                f"{pose.area_label} ({pose.area_id}) @ ({pose.x},{pose.y})"
            )
            ascii_map = self.world_memory.render_ascii_map(
                pose.area_id,
                pose.x,
                pose.y,
                current_step=self.step_count,
            )
            notes.append("=== ASCII TOPOLOGICAL MAP ===\n" + ascii_map)
            mem_notes = self.world_memory.get_notes_for_prompt(pose.area_id)
            if mem_notes:
                notes.append("Episodic Memory Notes:\n" + "\n".join(f"- {n}" for n in mem_notes))
            blocked = [
                d
                for d in ("UP", "DOWN", "LEFT", "RIGHT")
                if (
                    self._blocked_dir_counts.get((pose.area_id, pose.x, pose.y, d), 0) >= 2
                    or self.world_memory.is_edge_blocked(
                        pose.area_id, pose.x, pose.y, d, current_step=self.step_count
                    )
                )
            ]
            if blocked:
                notes.append(
                    f"Blocked overworld directions from current tile ({pose.x},{pose.y}): "
                    f"{', '.join(blocked)} — choose an open direction instead."
                )
            if (pose.area_id, pose.x, pose.y, self._current_tile_facing) in self._exhausted_dialog_keys:
                notes.append(
                    f"Already interacted/talked at ({pose.x},{pose.y}) facing {self._current_tile_facing} "
                    "with no state progress — if in overworld, move away instead of pressing A again."
                )
            near_visited = sorted(
                (x, y) for (x, y) in self._visited_tiles if abs(x - pose.x) + abs(y - pose.y) <= 6
            )
            near_blocked = sorted(
                (x, y) for (x, y) in self._blocked_tiles if abs(x - pose.x) + abs(y - pose.y) <= 6
            )
            if near_visited or near_blocked:
                v_str = ", ".join(f"({x},{y})" for x, y in near_visited[:24]) or "none"
                b_str = ", ".join(f"({x},{y})" for x, y in near_blocked[:16]) or "none"
                notes.append(
                    f"Self-explored on current area — passable local tiles walked on: [{v_str}]; "
                    f"confirmed solid obstacle tiles: [{b_str}]."
                )
        else:
            mem_notes = self.world_memory.get_notes_for_prompt("")
            if mem_notes:
                notes.append("Episodic Memory Notes:\n" + "\n".join(f"- {n}" for n in mem_notes))
        if self.campaign_plan.updated_at_step > 0:
            notes.append("Active Strategic Campaign Plan: " + self.campaign_plan.to_compact_text())
        ui_blocked = sorted(self._disallowed_ui_actions(ui_sig))
        if ui_blocked:
            notes.append(
                f"Clamped/looping UI buttons on this exact UI frame: {', '.join(ui_blocked)} — "
                "select a confirm/cancel action (e.g. A/B/START) instead of bouncing."
            )
        return "\n".join(notes)

    def _apply_reflex_action_mask(
        self,
        decision: DecisionResult,
        ui_sig: str,
    ) -> str | None:
        pose = self.odometry.pose
        if decision.scene == "overworld" and pose.in_overworld and pose.area_id:
            disallowed = {
                d
                for d in ("UP", "DOWN", "LEFT", "RIGHT")
                if self._blocked_dir_counts.get((pose.area_id, pose.x, pose.y, d), 0) >= 2
            }
            if (pose.area_id, pose.x, pose.y, self._current_tile_facing) in self._exhausted_dialog_keys:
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
            disallowed_ui = self._disallowed_ui_actions(ui_sig)
            if decision.action in disallowed_ui:
                candidates = [c for c in ("START", "A", "B", "DOWN", "RIGHT", "LEFT", "UP") if c not in disallowed_ui]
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
        """Detect 2D Manhattan path ties where probability splits across 2 valid ORTHOGONAL moves.

        Opposite-direction splits (e.g. UP 35% vs DOWN 35%) indicate front-back confusion,
        NOT a diagonal shortest-path tie, and must return False.
        """
        if decision.scene != "overworld" or decision.action not in {"UP", "DOWN", "LEFT", "RIGHT"}:
            return False
        if decision.needs_planner_prob >= 0.40:
            return False
        ranked = sorted(
            ((d, decision.action_probabilities.get(d, 0.0)) for d in ("UP", "DOWN", "LEFT", "RIGHT")),
            key=lambda kv: kv[1],
            reverse=True,
        )
        (d1, p1), (d2, p2) = ranked[0], ranked[1]
        if _OPPOSITE_DIR.get(d1) == d2:
            return False
        return (p1 + p2) >= 0.60 and p1 >= 0.25

    def _spawn_bg_planner(
        self,
        trigger_reason: str,
        ai_image_b64: str,
        *,
        preempt: bool = False,
        extra_context: str = "",
        current_scene: str | None = None,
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
        origin_area_id = self.odometry.pose.area_id if self.odometry.pose.in_overworld else None

        async def _runner() -> PlannerResult:
            try:
                res = await self._run_planner(
                    trigger_reason,
                    ai_image_b64,
                    plan_epoch=my_epoch,
                    origin_area_id=origin_area_id,
                    extra_context=extra_context,
                    current_scene=current_scene,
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

    def _is_director_running(self) -> bool:
        return self._bg_director_task is not None and not self._bg_director_task.done()

    def _spawn_bg_director(
        self,
        trigger_reason: str,
        ai_image_b64: str,
    ) -> bool:
        """Launch long-horizon Strategic Director asynchronously on macro inflection points."""
        if not hasattr(self.planner_client, "plan_campaign"):
            return False
        if self._is_director_running():
            return False

        world_summary = self._build_navigation_memory_context("")
        self.director_active = True

        async def _director_runner() -> PlannerResult:
            try:
                res = await self.planner_client.plan_campaign(
                    walkthrough=self.walkthrough,
                    campaign_plan=self.campaign_plan,
                    quest_state=self.quest_state,
                    recent_steps=self.recent_steps[-8:],
                    wram=None,
                    enable_wram_probe=False,
                    trigger_reason=trigger_reason,
                    image_b64=ai_image_b64,
                    current_step=self.step_count,
                    world_summary=world_summary,
                    enable_walkthrough=self.enable_walkthrough,
                )
                self.telemetry.record_usage(
                    res.usage,
                    res.latency_ms,
                    is_planner=True,
                    cost_usd=compute_call_cost_usd(
                        res.usage,
                        self.settings,
                        is_planner=True,
                        is_free=self._is_sys2_free(),
                    ),
                )
                if res.updated_campaign is not None:
                    self.campaign_plan = res.updated_campaign
                for note_item in res.memory_notes:
                    note_txt = str(note_item.get("note", "")).strip()
                    if note_txt:
                        self.world_memory.add_note(note_txt, map_key=None)
                if self.verbose_diagnostics:
                    dir_line = (
                        f"  [DIRECTOR] trigger={trigger_reason} | lat={res.latency_ms:.0f}ms | "
                        f"milestone={self.campaign_plan.milestone_goal[:72]}"
                    )
                    self.diag_log.append(dir_line)
                    logger.info("%s", dir_line)
                await self._emit(self.build_studio_payload(planner_streaming=False, include_frames=False))
                return res
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Background Strategic Director failed for trigger=%s", trigger_reason)
                return PlannerResult(trigger_reason=f"director:{trigger_reason}")
            finally:
                self.director_active = False

        self._bg_director_task = asyncio.create_task(_director_runner(), name="sys2-strategic-director")
        return True

    def _apply_planner_side_effects(
        self,
        result: PlannerResult,
        ai_image_b64: str,
        *,
        current_scene: str | None = None,
    ) -> None:
        """Persist Tactical Agent memory notes, arm Mechanical Harness skills, and trigger Director escalations."""
        pose = self.odometry.pose
        for note_item in result.memory_notes:
            note_txt = str(note_item.get("note", "")).strip()
            if not note_txt:
                continue
            scope = str(note_item.get("scope", "map")).lower()
            if scope == "map" and pose.in_overworld and pose.area_id:
                self.world_memory.add_note(note_txt, map_key=pose.area_id, map_name=pose.area_label)
            else:
                self.world_memory.add_note(note_txt, map_key=None)

        if result.skills:
            parsed_specs: list[SkillSpec] = []
            for raw_sk in result.skills:
                try:
                    parsed_specs.append(SkillSpec.model_validate(raw_sk))
                except Exception:
                    continue
            if parsed_specs:
                self.skill_runner.set_skills(
                    parsed_specs,
                    map_key=pose.area_id if pose.in_overworld else "",
                    scene=current_scene or self.last_scene,
                    current_pos=(pose.x, pose.y),
                )

        if result.escalate_reason:
            self._spawn_bg_director(result.escalate_reason, ai_image_b64)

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
        """Persist GBA SaveState + SRAM + companion AI context (`QuestState`, `CampaignPlan`, `WorldMemory`, `VisualOdometry`)."""
        if is_autosave:
            self.telemetry.autosave_count += 1
            self.telemetry.last_autosave_slot = slot
            self.telemetry.last_autosave_step = self.step_count

        ai_context: dict[str, Any] = {
            "step_count": self.step_count,
            "quest_state": self.quest_state.model_dump(),
            "campaign_plan": self.campaign_plan.model_dump(),
            "world_memory": self.world_memory.to_dict(),
            "odometry": self.odometry.to_dict(),
            "telemetry": self.telemetry.model_dump(),
            "last_scene": self.last_scene,
            "last_map_key": self.last_map_key,
        }
        return self.emulator.save_state(
            slot,
            step=self.step_count,
            ai_context=ai_context,
            map_name=self.odometry.pose.area_label,
        )

    def load_checkpoint(self, slot: str) -> SaveSlotInfo:
        """Restore GBA SaveState and companion AI context (if stored in slot metadata)."""
        info = self.emulator.load_state(slot)
        self.last_native_frame = self.emulator.get_frame_image()
        self.stuck_detector.reset()
        self._reset_navigation_memory()
        self.skill_runner.clear("checkpoint_loaded")
        self._deferred_planner_reason = None
        self._awaiting_bg_plan = False
        self._steps_since_last_plan = 999

        ctx = info.ai_context
        if isinstance(ctx, dict):
            self.step_count = int(ctx.get("step_count", info.step or self.step_count))
            if isinstance(ctx.get("quest_state"), dict):
                self.quest_state = QuestState.model_validate(ctx["quest_state"])
            if isinstance(ctx.get("campaign_plan"), dict):
                self.campaign_plan = CampaignPlan.model_validate(ctx["campaign_plan"])
            if isinstance(ctx.get("world_memory"), dict):
                self.world_memory.load_dict(ctx["world_memory"])
            if isinstance(ctx.get("odometry"), dict):
                self.odometry.load_dict(ctx["odometry"])
            else:
                self.odometry.reset()
            if isinstance(ctx.get("telemetry"), dict):
                self.telemetry = TelemetrySummary.model_validate(ctx["telemetry"])
                self.telemetry.total_steps = self.step_count
            if ctx.get("last_scene"):
                self.last_scene = ctx["last_scene"]
            self.last_map_key = ctx.get("last_map_key") or (
                self.odometry.pose.area_id if self.odometry.pose.in_overworld else None
            )
            self.has_planned_once = True
        else:
            self.odometry.reset()
            self.last_map_key = None

        self.last_ai_frame = prepare_ai_frame(
            self.last_native_frame,
            scale=self.settings.vision_scale,
            enable_grid_overlay=self.enable_grid_overlay,
            scene_hint=self.last_scene,
            affordances=self._current_affordances(),
        )
        return info

    def _maybe_autosave(self, prev_map_key: str | None) -> str | None:
        if not self.settings.autosave_enabled:
            return None

        # 1. Optional host-only Gym Badge disk checkpoint (strictly isolated from AI & Harness)
        if self.settings.autosave_on_badge and self.adapter.supports_wram:
            try:
                host_snap = self.emulator.read_wram_snapshot()
                if host_snap.in_game and (host_snap.badge_mask & ~self._known_badge_mask) != 0:
                    self._known_badge_mask = host_snap.badge_mask
                    newest = host_snap.badges[-1].lower() if host_snap.badges else "new"
                    badge_slot = f"badge_{len(host_snap.badges)}_{newest}"
                    self.save_checkpoint(badge_slot, is_autosave=True)
                    self.save_checkpoint("autosave_latest", is_autosave=True)
                    logger.info("Milestone auto-save written: %s (step %d)", badge_slot, self.step_count)
                    return badge_slot
            except Exception:
                pass

        # 2. Periodic rolling checkpoint (`autosave_latest` -> rotates `autosave_prev`)
        if self.step_count > 0 and self.step_count % self.settings.autosave_interval_steps == 0:
            self.save_checkpoint("autosave_latest", is_autosave=True)
            logger.info("Periodic auto-save written: autosave_latest (step %d)", self.step_count)
            return "autosave_latest"

        # 3. Throttled visual area transition checkpoint
        pose = self.odometry.pose
        if (
            self.settings.autosave_on_map_change
            and pose.in_overworld
            and prev_map_key is not None
            and pose.area_id != prev_map_key
            and (self.step_count - self._last_map_autosave_step) >= 15
        ):
            self._last_map_autosave_step = self.step_count
            self.save_checkpoint("autosave_map", is_autosave=True)
            logger.info("Map transition auto-save written: autosave_map -> %s", pose.area_label)
            return "autosave_map"

        return None

    def request_force_planner(self, reason: str = "manual_studio_trigger") -> None:
        self._pending_forced_plan_reason = reason

    def set_paused(self, paused: bool) -> None:
        """Pause or resume AI execution immediately, cancelling any in-flight async System 2 tasks on pause."""
        self.paused = bool(paused)
        if self.paused:
            self._awaiting_bg_plan = False
            if self._bg_planner_task is not None and not self._bg_planner_task.done():
                self._bg_plan_epoch += 1
                self._bg_planner_task.cancel()
                self.planner_active = False
                self.live_reasoning = "[Paused by user]"
            if self._bg_director_task is not None and not self._bg_director_task.done():
                self._bg_director_task.cancel()
                self.director_active = False

    def update_runtime_options(
        self,
        *,
        speed_multiplier: float | None = None,
        enable_grid_overlay: bool | None = None,
        enable_wram_probe: bool | None = None,
        spectator_wram_hud: bool | None = None,
        enable_walkthrough: bool | None = None,
        harness_nav_mode: str | None = None,
        planner_reasoning_effort: str | None = None,
    ) -> None:
        if speed_multiplier is not None:
            self.speed_multiplier = max(0.25, min(8.0, float(speed_multiplier)))
        if enable_grid_overlay is not None:
            self.enable_grid_overlay = bool(enable_grid_overlay)
        # Iron Law: AI & Harness NEVER enable WRAM; `spectator_wram_hud` only toggles passive OBS viewer HUD.
        if spectator_wram_hud is not None:
            self.spectator_wram_hud = bool(spectator_wram_hud) and self.adapter.supports_wram
        elif enable_wram_probe is not None:
            self.spectator_wram_hud = bool(enable_wram_probe) and self.adapter.supports_wram
        self.enable_wram_probe = False
        if enable_walkthrough is not None:
            self.enable_walkthrough = bool(enable_walkthrough)
        if harness_nav_mode is not None:
            cleaned_mode = harness_nav_mode.strip().lower()
            if cleaned_mode in {"mechanical", "supervised"}:
                self.harness_nav_mode = cleaned_mode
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
        self.skill_runner.clear("manual_operator_override")
        async with self._step_lock:
            act_u = action.upper()
            self._active_dialog_origin = None
            if act_u in {"UP", "DOWN", "LEFT", "RIGHT"}:
                self._current_tile_facing = act_u
            pre_native = self.emulator.get_frame_image()
            pre_scene = self._detect_live_scene(pre_native)
            self.odometry.ensure_initialized(pre_scene, self.world_memory)
            pre_pos_str = self.odometry.pose.pos_str

            await self._execute_action(action, scene_hint=pre_scene)
            post_native = self.emulator.get_frame_image()
            post_scene = self._detect_live_scene(post_native)
            outcome, post_pose = self.odometry.observe_step(
                pre_rgb=np.asarray(pre_native),
                post_rgb=np.asarray(post_native),
                pre_scene=pre_scene,
                post_scene=post_scene,
                action=act_u,
                world=self.world_memory,
                step=self.step_count + 1,
                saw_fade=self.emulator.last_action_saw_fade,
            )
            self.last_scene = post_scene
            self.last_native_frame = post_native
            self.last_ai_frame = prepare_ai_frame(
                self.last_native_frame,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=self.last_scene,
                affordances=self._current_affordances(),
            )
            self.step_count += 1
            rec = StepRecord(
                step=self.step_count,
                scene=pre_scene,
                action=act_u,
                confidence=1.0,
                needs_planner_prob=0.0,
                action_probabilities={act_u: 1.0},
                wram=None,
                pre_pos=pre_pos_str,
                post_pos=post_pose.pos_str,
                outcome=outcome,
                frame_dhash=compute_dhash(self.last_native_frame),
            )
            self.recent_steps.append(rec)
            self.recent_steps = self.recent_steps[-20:]
            self.telemetry.total_steps = self.step_count
            snap = self.build_studio_payload(latest_record=rec)
            await self._emit(snap)
            return snap

    def _evaluate_pre_triggers(self, *, on_text_entry: bool = False) -> str | None:
        if self._pending_forced_plan_reason:
            reason = self._pending_forced_plan_reason
            self._pending_forced_plan_reason = None
            self._steps_since_last_plan = 999
            return reason
        if not self.has_planned_once:
            return "cold_start"
        if on_text_entry and not self._was_on_text_entry and not self.skill_runner.is_active:
            self._steps_since_last_plan = 999
            return "text_entry_screen_opened"
        pose = self.odometry.pose
        if pose.in_overworld and pose.area_id:
            if self.last_map_key is not None and pose.area_id != self.last_map_key:
                self._steps_since_last_plan = 999
                return f"map_transition({self.last_map_key}->{pose.area_id}:{pose.area_label})"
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

        is_plain_narration = (
            decision.scene == "dialog"
            and decision.action == "A"
            and decision.action_confidence >= 0.70
            and not stuck
            and not decision.refused_questions
        )
        if self._deferred_planner_reason is not None and not is_plain_narration:
            reason = self._deferred_planner_reason
            self._deferred_planner_reason = None
            return reason

        # Immediate wakeup when System 1 explicitly holds (`WAIT`) and requests System 2 (e.g. naming keyboard)
        if decision.action == "WAIT" and decision.needs_planner_prob > self.settings.needs_planner_threshold:
            return f"explicit_wait_needs_planner({decision.needs_planner_prob:.2f}>{self.settings.needs_planner_threshold:.2f})"

        if self._steps_since_last_plan >= self.settings.planner_cooldown_steps:
            if (
                decision.action_confidence < self.settings.confidence_threshold
                and not self._is_confident_grid_move(decision)
            ):
                return f"low_confidence({decision.action_confidence:.2f}<{self.settings.confidence_threshold:.2f})"
            if decision.needs_planner_prob > self.settings.needs_planner_threshold:
                if is_plain_narration:
                    self._deferred_planner_reason = (
                        f"deferred_after_dialog_needs_planner({decision.needs_planner_prob:.2f})"
                    )
                    return None
                return f"needs_planner({decision.needs_planner_prob:.2f}>{self.settings.needs_planner_threshold:.2f})"
        return None

    async def _run_planner(
        self,
        trigger_reason: str,
        ai_image_b64: str,
        *,
        plan_epoch: int | None = None,
        origin_area_id: str | None = None,
        extra_context: str = "",
        current_scene: str | None = None,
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
                wram=None,
                enable_wram_probe=False,
                trigger_reason=trigger_reason,
                image_b64=ai_image_b64,
                current_step=self.step_count,
                on_update=_on_update,
                extra_context=extra_context,
                enable_walkthrough=self.enable_walkthrough,
                campaign_plan=self.campaign_plan,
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
            cur_pose = self.odometry.pose
            is_stale_epoch = plan_epoch is not None and plan_epoch != self._bg_plan_epoch
            is_stale_map = (
                self.async_planner
                and origin_area_id is not None
                and cur_pose.in_overworld
                and cur_pose.area_id != origin_area_id
            )
            if is_stale_epoch or is_stale_map:
                logger.info(
                    "Discarded stale async System 2 plan (trigger=%s, origin_area=%s, current_area=%s)",
                    trigger_reason,
                    origin_area_id,
                    cur_pose.area_id if cur_pose.in_overworld else "none",
                )
                if is_stale_map and not is_stale_epoch:
                    self._pending_forced_plan_reason = (
                        f"map_changed_during_plan({origin_area_id}->{cur_pose.area_id}:{cur_pose.area_label})"
                    )
            else:
                self.has_planned_once = True
                self.last_planner = result
                self.live_reasoning = result.reasoning_content or result.final_summary
                self.live_tool_calls = result.tool_calls
                self.live_snippets = result.retrieved_snippets
                if result.updated_quest is not None:
                    self.quest_state = result.updated_quest
                self._apply_planner_side_effects(
                    result,
                    ai_image_b64,
                    current_scene=current_scene,
                )
                self.stuck_detector.reset()
                self._steps_since_last_plan = 0
                self._deferred_planner_reason = None
            return result
        finally:
            if plan_epoch is None or plan_epoch == self._bg_plan_epoch:
                self.planner_active = False
                self._awaiting_bg_plan = False

    def _check_periodic_director_trigger(self, post_ai_img: Image.Image) -> None:
        """Periodically refresh long-horizon Strategic Campaign Plan in overworld (pure screen, zero WRAM)."""
        if (
            self.odometry.pose.in_overworld
            and self.last_scene == "overworld"
            and self.step_count > 0
            and (self.step_count - self.campaign_plan.updated_at_step) >= 120
        ):
            _, b64 = encode_png_base64(post_ai_img)
            self._spawn_bg_director("periodic_campaign_review", b64)

    async def _execute_mechanical_skill_step(
        self,
        *,
        action: str,
        skill_label: str,
        skill_reason: str,
        live_scene: SceneType,
        native_img: Image.Image,
        frame_dhash: str,
        ui_sig: str,
        pre_pos_str: str,
        prev_area_id: str,
        prev_map_key: str | None,
        planner_triggered: bool,
        planner_reason: str,
    ) -> StepRecord:
        """Option A mechanical fast-path: executes deterministic A* / macro button press with 0 Decisions calls."""
        await self._execute_action(action, live_scene)
        if action != "WAIT":
            self._steps_since_last_plan += 1

        post_native = self.emulator.get_frame_image()
        post_scene = self._detect_live_scene(post_native)
        self.last_scene = post_scene

        post_dhash = compute_dhash(post_native)
        post_ui_sig = compute_ui_signature(post_native)

        self.step_count += 1
        self.telemetry.total_steps = self.step_count

        outcome, post_pose = self.odometry.observe_step(
            pre_rgb=np.asarray(native_img),
            post_rgb=np.asarray(post_native),
            pre_scene=live_scene,
            post_scene=post_scene,
            action=action,
            world=self.world_memory,
            step=self.step_count,
            saw_fade=self.emulator.last_action_saw_fade,
        )
        if outcome in {"VISUAL_ADVANCE", "VISUAL_STATIC"}:
            outcome = "VISUAL_ADVANCE" if (frame_dhash != post_dhash or ui_sig != post_ui_sig) else "VISUAL_STATIC"

        diag_warnings: list[str] = [f"skill:{skill_label}"]
        if outcome == "BLOCKED":
            diag_warnings.append("skill_reroute_on_obstacle")

        self.skill_runner.notify_step_feedback(
            outcome_tag=outcome,
            scene_after=post_scene,
            map_key_after=post_pose.area_id if post_pose.in_overworld else "",
        )
        if post_pose.in_overworld and post_pose.area_id:
            if prev_area_id and post_pose.area_id != prev_area_id:
                self._reset_navigation_memory()
            self._visited_tiles.add((post_pose.x, post_pose.y))
            self._blocked_tiles.discard((post_pose.x, post_pose.y))

        post_ai = prepare_ai_frame(
            post_native,
            scale=self.settings.vision_scale,
            enable_grid_overlay=self.enable_grid_overlay,
            scene_hint=self.last_scene,
            affordances=self._current_affordances(),
        )
        self.last_native_frame = post_native
        self.last_ai_frame = post_ai

        saved_slot = self._maybe_autosave(prev_map_key=prev_map_key)
        self._check_periodic_director_trigger(post_ai)

        # Keep Studio decision radar cleanly synchronized with the active mechanical skill action
        synthetic_decision = DecisionResult(
            scene=live_scene,
            scene_confidence=1.0,
            action=action,
            action_confidence=1.0,
            needs_planner_prob=0.0,
            action_probabilities={action: 1.0},
            latency_ms=0.0,
            model=f"harness:{skill_label}",
        )
        self.last_decision = synthetic_decision

        record = StepRecord(
            step=self.step_count,
            scene=live_scene,
            action=action,
            confidence=1.0,
            needs_planner_prob=0.0,
            action_probabilities={action: 1.0},
            top_actions=[f"{action}:100%({skill_reason})"],
            latency_ms=0.0,
            wram=None,
            pre_pos=pre_pos_str,
            post_pos=post_pose.pos_str,
            outcome=outcome,
            diag_warnings=diag_warnings,
            frame_dhash=post_dhash,
            stuck_score=0,
            planner_triggered=planner_triggered,
            planner_reason=planner_reason,
            sys1_usage=TokenUsageMetrics(),
        )
        self.recent_steps.append(record)
        self.recent_steps = self.recent_steps[-20:]

        diag_line = self._format_step_diagnostic(record, saved_slot=saved_slot)
        self.diag_log.append(diag_line)
        if self.verbose_diagnostics:
            logger.info("%s", diag_line)

        await self._emit(self.build_studio_payload(latest_record=record))
        return record

    async def step_once(self) -> StepRecord:
        """Execute one complete pure-screen perception-decision-action cycle (ZERO WRAM in AI/Harness)."""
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
            raw_rgb = np.asarray(native_img)
            live_scene = self._detect_live_scene(native_img)
            self.odometry.ensure_initialized(live_scene, self.world_memory)
            pose = self.odometry.pose
            frame_dhash = compute_dhash(native_img)
            ui_sig = compute_ui_signature(native_img)
            on_text_entry = detect_text_entry_screen(raw_rgb)
            choice_box_open = (
                detect_choice_box_with_dialog(raw_rgb)
                if live_scene == "dialog"
                else False
            )

            # Update WorldMemory visit before rendering visual affordances & ASCII map
            prev_map_key = self.last_map_key
            pre_trigger = self._evaluate_pre_triggers(on_text_entry=on_text_entry)
            self._was_on_text_entry = on_text_entry
            if pose.in_overworld and pose.area_id:
                if prev_map_key is not None and pose.area_id != prev_map_key:
                    self._reset_navigation_memory()
                    self.skill_runner.clear(f"map_changed:{pose.area_id}")
                self.world_memory.record_visit(pose.area_id, pose.area_label, pose.x, pose.y)
                self._visited_tiles.add((pose.x, pose.y))
                self._blocked_tiles.discard((pose.x, pose.y))
                self.last_map_key = pose.area_id

            ai_img = prepare_ai_frame(
                native_img,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=live_scene,
                affordances=self._current_affordances(),
            )
            _, ai_b64 = encode_png_base64(ai_img)

            self.last_native_frame = native_img
            self.last_ai_frame = ai_img

            planner_triggered = False
            planner_reason = ""

            # 0. Option A Mechanical Harness fast-path (smooth A* / enter_text / atomic macros, 0 Decisions API calls)
            if (
                self.harness_nav_mode == "mechanical"
                and self.skill_runner.is_active
                and pre_trigger is None
                and not (self.async_planner and self._awaiting_bg_plan and self._is_planner_running())
            ):
                skill_out = self.skill_runner.next_action(
                    scene=live_scene,
                    pose=pose,
                    world=self.world_memory,
                    pathfinder=self.pathfinder,
                    current_step=self.step_count,
                    choice_box_open=choice_box_open,
                    frame_rgb=raw_rgb,
                )
                if skill_out.status == "running" and skill_out.action is not None:
                    return await self._execute_mechanical_skill_step(
                        action=skill_out.action,
                        skill_label=skill_out.skill_label,
                        skill_reason=skill_out.reason,
                        live_scene=live_scene,
                        native_img=native_img,
                        frame_dhash=frame_dhash,
                        ui_sig=ui_sig,
                        pre_pos_str=pose.pos_str,
                        prev_area_id=pose.area_id,
                        prev_map_key=prev_map_key,
                        planner_triggered=False,
                        planner_reason="",
                    )
                if skill_out.status in {"interrupted", "failed"}:
                    pre_trigger = f"skill_{skill_out.status}({skill_out.reason})"
                elif skill_out.status == "completed" and on_text_entry:
                    pre_trigger = "text_entry_screen_opened"
                elif skill_out.status == "completed" and skill_out.reason.startswith("frontier_reached:"):
                    pre_trigger = f"skill_completed({skill_out.reason})"

            # 1. Pre-decision System 2 triggers (cold start, text-entry screen, area warp, skill abort, manual replan)
            nav_extra_context = self._build_navigation_memory_context(ui_sig, raw_rgb=raw_rgb)
            if pre_trigger is not None:
                planner_triggered = True
                planner_reason = pre_trigger
                if self.async_planner:
                    # Mark as scheduled so cold_start does not fire every frame while task runs;
                    # preempt any stale older area/state background planner immediately!
                    self.has_planned_once = True
                    self._spawn_bg_planner(
                        pre_trigger,
                        ai_b64,
                        preempt=True,
                        extra_context=nav_extra_context,
                        current_scene=live_scene,
                    )
                else:
                    await self._run_planner(
                        pre_trigger,
                        ai_b64,
                        extra_context=nav_extra_context,
                        current_scene=live_scene,
                    )
                    # If sync Tactical Agent immediately queued a mechanical skill, execute its first step now!
                    if self.harness_nav_mode == "mechanical" and self.skill_runner.is_active:
                        skill_out = self.skill_runner.next_action(
                            scene=live_scene,
                            pose=self.odometry.pose,
                            world=self.world_memory,
                            pathfinder=self.pathfinder,
                            current_step=self.step_count,
                            choice_box_open=choice_box_open,
                            frame_rgb=raw_rgb,
                        )
                        if skill_out.status == "running" and skill_out.action is not None:
                            return await self._execute_mechanical_skill_step(
                                action=skill_out.action,
                                skill_label=skill_out.skill_label,
                                skill_reason=skill_out.reason,
                                live_scene=live_scene,
                                native_img=native_img,
                                frame_dhash=frame_dhash,
                                ui_sig=ui_sig,
                                pre_pos_str=self.odometry.pose.pos_str,
                                prev_area_id=self.odometry.pose.area_id,
                                prev_map_key=prev_map_key,
                                planner_triggered=planner_triggered,
                                planner_reason=planner_reason,
                            )

            # Supervised navigation mode hint: feed active skill recommendation into System 1 context
            if self.harness_nav_mode == "supervised" and self.skill_runner.is_active:
                sup_out = self.skill_runner.next_action(
                    scene=live_scene,
                    pose=pose,
                    world=self.world_memory,
                    pathfinder=self.pathfinder,
                    current_step=self.step_count,
                    choice_box_open=choice_box_open,
                    frame_rgb=raw_rgb,
                )
                if sup_out.status == "running" and sup_out.action:
                    nav_extra_context = (
                        f"{nav_extra_context}\nHarness A*/Skill Recommended Action: "
                        f"{sup_out.action} ({sup_out.skill_label}: {sup_out.reason})"
                    ).strip()

            # 2. System 1 Fast Intuition Decision (single `/v1/decisions` forward pass, ZERO WRAM)
            chapter_md = (
                self.walkthrough.get_document_markdown(self.quest_state.chapter_id)
                if self.enable_walkthrough
                else ""
            )
            decision = await self.decisions_client.decide(
                walkthrough_chapter_md=chapter_md,
                quest_state=self.quest_state,
                recent_steps=self.recent_steps[-8:],
                wram=None,
                enable_wram_probe=False,
                image_b64=ai_b64,
                extra_context=nav_extra_context,
                enable_walkthrough=self.enable_walkthrough,
            )

            # Complete pending overworld dialog tracking once we return to overworld
            if decision.scene == "overworld" and self._active_dialog_origin is not None:
                origin_key = self._active_dialog_origin
                self._active_dialog_origin = None
                if pose.in_overworld and (pose.area_id, pose.x, pose.y) == origin_key[:3]:
                    self._exhausted_dialog_keys.add(origin_key)

            mask_warning = self._apply_reflex_action_mask(decision, ui_sig)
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

            # 3. Stuck detection + post-decision System 2 triggers (pure visual pose + dHash)
            is_stuck, stuck_reason = self.stuck_detector.record(
                action=decision.action,
                scene=decision.scene,
                frame_dhash=ui_sig if decision.scene != "overworld" else frame_dhash,
                wram=None,
                enable_wram_probe=False,
                pose=pose,
            )

            if not planner_triggered:
                post_trigger = self._evaluate_post_triggers(decision, is_stuck, stuck_reason, prev_scene)
                if post_trigger is not None:
                    if self.async_planner:
                        if self._spawn_bg_planner(
                            post_trigger,
                            ai_b64,
                            extra_context=nav_extra_context,
                            current_scene=decision.scene,
                        ):
                            planner_triggered = True
                            planner_reason = post_trigger
                    else:
                        planner_triggered = True
                        planner_reason = post_trigger
                        await self._run_planner(
                            post_trigger,
                            ai_b64,
                            extra_context=nav_extra_context,
                            current_scene=decision.scene,
                        )
                        # Re-evaluate System 1 once with freshly updated QuestState for an informed action
                        chapter_md = (
                            self.walkthrough.get_document_markdown(self.quest_state.chapter_id)
                            if self.enable_walkthrough
                            else ""
                        )
                        nav_extra_context = self._build_navigation_memory_context(ui_sig, raw_rgb=raw_rgb)
                        decision = await self.decisions_client.decide(
                            walkthrough_chapter_md=chapter_md,
                            quest_state=self.quest_state,
                            recent_steps=self.recent_steps[-8:],
                            wram=None,
                            enable_wram_probe=False,
                            image_b64=ai_b64,
                            extra_context=nav_extra_context,
                            enable_walkthrough=self.enable_walkthrough,
                        )
                        re_mask_warning = self._apply_reflex_action_mask(decision, ui_sig)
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
            pre_in_overworld = pose.in_overworld
            pre_area = pose.area_id
            pre_x, pre_y = pose.x, pose.y
            pre_pos_str = pose.pos_str

            executed_action = decision.action
            held_for_plan = False
            if self.async_planner and self._is_planner_running():
                in_grace = self._steps_since_last_plan < self.settings.planner_cooldown_steps
                is_new_map_plan = planner_triggered and planner_reason.startswith("map_transition(")
                hold_for_text_entry = on_text_entry
                non_overworld_plan_hold = (
                    decision.scene != "overworld"
                    and decision.needs_planner_prob > self.settings.needs_planner_threshold
                )
                wait_for_plan = (
                    decision.action == "WAIT"
                    and decision.needs_planner_prob > self.settings.needs_planner_threshold
                )
                safe_to_continue = (
                    not is_new_map_plan
                    and not hold_for_text_entry
                    and not is_stuck
                    and not decision.refused_questions
                    and not non_overworld_plan_hold
                    and not wait_for_plan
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

            # Capture settled post-action frame & update pure-screen visual odometry
            post_native = self.emulator.get_frame_image()
            post_scene = self._detect_live_scene(post_native)
            self.last_native_frame = post_native

            self.step_count += 1
            self.telemetry.total_steps = self.step_count

            post_dhash = compute_dhash(post_native)
            post_ui_sig = compute_ui_signature(post_native)

            diag_warnings: list[str] = []
            if mask_warning:
                diag_warnings.append(mask_warning)

            if held_for_plan or (executed_action == "WAIT" and self._is_planner_running()):
                outcome = "HOLD_FOR_PLAN"
                post_pose = self.odometry.pose
            else:
                outcome, post_pose = self.odometry.observe_step(
                    pre_rgb=np.asarray(native_img),
                    post_rgb=np.asarray(post_native),
                    pre_scene=decision.scene,
                    post_scene=post_scene,
                    action=executed_action,
                    world=self.world_memory,
                    step=self.step_count,
                    saw_fade=self.emulator.last_action_saw_fade,
                )
                if outcome in {"VISUAL_ADVANCE", "VISUAL_STATIC"}:
                    outcome = (
                        "VISUAL_ADVANCE"
                        if (frame_dhash != post_dhash or ui_sig != post_ui_sig)
                        else "VISUAL_STATIC"
                    )
                if outcome == "ANIMATING":
                    self.stuck_detector.no_progress_streak = 0
                elif outcome == "BLOCKED":
                    diag_warnings.append("move_blocked_by_obstacle_or_npc")
                elif outcome == "VISUAL_STATIC" and executed_action in {"A", "B"}:
                    diag_warnings.append("screen_unchanged_after_confirm")

            post_pos_str = post_pose.pos_str

            post_ai = prepare_ai_frame(
                post_native,
                scale=self.settings.vision_scale,
                enable_grid_overlay=self.enable_grid_overlay,
                scene_hint=post_scene,
                affordances=self._current_affordances(),
            )
            self.last_ai_frame = post_ai
            saved_slot = self._maybe_autosave(prev_map_key=prev_map_key)
            self._check_periodic_director_trigger(post_ai)

            # Update short-term spatial/NPC/UI navigation memory from pure-screen action outcome
            if outcome == "WARPED" or (
                pre_in_overworld and post_pose.in_overworld and pre_area != post_pose.area_id
            ):
                self._reset_navigation_memory()
                self._visited_tiles.add((post_pose.x, post_pose.y))
            elif outcome in {"MOVED", "JUMPED"} or (
                pre_in_overworld and post_pose.in_overworld and (pre_x, pre_y) != (post_pose.x, post_pose.y)
            ):
                self._visited_tiles.add((post_pose.x, post_pose.y))
                self._blocked_tiles.discard((post_pose.x, post_pose.y))
                if len(self._visited_tiles) > 64:
                    px, py = post_pose.x, post_pose.y
                    self._visited_tiles = {
                        (x, y) for (x, y) in self._visited_tiles if abs(x - px) + abs(y - py) <= 10
                    }
                self._current_tile_facing = (
                    executed_action if executed_action in {"UP", "DOWN", "LEFT", "RIGHT"} else "INITIAL"
                )
                px, py = post_pose.x, post_pose.y
                self._blocked_dir_counts = {
                    k: v
                    for k, v in self._blocked_dir_counts.items()
                    if k[0] == post_pose.area_id and abs(k[1] - px) + abs(k[2] - py) <= 4
                }
                self._exhausted_dialog_keys = {
                    k
                    for k in self._exhausted_dialog_keys
                    if k[0] == post_pose.area_id and abs(k[1] - px) + abs(k[2] - py) <= 4
                }
            elif decision.scene == "overworld" and pre_in_overworld:
                if executed_action in {"UP", "DOWN", "LEFT", "RIGHT"}:
                    if outcome == "BLOCKED":
                        delta = 2 if _player_sprite_unchanged(native_img, post_native) else 1
                        bkey = (pre_area, pre_x, pre_y, executed_action)
                        self._blocked_dir_counts[bkey] = self._blocked_dir_counts.get(bkey, 0) + delta
                        dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[executed_action]
                        target_tile = (pre_x + dx, pre_y + dy)
                        if target_tile not in self._visited_tiles:
                            self._blocked_tiles.add(target_tile)
                    self._current_tile_facing = executed_action
                elif executed_action == "A":
                    origin_key = (pre_area, pre_x, pre_y, self._current_tile_facing)
                    if outcome == "VISUAL_STATIC":
                        self._exhausted_dialog_keys.add(origin_key)
                    else:
                        self._active_dialog_origin = origin_key

            if decision.scene == "overworld":
                self._ui_transitions.clear()
                self._last_ui_transition = None
            elif executed_action != "WAIT":
                if outcome == "VISUAL_STATIC":
                    bucket = self._ui_noop_counts.setdefault(ui_sig, {})
                    exact_static_dir = executed_action in _OPPOSITE_DIR and np.array_equal(
                        np.asarray(native_img),
                        np.asarray(post_native),
                    )
                    bucket[executed_action] = bucket.get(executed_action, 0) + (2 if exact_static_dir else 1)
                    if len(self._ui_noop_counts) > 16:
                        oldest_key = next(iter(self._ui_noop_counts))
                        self._ui_noop_counts.pop(oldest_key, None)
                elif outcome == "VISUAL_ADVANCE" and ui_sig != post_ui_sig:
                    self._ui_transitions[(ui_sig, executed_action)] = post_ui_sig
                    if len(self._ui_transitions) > 24:
                        oldest_tr = next(iter(self._ui_transitions))
                        self._ui_transitions.pop(oldest_tr, None)
                    self._last_ui_transition = (ui_sig, executed_action, post_ui_sig)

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
                wram=None,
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
        pose = self.odometry.pose
        ascii_map = (
            self.world_memory.render_ascii_map(
                pose.area_id,
                pose.x,
                pose.y,
                current_step=self.step_count,
                radius=5,
            )
            if (pose.in_overworld and pose.area_id)
            else ""
        )
        memory_notes = self.world_memory.get_notes_for_prompt(
            pose.area_id if pose.in_overworld else ""
        )

        # Spectator-only broadcast scoreboard (NEVER passed into AI prompts, odometry, memory, or skills)
        spectator_wram = WramSnapshot(in_game=False, map_name="Screen-Only Mode", source="vision_only")
        if self.spectator_wram_hud and self.adapter.supports_wram:
            try:
                spectator_wram = self.adapter.read_state(self.emulator, enable_wram=True)
            except Exception:
                spectator_wram = WramSnapshot(in_game=False, map_name="Screen-Only Mode", source="vision_only")

        return {
            "type": "studio_state",
            "step": self.step_count,
            "paused": self.paused,
            "planner_active": self.planner_active,
            "director_active": self.director_active,
            "planner_streaming": planner_streaming,
            "async_dual_brain": self.async_planner,
            "iron_law_screen_only": True,
            "backend": self.emulator.backend_name,
            "adapter_name": self.adapter.adapter_name,
            "game_title": self.adapter.game_title,
            "harness_nav_mode": self.harness_nav_mode,
            "enable_walkthrough": self.enable_walkthrough,
            "player_name": self.settings.player_name,
            "ai_mode": self.effective_ai_mode,
            "options": {
                "speed_multiplier": self.speed_multiplier,
                "enable_grid_overlay": self.enable_grid_overlay,
                "enable_wram_probe": False,
                "spectator_wram_hud": self.spectator_wram_hud,
                "enable_walkthrough": self.enable_walkthrough,
                "harness_nav_mode": self.harness_nav_mode,
                "player_name": self.settings.player_name,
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
            "visual_pose": pose.to_dict(),
            "wram": spectator_wram.model_dump(),
            "quest_state": self.quest_state.model_dump(),
            "campaign_plan": self.campaign_plan.model_dump(),
            "active_skill": self.skill_runner.to_status_dict(),
            "ascii_map": ascii_map,
            "memory_notes": memory_notes,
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
        """Continuous autopilot loop respecting pause state, speed multiplier, and fluid mechanical cadence."""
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
            if self.harness_nav_mode == "mechanical" and self.skill_runner.is_active:
                delay = 0.015 / max(0.25, self.speed_multiplier)
            else:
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
        if self._bg_director_task is not None and not self._bg_director_task.done():
            self._bg_director_task.cancel()
            try:
                await self._bg_director_task
            except asyncio.CancelledError:
                pass
            self._bg_director_task = None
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
