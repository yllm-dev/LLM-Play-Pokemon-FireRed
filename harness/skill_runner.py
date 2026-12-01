from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from emulator.base import ALL_ACTIONS
from harness.pathfinder import DirectedGridPathfinder
from harness.visual_odometry import (
    VisualPose,
    inspect_text_entry_keyboard,
    lookup_gba_keyboard_char,
)
from harness.world_memory import WorldMemory

SkillKind = Literal["navigate_to", "explore_frontier", "press_buttons", "advance_dialog", "enter_text"]


class SkillSpec(BaseModel):
    """High-level mechanical Harness skill dispatched by the Tactical Agent."""

    kind: SkillKind
    dx: int | None = None
    dy: int | None = None
    target_x: int | None = None
    target_y: int | None = None
    allow_warp_at_goal: bool = False
    interact_on_arrival: bool = False
    preferred_direction: str | None = None
    buttons: list[str] = Field(default_factory=list)
    text: str = ""
    clear_existing: bool = True
    submit: bool = True
    max_steps: int = Field(default=24, ge=1, le=120)
    reason: str = ""

    def label(self) -> str:
        if self.kind == "navigate_to":
            warp_tag = " [WARP]" if self.allow_warp_at_goal else ""
            act_tag = "+A" if self.interact_on_arrival else ""
            if self.target_x is not None and self.target_y is not None:
                return f"navigate_to({self.target_x},{self.target_y}){warp_tag}{act_tag}"
            return f"navigate_to(dx={self.dx},dy={self.dy}){warp_tag}{act_tag}"
        if self.kind == "explore_frontier":
            pref = f" {self.preferred_direction}" if self.preferred_direction else ""
            return f"explore_frontier({pref.strip() or 'any'})"
        if self.kind == "press_buttons":
            seq = ",".join(self.buttons[:6])
            return f"press_buttons([{seq}])"
        if self.kind == "enter_text":
            return f'enter_text("{self.text}")'
        return f"advance_dialog(max={self.max_steps})"


@dataclass(slots=True)
class SkillStepOutcome:
    action: str | None
    status: Literal["idle", "running", "completed", "interrupted", "failed"]
    reason: str = ""
    skill_label: str = ""
    planned_tiles: list[tuple[int, int]] = field(default_factory=list)


class MechanicalSkillRunner:
    """Deterministic mechanical skill executor running on the GBA clock with live A* rerouting.

    Executes multi-step overworld paths and atomic button macros cleanly without per-tile LLM/API
    wait, and interrupts immediately on warps, surprise battles/dialogs, or blocked unroutable paths.
    """

    def __init__(self) -> None:
        self._queue: list[SkillSpec] = []
        self._active: SkillSpec | None = None
        self._origin_map_key: str = ""
        self._origin_scene: str = ""
        self._steps_taken: int = 0
        self._button_idx: int = 0
        self._blocked_streak: int = 0
        self._ui_static_streak: int = 0
        self._frontier_target: tuple[int, int] | None = None
        self._pending_interact_after_arrival: bool = False
        self._text_idx: int = 0
        self._clearing_done: bool = False
        self._submit_stage: int = 0
        self._last_planned_tiles: list[tuple[int, int]] = []
        self._last_event: str = ""

    @property
    def is_active(self) -> bool:
        return self._active is not None or bool(self._queue)

    @property
    def active_skill(self) -> SkillSpec | None:
        return self._active

    @property
    def planned_tiles(self) -> list[tuple[int, int]]:
        return list(self._last_planned_tiles)

    def clear(self, reason: str = "") -> None:
        self._queue.clear()
        self._active = None
        self._steps_taken = 0
        self._button_idx = 0
        self._blocked_streak = 0
        self._ui_static_streak = 0
        self._frontier_target = None
        self._pending_interact_after_arrival = False
        self._text_idx = 0
        self._clearing_done = False
        self._submit_stage = 0
        self._last_planned_tiles = []
        if reason:
            self._last_event = reason

    def set_skills(
        self,
        skills: list[SkillSpec],
        map_key: str,
        scene: str,
        current_pos: tuple[int, int] = (0, 0),
    ) -> None:
        self.clear()
        valid: list[SkillSpec] = []
        cx, cy = current_pos
        for sk in skills:
            if sk.kind == "press_buttons":
                cleaned = [b.upper().strip() for b in sk.buttons if b.upper().strip() in ALL_ACTIONS]
                if not cleaned:
                    continue
                valid.append(sk.model_copy(update={"buttons": cleaned}))
            elif sk.kind == "enter_text":
                cleaned_text = "".join(c for c in sk.text[:7] if lookup_gba_keyboard_char(c) is not None)
                if not cleaned_text:
                    continue
                valid.append(
                    sk.model_copy(
                        update={
                            "text": cleaned_text,
                            "max_steps": max(sk.max_steps, 64),
                        }
                    )
                )
            elif sk.kind == "navigate_to":
                tx, ty = sk.target_x, sk.target_y
                if (tx is None or ty is None) and sk.dx is not None and sk.dy is not None:
                    tx = cx + int(sk.dx)
                    ty = cy + int(sk.dy)
                if tx is None or ty is None:
                    continue
                valid.append(sk.model_copy(update={"target_x": int(tx), "target_y": int(ty)}))
            else:
                valid.append(sk)
        if not valid:
            return
        self._queue = valid
        self._origin_map_key = map_key
        self._origin_scene = scene
        self._advance_queue(map_key, scene)

    def _advance_queue(self, map_key: str, scene: str) -> bool:
        if not self._queue:
            self._active = None
            self._last_planned_tiles = []
            return False
        self._active = self._queue.pop(0)
        self._origin_map_key = map_key
        self._origin_scene = scene
        self._steps_taken = 0
        self._button_idx = 0
        self._blocked_streak = 0
        self._ui_static_streak = 0
        self._frontier_target = None
        self._pending_interact_after_arrival = False
        self._text_idx = 0
        self._clearing_done = False
        self._submit_stage = 0
        self._last_planned_tiles = []
        return True

    def notify_step_feedback(
        self,
        outcome_tag: str,
        scene_after: str,
        map_key_after: str,
    ) -> None:
        """Feed post-action ground truth back into the active skill for instant rerouting or halt."""
        if self._active is None:
            return

        if outcome_tag in {"BLOCKED", "TEMP_ACTOR", "SOLID_BLOCKED"}:
            self._blocked_streak += 1
        elif outcome_tag in {"MOVED", "JUMPED", "WARPED"}:
            self._blocked_streak = 0

        if outcome_tag in {"VISUAL_STATIC", "NOOP"}:
            self._ui_static_streak += 1
        else:
            self._ui_static_streak = 0

        # If a skill caused an unexpected map warp, check whether the active skill expected it.
        if self._origin_map_key and map_key_after and map_key_after != self._origin_map_key:
            if self._active.kind == "navigate_to" and self._active.allow_warp_at_goal:
                self._last_event = f"warped_goal:{map_key_after}"
                self.clear(self._last_event)
            elif self._active.kind in {"navigate_to", "explore_frontier"}:
                self._last_event = f"unexpected_warp:{map_key_after}"
                self.clear(self._last_event)
            elif self._active.kind == "press_buttons" and scene_after == "battle":
                self._last_event = "battle_interrupt"
                self.clear(self._last_event)

    def next_action(
        self,
        scene: str,
        pose: VisualPose | Any,
        world: WorldMemory,
        pathfinder: DirectedGridPathfinder,
        current_step: int,
        choice_box_open: bool = False,
        frame_rgb: np.ndarray | None = None,
    ) -> SkillStepOutcome:
        """Compute the next mechanical GBA button press from pure-screen `VisualPose`, or report completion/interruption."""
        in_overworld = bool(getattr(pose, "in_overworld", getattr(pose, "in_game", False)))
        pose_map_key = str(getattr(pose, "map_key", "") or "")
        pose_x = int(getattr(pose, "x", 0))
        pose_y = int(getattr(pose, "y", 0))

        while self._active is not None:
            sk = self._active
            label = sk.label()

            if self._steps_taken >= sk.max_steps:
                if self._advance_queue(pose_map_key, scene):
                    continue
                self.clear(f"budget_reached:{label}")
                return SkillStepOutcome(
                    action=None,
                    status="completed",
                    reason=f"skill_budget_reached:{label}",
                    skill_label=label,
                )

            if sk.kind == "enter_text":
                obs = inspect_text_entry_keyboard(frame_rgb) if frame_rgb is not None else None
                if obs is None:
                    if self._submit_stage >= 2 or (not sk.submit and self._text_idx >= len(sk.text)):
                        if self._advance_queue(pose_map_key, scene):
                            continue
                        self.clear(f"entered_text:{sk.text}")
                        return SkillStepOutcome(
                            action=None,
                            status="completed",
                            reason=f"entered_text:{sk.text}",
                            skill_label=label,
                        )
                    self.clear("not_on_text_entry_screen")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason="not_on_text_entry_screen",
                        skill_label=label,
                    )

                # Phase A: Clear any stray characters already typed in the input slots via B
                if sk.clear_existing and not self._clearing_done:
                    if obs.has_typed_chars and self._steps_taken < 10:
                        self._steps_taken += 1
                        self._last_planned_tiles = []
                        return SkillStepOutcome(
                            action="B",
                            status="running",
                            reason="clear_existing_char",
                            skill_label=label,
                        )
                    self._clearing_done = True

                # Phase B: Visually track live cursor & page to type each character cleanly
                if self._text_idx < len(sk.text):
                    ch = sk.text[self._text_idx]
                    target_spec = lookup_gba_keyboard_char(ch)
                    if target_spec is None:
                        self._text_idx += 1
                        continue
                    req_page, tr, tc = target_spec
                    if ch == " " and obs.page in {"upper", "lower"}:
                        req_page = obs.page

                    if obs.cursor == "right_panel":
                        self._steps_taken += 1
                        self._last_planned_tiles = []
                        return SkillStepOutcome(
                            action="LEFT",
                            status="running",
                            reason="exit_right_panel",
                            skill_label=label,
                        )
                    if obs.page != req_page:
                        self._steps_taken += 1
                        self._last_planned_tiles = []
                        return SkillStepOutcome(
                            action="SELECT",
                            status="running",
                            reason=f"switch_page->{req_page}",
                            skill_label=label,
                        )

                    assert isinstance(obs.cursor, tuple)
                    cr, cc = obs.cursor
                    if cr < tr:
                        step_btn = "DOWN"
                    elif cr > tr:
                        step_btn = "UP"
                    elif cc < tc:
                        step_btn = "RIGHT"
                    elif cc > tc:
                        step_btn = "LEFT"
                    else:
                        self._text_idx += 1
                        self._steps_taken += 1
                        self._last_planned_tiles = []
                        return SkillStepOutcome(
                            action="A",
                            status="running",
                            reason=f"type[{self._text_idx}/{len(sk.text)}]:{ch}",
                            skill_label=label,
                        )
                    self._steps_taken += 1
                    self._last_planned_tiles = []
                    return SkillStepOutcome(
                        action=step_btn,
                        status="running",
                        reason=f"seek({cr},{cc})->({tr},{tc})[{ch}]",
                        skill_label=label,
                    )

                # Phase C: Submit via START (jump to OK) -> A
                if not sk.submit:
                    if self._advance_queue(pose_map_key, scene):
                        continue
                    self.clear(f"entered_text:{sk.text}")
                    return SkillStepOutcome(
                        action=None,
                        status="completed",
                        reason=f"entered_text:{sk.text}",
                        skill_label=label,
                    )
                self._steps_taken += 1
                self._last_planned_tiles = []
                if self._submit_stage == 0:
                    self._submit_stage = 1
                    return SkillStepOutcome(
                        action="START",
                        status="running",
                        reason="jump_to_ok",
                        skill_label=label,
                    )
                if self._submit_stage == 1:
                    self._submit_stage = 2
                    return SkillStepOutcome(
                        action="A",
                        status="running",
                        reason="confirm_ok",
                        skill_label=label,
                    )
                self._submit_stage = 1
                return SkillStepOutcome(
                    action="START",
                    status="running",
                    reason="retry_jump_to_ok",
                    skill_label=label,
                )

            if sk.kind == "press_buttons":
                # Interrupt only if an overworld macro gets ambushed by a battle or warped away unexpectedly.
                if self._origin_scene == "overworld" and scene in {"battle", "wild_battle", "trainer_battle"}:
                    self.clear("battle_interrupt")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason="battle_interrupt",
                        skill_label=label,
                    )
                if self._button_idx >= len(sk.buttons):
                    if self._advance_queue(pose_map_key, scene):
                        continue
                    self.clear(f"completed:{label}")
                    return SkillStepOutcome(
                        action=None,
                        status="completed",
                        reason=f"completed:{label}",
                        skill_label=label,
                    )
                btn = sk.buttons[self._button_idx]
                self._button_idx += 1
                self._steps_taken += 1
                self._last_planned_tiles = []
                return SkillStepOutcome(
                    action=btn,
                    status="running",
                    reason=f"macro[{self._button_idx}/{len(sk.buttons)}]:{btn}",
                    skill_label=label,
                )

            if sk.kind == "advance_dialog":
                if scene != "dialog":
                    if self._advance_queue(pose_map_key, scene):
                        continue
                    self.clear(f"dialog_ended:{scene}")
                    return SkillStepOutcome(
                        action=None,
                        status="completed",
                        reason=f"dialog_ended:{scene}",
                        skill_label=label,
                    )
                # Pure-pixel choice popup detection: halt BEFORE pressing A on any Yes/No or option box!
                if choice_box_open:
                    self.clear("choice_box_detected")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason="choice_box_detected",
                        skill_label=label,
                    )
                # Stop automatically if pressing A stops advancing the UI
                if self._ui_static_streak >= 2:
                    self.clear("dialog_choice_or_static")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason="dialog_choice_or_static",
                        skill_label=label,
                    )
                self._steps_taken += 1
                self._last_planned_tiles = []
                return SkillStepOutcome(
                    action="A",
                    status="running",
                    reason=f"advance_dialog[{self._steps_taken}/{sk.max_steps}]",
                    skill_label=label,
                )

            if sk.kind == "navigate_to":
                if not in_overworld or not pose_map_key:
                    self.clear("visual_pose_unavailable")
                    return SkillStepOutcome(
                        action=None,
                        status="failed",
                        reason="visual_pose_unavailable",
                        skill_label=label,
                    )
                if scene != "overworld":
                    self.clear(f"scene_changed:{scene}")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason=f"scene_changed:{scene}",
                        skill_label=label,
                    )
                if self._origin_map_key and pose_map_key != self._origin_map_key:
                    done_status: Literal["completed", "interrupted"] = (
                        "completed" if sk.allow_warp_at_goal else "interrupted"
                    )
                    self.clear(f"warped:{pose_map_key}")
                    return SkillStepOutcome(
                        action=None,
                        status=done_status,
                        reason=f"warped:{pose_map_key}",
                        skill_label=label,
                    )
                if self._blocked_streak >= 3:
                    self.clear("blocked_streak_abort")
                    return SkillStepOutcome(
                        action=None,
                        status="failed",
                        reason="blocked_streak_abort",
                        skill_label=label,
                    )

                assert sk.target_x is not None and sk.target_y is not None
                goal = (sk.target_x, sk.target_y)
                if (pose_x, pose_y) == goal:
                    if sk.interact_on_arrival and not self._pending_interact_after_arrival:
                        self._pending_interact_after_arrival = True
                        self._steps_taken += 1
                        self._last_planned_tiles = []
                        return SkillStepOutcome(
                            action="A",
                            status="running",
                            reason="interact_on_arrival",
                            skill_label=label,
                        )
                    if self._advance_queue(pose_map_key, scene):
                        continue
                    self.clear(f"arrived:{goal}")
                    return SkillStepOutcome(
                        action=None,
                        status="completed",
                        reason=f"arrived:{goal}",
                        skill_label=label,
                    )

                path = pathfinder.find_path(
                    world=world,
                    map_key=pose_map_key,
                    start=(pose_x, pose_y),
                    goal=goal,
                    current_step=current_step,
                    allow_warp_at_goal=sk.allow_warp_at_goal,
                )
                if not path:
                    self.clear(f"no_path:{goal}")
                    return SkillStepOutcome(
                        action=None,
                        status="failed",
                        reason=f"no_path:{goal}",
                        skill_label=label,
                    )
                self._steps_taken += 1
                self._last_planned_tiles = pathfinder.simulate_path_tiles(
                    world, pose_map_key, (pose_x, pose_y), path
                )
                return SkillStepOutcome(
                    action=path[0],
                    status="running",
                    reason=f"astar[{len(path)}left]->{goal}",
                    skill_label=label,
                    planned_tiles=list(self._last_planned_tiles),
                )

            if sk.kind == "explore_frontier":
                if not in_overworld or not pose_map_key:
                    self.clear("visual_pose_unavailable")
                    return SkillStepOutcome(
                        action=None,
                        status="failed",
                        reason="visual_pose_unavailable",
                        skill_label=label,
                    )
                if scene != "overworld":
                    self.clear(f"scene_changed:{scene}")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason=f"scene_changed:{scene}",
                        skill_label=label,
                    )
                if self._origin_map_key and pose_map_key != self._origin_map_key:
                    self.clear(f"warped:{pose_map_key}")
                    return SkillStepOutcome(
                        action=None,
                        status="interrupted",
                        reason=f"warped:{pose_map_key}",
                        skill_label=label,
                    )
                if self._blocked_streak >= 3:
                    self.clear("frontier_blocked_abort")
                    return SkillStepOutcome(
                        action=None,
                        status="failed",
                        reason="frontier_blocked_abort",
                        skill_label=label,
                    )

                # If we reached the chosen frontier tile, complete cleanly so the agent inspects the new view!
                if self._frontier_target is not None and (pose_x, pose_y) == self._frontier_target:
                    if self._advance_queue(pose_map_key, scene):
                        continue
                    self.clear(f"frontier_reached:{self._frontier_target}")
                    return SkillStepOutcome(
                        action=None,
                        status="completed",
                        reason=f"frontier_reached:{self._frontier_target}",
                        skill_label=label,
                    )

                # Re-plan to current frontier target, or pick a fresh nearest frontier
                path: list[str] | None = None
                if self._frontier_target is not None:
                    path = pathfinder.find_path(
                        world=world,
                        map_key=pose_map_key,
                        start=(pose_x, pose_y),
                        goal=self._frontier_target,
                        current_step=current_step,
                        allow_warp_at_goal=False,
                    )
                if not path:
                    found = pathfinder.find_nearest_frontier(
                        world=world,
                        map_key=pose_map_key,
                        start=(pose_x, pose_y),
                        current_step=current_step,
                        preferred_direction=sk.preferred_direction,
                    )
                    if found is None:
                        self.clear("no_frontier_found")
                        return SkillStepOutcome(
                            action=None,
                            status="failed",
                            reason="no_frontier_found",
                            skill_label=label,
                        )
                    self._frontier_target, path = found

                self._steps_taken += 1
                self._last_planned_tiles = pathfinder.simulate_path_tiles(
                    world, pose_map_key, (pose_x, pose_y), path
                )
                return SkillStepOutcome(
                    action=path[0],
                    status="running",
                    reason=f"frontier->{self._frontier_target}[{len(path)}left]",
                    skill_label=label,
                    planned_tiles=list(self._last_planned_tiles),
                )

        return SkillStepOutcome(action=None, status="idle")

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "active": self._active is not None,
            "label": self._active.label() if self._active is not None else "",
            "kind": self._active.kind if self._active is not None else "",
            "reason": self._active.reason if self._active is not None else "",
            "steps_taken": self._steps_taken,
            "max_steps": self._active.max_steps if self._active is not None else 0,
            "queued_count": len(self._queue),
            "planned_tiles": [list(t) for t in self._last_planned_tiles[:16]],
            "last_event": self._last_event,
        }
