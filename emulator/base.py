from __future__ import annotations

import base64
import io
import json
import os
import shutil
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

GBA_WIDTH = 240
GBA_HEIGHT = 160

ActionName = Literal["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "WAIT"]

ALL_ACTIONS: tuple[ActionName, ...] = (
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "A",
    "B",
    "START",
    "SELECT",
    "WAIT",
)


class GbaButton(IntEnum):
    """Standard Libretro Joypad button indices mapped to GBA hardware keys."""

    B = 0
    SELECT = 2
    START = 3
    UP = 4
    DOWN = 5
    LEFT = 6
    RIGHT = 7
    A = 8
    L = 10
    R = 11


ACTION_TO_BUTTON: dict[str, GbaButton] = {
    "UP": GbaButton.UP,
    "DOWN": GbaButton.DOWN,
    "LEFT": GbaButton.LEFT,
    "RIGHT": GbaButton.RIGHT,
    "A": GbaButton.A,
    "B": GbaButton.B,
    "START": GbaButton.START,
    "SELECT": GbaButton.SELECT,
    "L": GbaButton.L,
    "R": GbaButton.R,
}


class PartyMember(BaseModel):
    slot: int
    species_id: int
    species_name: str
    level: int
    hp: int
    max_hp: int
    status: int = 0

    @property
    def hp_ratio(self) -> float:
        if self.max_hp <= 0:
            return 0.0
        return max(0.0, min(1.0, self.hp / self.max_hp))


class WramSnapshot(BaseModel):
    in_game: bool = False
    map_group: int = 0
    map_num: int = 0
    map_name: str = "Title / Unknown"
    x: int = 0
    y: int = 0
    party_count: int = 0
    party: list[PartyMember] = Field(default_factory=list)
    badge_mask: int = 0
    badges: list[str] = Field(default_factory=list)
    money: int = 0
    source: str = "wram"

    @property
    def map_key(self) -> str:
        return f"{self.map_group}:{self.map_num}"

    def to_compact_hud(self) -> str:
        if not self.in_game:
            return "WRAM: Title / Cutscene (SaveBlock1 not yet initialized)"
        party_txt = (
            ", ".join(
                f"{p.species_name} Lv.{p.level} ({p.hp}/{p.max_hp} HP)"
                for p in self.party
            )
            if self.party
            else "No Pokémon yet"
        )
        badges_txt = ", ".join(self.badges) if self.badges else "None (0/8)"
        return (
            f"Map: {self.map_name} [{self.map_group}:{self.map_num}] | Pos: ({self.x}, {self.y}) | "
            f"Badges: {badges_txt} | Party: {party_txt}"
        )


class SaveSlotInfo(BaseModel):
    slot: str
    updated_at: str
    map_name: str = "Unknown"
    step: int = 0
    backend: str = ""
    thumbnail_b64: str = ""
    ai_context: dict[str, Any] | None = None


class GbaEmulator(ABC):
    """Unified programmable GBA emulator abstraction for mGBA (libretro/pymgba) and MockGbaEmulator."""

    def __init__(self, saves_dir: str | Path = "./saves") -> None:
        self.saves_dir = Path(saves_dir)
        self.saves_dir.mkdir(parents=True, exist_ok=True)
        self.total_frames: int = 0
        self.last_action: str = "WAIT"
        self.last_action_saw_fade: bool = False

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the active emulator backend (`libretro-mgba`, `pymgba`, or `mock`)."""

    @abstractmethod
    def step_frames(self, frames: int, held_buttons: set[GbaButton] | None = None) -> None:
        """Advance emulation deterministically by `frames` video frames with optional held buttons."""

    @abstractmethod
    def get_frame_rgb(self) -> np.ndarray:
        """Return the latest native `240x160` RGB framebuffer as `uint8` ndarray shaped `(160, 240, 3)`."""

    @abstractmethod
    def read_wram_snapshot(self) -> WramSnapshot:
        """Read-only FireRed WRAM probe snapshot (map, coords, party HP, badges)."""

    @abstractmethod
    def dump_state_bytes(self) -> bytes:
        """Serialize complete emulator RAM/registers into raw bytes."""

    @abstractmethod
    def load_state_bytes(self, data: bytes) -> None:
        """Restore complete emulator state from serialized bytes."""

    @abstractmethod
    def reset(self) -> None:
        """Hard-reset the emulated GBA console."""

    def close(self) -> None:
        """Release any native resources held by the emulator."""

    def sync_sram(self) -> None:
        """Flush native GBA battery Save RAM (`.srm`) to disk when supported by the backend."""

    def get_frame_image(self) -> Image.Image:
        arr = self.get_frame_rgb()
        return Image.fromarray(arr, mode="RGB")

    def execute_action(
        self,
        action: str,
        scene_hint: str = "overworld",
        speed_multiplier: float = 1.0,
    ) -> int:
        """Execute a high-level GBA action with smart hold + frame stabilization timing.

        Ensures screenshots captured after returning show cleanly landed tiles or fully
        printed dialog lines rather than mid-walk blur or half-rendered text.
        """
        act = action.upper().strip()
        self.last_action = act
        self.last_action_saw_fade = False
        _ = speed_multiplier  # Emulated frame count remains exact; loop delay controls wall-clock speed.

        is_real_gba = self.backend_name != "mock"

        if act == "WAIT" or act not in ACTION_TO_BUTTON:
            self.step_frames(24)
            total_stepped = 24
        else:
            btn = ACTION_TO_BUTTON[act]
            if act in {"UP", "DOWN", "LEFT", "RIGHT"}:
                if scene_hint == "overworld":
                    # Verified on real FireRed GBA ROM: 12f hold turns AND completes 1 tile walk cleanly
                    # without wasting an extra turn-in-place step or overshooting 2 tiles.
                    hold_frames = 12
                    settle_frames = 16
                else:
                    # Crisp single cursor tick in menus / battles / dialogs so cursor never double-scrolls.
                    hold_frames = 3
                    settle_frames = 16
            elif act in {"A", "B"}:
                # Allow Chinese/English text printer and battle prompts to finish rendering cleanly.
                hold_frames = 3
                settle_frames = 30
            elif act == "SELECT":
                # GBA naming keyboard page-flip (`UPPER -> lower -> digits`) animates ~30 frames
                hold_frames = 3
                settle_frames = 36
            else:
                # START / L / R menu toggle
                hold_frames = 3
                settle_frames = 18

            self.step_frames(hold_frames, held_buttons={btn})
            self.step_frames(settle_frames, held_buttons=None)
            total_stepped = hold_frames + settle_frames

        # 100% Pure-Screen door/stairs/battle fade & iris-curtain stabilization (zero WRAM reads!)
        if is_real_gba:
            saw_fade = False
            extra_frames = 0
            prev_mean = float(self.get_frame_rgb().mean())
            for _ in range(12):
                rgb = self.get_frame_rgb()
                cur_mean = float(rgb.mean())
                in_fade = cur_mean < 18.0 or cur_mean > 242.0
                if in_fade:
                    saw_fade = True
                    self.step_frames(6)
                    extra_frames += 6
                    total_stepped += 6
                    prev_mean = cur_mean
                elif abs(cur_mean - prev_mean) > 1.2 or (saw_fade and extra_frames < 18):
                    self.step_frames(6)
                    extra_frames += 6
                    total_stepped += 6
                    prev_mean = cur_mean
                else:
                    break
            self.last_action_saw_fade = saw_fade

        return total_stepped

    def _slot_paths(self, slot: str) -> tuple[Path, Path]:
        safe = "".join(ch for ch in slot if ch.isalnum() or ch in {"_", "-"})
        if not safe:
            raise ValueError("Save slot name must be alphanumeric")
        return self.saves_dir / f"{safe}.state", self.saves_dir / f"{safe}.meta.json"

    def save_state(
        self,
        slot: str,
        step: int = 0,
        ai_context: dict[str, Any] | None = None,
        map_name: str = "",
    ) -> SaveSlotInfo:
        state_path, meta_path = self._slot_paths(slot)
        self.saves_dir.mkdir(parents=True, exist_ok=True)

        # Rotate previous `autosave_latest` -> `autosave_prev` before overwriting for crash/rollback safety
        if slot == "autosave_latest" and state_path.is_file():
            prev_state, prev_meta = self._slot_paths("autosave_prev")
            shutil.copy2(state_path, prev_state)
            if meta_path.is_file():
                shutil.copy2(meta_path, prev_meta)

        raw = self.dump_state_bytes()
        tmp_state = state_path.with_suffix(".state.tmp")
        tmp_state.write_bytes(raw)
        os.replace(tmp_state, state_path)

        img = self.get_frame_image().resize((120, 80), Image.Resampling.NEAREST)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        thumb_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        resolved_map = map_name or "Screen-Only"
        info = SaveSlotInfo(
            slot=slot,
            updated_at=datetime.now(UTC).isoformat(),
            map_name=resolved_map,
            step=step,
            backend=self.backend_name,
            thumbnail_b64=thumb_b64,
            ai_context=ai_context,
        )
        tmp_meta = meta_path.with_suffix(".meta.json.tmp")
        tmp_meta.write_text(info.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

        self.sync_sram()
        return info

    def load_state(self, slot: str) -> SaveSlotInfo:
        state_path, meta_path = self._slot_paths(slot)
        if not state_path.is_file():
            raise FileNotFoundError(f"Save slot `{slot}` not found at {state_path}")
        self.load_state_bytes(state_path.read_bytes())
        if meta_path.is_file():
            return SaveSlotInfo.model_validate_json(meta_path.read_text(encoding="utf-8"))
        return SaveSlotInfo(
            slot=slot,
            updated_at=datetime.now(UTC).isoformat(),
            map_name="Screen-Only",
            backend=self.backend_name,
        )

    def read_slot_meta(self, slot: str) -> SaveSlotInfo | None:
        _, meta_path = self._slot_paths(slot)
        if not meta_path.is_file():
            return None
        try:
            return SaveSlotInfo.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_save_slots(self) -> list[SaveSlotInfo]:
        slots: list[SaveSlotInfo] = []
        if not self.saves_dir.is_dir():
            return slots
        for meta_path in sorted(self.saves_dir.glob("*.meta.json")):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                slots.append(SaveSlotInfo.model_validate(data))
            except Exception:
                continue
        return slots
