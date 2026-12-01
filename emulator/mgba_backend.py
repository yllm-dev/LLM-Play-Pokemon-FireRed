from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from emulator.base import GBA_HEIGHT, GBA_WIDTH, GbaButton, GbaEmulator, WramSnapshot
from emulator.wram_probe import EWRAM_END, EWRAM_START, IWRAM_END, IWRAM_START, FireRedWramProbe


class _PyMgbaMemoryReader:
    """Read-only GBA address-space reader using `pymgba`'s core memory bus."""

    def __init__(self, core: Any) -> None:
        self._core = core

    def read_bytes(self, address: int, length: int) -> bytes | None:
        try:
            mem = self._core.memory
            if EWRAM_START <= address and (address + length) <= EWRAM_END:
                off = address - EWRAM_START
                return bytes(mem.wram[off : off + length])
            if IWRAM_START <= address and (address + length) <= IWRAM_END:
                off = address - IWRAM_START
                return bytes(mem.iwram[off : off + length])
        except Exception:
            return None
        return None


class PyMgbaEmulator(GbaEmulator):
    """Optional GBA emulator backend wrapping native `pymgba` (`mgba.core` / `mgba.image`)."""

    def __init__(self, rom_path: str | Path, saves_dir: str | Path = "./saves") -> None:
        super().__init__(saves_dir=saves_dir)
        try:
            import mgba.core as mgba_core  # type: ignore[import-not-found]
            import mgba.gba as mgba_gba  # type: ignore[import-not-found]
            import mgba.image as mgba_image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pymgba (`mgba`) is not installed. Use `libretro` backend (`python -m emulator.fetch_core`) "
                "or install `libmgba` + `mgba` Python bindings."
            ) from exc

        self.rom_path = Path(rom_path)
        if not self.rom_path.is_file():
            raise FileNotFoundError(f"GBA ROM not found: {self.rom_path}")

        self._mgba_gba = mgba_gba
        self._core = mgba_core.load_path(str(self.rom_path))
        if self._core is None:
            raise RuntimeError(f"pymgba failed to open ROM: {self.rom_path}")
        self._screen = mgba_image.Image(*self._core.desired_video_dimensions())
        self._core.set_video_buffer(self._screen)
        self._core.reset()
        self._wram_probe = FireRedWramProbe(_PyMgbaMemoryReader(self._core))
        self.step_frames(10)

    @property
    def backend_name(self) -> str:
        return "pymgba"

    def _map_button(self, btn: GbaButton) -> int | None:
        gba = self._mgba_gba.GBA
        mapping = {
            GbaButton.A: gba.KEY_A,
            GbaButton.B: gba.KEY_B,
            GbaButton.SELECT: gba.KEY_SELECT,
            GbaButton.START: gba.KEY_START,
            GbaButton.RIGHT: gba.KEY_RIGHT,
            GbaButton.LEFT: gba.KEY_LEFT,
            GbaButton.UP: gba.KEY_UP,
            GbaButton.DOWN: gba.KEY_DOWN,
            GbaButton.R: gba.KEY_R,
            GbaButton.L: gba.KEY_L,
        }
        return mapping.get(btn)

    def step_frames(self, frames: int, held_buttons: set[GbaButton] | None = None) -> None:
        keys: list[int] = []
        if held_buttons:
            for b in held_buttons:
                mapped = self._map_button(b)
                if mapped is not None:
                    keys.append(mapped)
        self._core.set_keys(*keys)
        for _ in range(max(1, frames)):
            self._core.run_frame()
            self.total_frames += 1
        self._core.clear_keys(*keys)

    def get_frame_rgb(self) -> np.ndarray:
        pil_img = self._screen.to_pil().convert("RGB")
        if pil_img.size != (GBA_WIDTH, GBA_HEIGHT):
            pil_img = pil_img.resize((GBA_WIDTH, GBA_HEIGHT))
        return np.asarray(pil_img, dtype=np.uint8)

    def read_wram_snapshot(self) -> WramSnapshot:
        return self._wram_probe.read_snapshot()

    def dump_state_bytes(self) -> bytes:
        return bytes(self._core.save_raw_state())

    def load_state_bytes(self, data: bytes) -> None:
        self._core.load_raw_state(data)

    def reset(self) -> None:
        self._core.reset()
        self.total_frames = 0
        self.step_frames(10)
