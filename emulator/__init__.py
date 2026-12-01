from __future__ import annotations

import logging
from pathlib import Path

from config import Settings
from emulator.base import (
    ACTION_TO_BUTTON,
    ALL_ACTIONS,
    GBA_HEIGHT,
    GBA_WIDTH,
    ActionName,
    GbaButton,
    GbaEmulator,
    PartyMember,
    SaveSlotInfo,
    WramSnapshot,
)
from emulator.libretro_backend import LibretroMgbaEmulator, discover_libretro_core
from emulator.mgba_backend import PyMgbaEmulator
from emulator.mock_backend import MockGbaEmulator

logger = logging.getLogger(__name__)


def create_emulator(settings: Settings, force_mock: bool = False) -> GbaEmulator:
    """Instantiate the best available GBA emulator backend according to settings."""
    backend = "mock" if force_mock else settings.emulator_backend
    saves_dir = settings.saves_dir

    if backend == "mock":
        return MockGbaEmulator(saves_dir=saves_dir)

    rom_path: Path | None = settings.resolve_rom_path()

    if backend == "pymgba":
        if rom_path is None:
            raise FileNotFoundError(f"ROM not found at {settings.rom_path}")
        return PyMgbaEmulator(rom_path=rom_path, saves_dir=saves_dir)

    if backend == "libretro":
        if rom_path is None:
            raise FileNotFoundError(f"ROM not found at {settings.rom_path}")
        core = discover_libretro_core(settings.libretro_core_path)
        if core is None:
            raise FileNotFoundError(
                "mgba_libretro core not found. Run `uv run python -m emulator.fetch_core` first."
            )
        return LibretroMgbaEmulator(rom_path=rom_path, core_path=core, saves_dir=saves_dir)

    # auto mode: prefer pymgba -> libretro -> mock fallback
    if rom_path is not None:
        try:
            return PyMgbaEmulator(rom_path=rom_path, saves_dir=saves_dir)
        except Exception:
            pass
        core = discover_libretro_core(settings.libretro_core_path)
        if core is not None:
            logger.info("Using Libretro mGBA core at %s with ROM %s", core, rom_path)
            return LibretroMgbaEmulator(rom_path=rom_path, core_path=core, saves_dir=saves_dir)
        logger.warning(
            "ROM found (%s) but neither pymgba nor mgba_libretro core was available; "
            "falling back to MockGbaEmulator. Run `uv run python -m emulator.fetch_core` for real GBA.",
            rom_path,
        )
    else:
        logger.info("No .gba ROM found; using MockGbaEmulator.")
    return MockGbaEmulator(saves_dir=saves_dir)


__all__ = [
    "ACTION_TO_BUTTON",
    "ALL_ACTIONS",
    "ActionName",
    "GBA_HEIGHT",
    "GBA_WIDTH",
    "GbaButton",
    "GbaEmulator",
    "LibretroMgbaEmulator",
    "MockGbaEmulator",
    "PartyMember",
    "PyMgbaEmulator",
    "SaveSlotInfo",
    "WramSnapshot",
    "create_emulator",
]
