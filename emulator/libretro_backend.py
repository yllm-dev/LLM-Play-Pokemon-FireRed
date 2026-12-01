from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

from emulator.base import GBA_HEIGHT, GBA_WIDTH, GbaButton, GbaEmulator, WramSnapshot
from emulator.wram_probe import FireRedWramProbe

# Libretro constants
RETRO_DEVICE_JOYPAD = 1
RETRO_PIXEL_FORMAT_0RGB1555 = 0
RETRO_PIXEL_FORMAT_XRGB8888 = 1
RETRO_PIXEL_FORMAT_RGB565 = 2

RETRO_MEMORY_SAVE_RAM = 0
RETRO_MEMORY_SYSTEM_RAM = 2

RETRO_ENVIRONMENT_EXPERIMENTAL = 0x10000
RETRO_ENVIRONMENT_GET_CAN_DUPE = 3
RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY = 9
RETRO_ENVIRONMENT_SET_PIXEL_FORMAT = 10
RETRO_ENVIRONMENT_GET_VARIABLE = 15
RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE = 17
RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY = 31
RETRO_ENVIRONMENT_SET_MEMORY_MAPS = 36 | RETRO_ENVIRONMENT_EXPERIMENTAL
RETRO_ENVIRONMENT_SET_GEOMETRY = 37


class _RetroGameInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char_p),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("meta", ctypes.c_char_p),
    ]


class _RetroMemoryDescriptor(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint64),
        ("ptr", ctypes.c_void_p),
        ("offset", ctypes.c_size_t),
        ("start", ctypes.c_size_t),
        ("select", ctypes.c_size_t),
        ("disconnect", ctypes.c_size_t),
        ("len", ctypes.c_size_t),
        ("addrspace", ctypes.c_char_p),
    ]


class _RetroMemoryMap(ctypes.Structure):
    _fields_ = [
        ("descriptors", ctypes.POINTER(_RetroMemoryDescriptor)),
        ("num_descriptors", ctypes.c_uint),
    ]


_ENV_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint, ctypes.c_void_p)
_VIDEO_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_size_t
)
_AUDIO_SAMPLE_CB = ctypes.CFUNCTYPE(None, ctypes.c_int16, ctypes.c_int16)
_AUDIO_BATCH_CB = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t)
_INPUT_POLL_CB = ctypes.CFUNCTYPE(None)
_INPUT_STATE_CB = ctypes.CFUNCTYPE(
    ctypes.c_int16, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint
)


def default_core_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "mgba_libretro.dylib"
    if sys_name == "windows":
        return "mgba_libretro.dll"
    return "mgba_libretro.so"


def discover_libretro_core(explicit_path: str = "") -> Path | None:
    """Locate `mgba_libretro` shared library from explicit path, `./cores/`, or system RetroArch paths."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p

    fname = default_core_filename()
    candidates = [
        Path("./cores") / fname,
        Path.home() / "Library/Application Support/RetroArch/cores" / fname,
        Path.home() / ".config/retroarch/cores" / fname,
        Path("/usr/lib/libretro") / fname,
        Path("/usr/local/lib/libretro") / fname,
        Path("/opt/homebrew/lib/libretro") / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class _LibretroMemoryReader:
    """Read-only GBA address-space reader backed by Libretro memory map descriptors."""

    def __init__(self, regions: list[tuple[int, int, int, int]]) -> None:
        # Each tuple: (start_addr, length, ptr_int, offset)
        self._regions = regions

    def update_regions(self, regions: list[tuple[int, int, int, int]]) -> None:
        self._regions = regions

    def read_bytes(self, address: int, length: int) -> bytes | None:
        if length <= 0:
            return b""
        for start, rlen, ptr_int, offset in self._regions:
            if ptr_int and start <= address and (address + length) <= (start + rlen):
                rel = (address - start) + offset
                return ctypes.string_at(ptr_int + rel, length)
        return None


class LibretroMgbaEmulator(GbaEmulator):
    """Zero-C-extension pure-Python `ctypes` Libretro frontend driving `mgba_libretro`."""

    def __init__(
        self,
        rom_path: str | Path,
        core_path: str | Path,
        saves_dir: str | Path = "./saves",
    ) -> None:
        super().__init__(saves_dir=saves_dir)
        self.rom_path = Path(rom_path)
        self.core_path = Path(core_path)
        if not self.rom_path.is_file():
            raise FileNotFoundError(f"GBA ROM not found: {self.rom_path}")
        if not self.core_path.is_file():
            raise FileNotFoundError(f"Libretro mGBA core not found: {self.core_path}")

        self._pixel_format: int = RETRO_PIXEL_FORMAT_0RGB1555
        self._held_buttons: set[int] = set()
        self._frame = np.zeros((GBA_HEIGHT, GBA_WIDTH, 3), dtype=np.uint8)
        self._memory_regions: list[tuple[int, int, int, int]] = []
        self._mem_reader = _LibretroMemoryReader(self._memory_regions)
        self._wram_probe = FireRedWramProbe(self._mem_reader)
        self._sram_path = self.saves_dir / f"{self.rom_path.stem}.srm"
        self._closed = False

        # Keep byte buffers alive for C pointers passed to Libretro
        self._sys_dir_bytes = str(self.saves_dir.resolve()).encode("utf-8")
        self._save_dir_bytes = str(self.saves_dir.resolve()).encode("utf-8")
        self._rom_path_bytes = str(self.rom_path.resolve()).encode("utf-8")
        self._rom_raw = self.rom_path.read_bytes()
        self._rom_buf = ctypes.create_string_buffer(self._rom_raw, len(self._rom_raw))

        self._lib = ctypes.CDLL(str(self.core_path))
        self._configure_signatures()
        self._init_callbacks()
        self._boot_rom()

    @property
    def backend_name(self) -> str:
        return "libretro-mgba"

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.retro_init.argtypes = []
        lib.retro_init.restype = None
        lib.retro_deinit.argtypes = []
        lib.retro_deinit.restype = None
        lib.retro_reset.argtypes = []
        lib.retro_reset.restype = None
        lib.retro_run.argtypes = []
        lib.retro_run.restype = None
        lib.retro_unload_game.argtypes = []
        lib.retro_unload_game.restype = None
        lib.retro_load_game.argtypes = [ctypes.POINTER(_RetroGameInfo)]
        lib.retro_load_game.restype = ctypes.c_bool
        lib.retro_serialize_size.argtypes = []
        lib.retro_serialize_size.restype = ctypes.c_size_t
        lib.retro_serialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_serialize.restype = ctypes.c_bool
        lib.retro_unserialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_unserialize.restype = ctypes.c_bool
        lib.retro_get_memory_data.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_data.restype = ctypes.c_void_p
        lib.retro_get_memory_size.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_size.restype = ctypes.c_size_t

        lib.retro_set_environment.argtypes = [_ENV_CB]
        lib.retro_set_video_refresh.argtypes = [_VIDEO_CB]
        lib.retro_set_audio_sample.argtypes = [_AUDIO_SAMPLE_CB]
        lib.retro_set_audio_sample_batch.argtypes = [_AUDIO_BATCH_CB]
        lib.retro_set_input_poll.argtypes = [_INPUT_POLL_CB]
        lib.retro_set_input_state.argtypes = [_INPUT_STATE_CB]

    def _init_callbacks(self) -> None:
        def _env(cmd: int, data: int | None) -> bool:
            if cmd == RETRO_ENVIRONMENT_GET_CAN_DUPE and data:
                ctypes.cast(data, ctypes.POINTER(ctypes.c_bool))[0] = True
                return True
            if cmd == RETRO_ENVIRONMENT_SET_PIXEL_FORMAT and data:
                fmt = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint))[0]
                if fmt in (
                    RETRO_PIXEL_FORMAT_0RGB1555,
                    RETRO_PIXEL_FORMAT_XRGB8888,
                    RETRO_PIXEL_FORMAT_RGB565,
                ):
                    self._pixel_format = fmt
                    return True
                return False
            if cmd == RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY and data:
                ctypes.cast(data, ctypes.POINTER(ctypes.c_char_p))[0] = self._sys_dir_bytes
                return True
            if cmd == RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY and data:
                ctypes.cast(data, ctypes.POINTER(ctypes.c_char_p))[0] = self._save_dir_bytes
                return True
            if cmd == RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE and data:
                ctypes.cast(data, ctypes.POINTER(ctypes.c_bool))[0] = False
                return True
            if cmd == RETRO_ENVIRONMENT_SET_MEMORY_MAPS and data:
                mmap = ctypes.cast(data, ctypes.POINTER(_RetroMemoryMap)).contents
                regions: list[tuple[int, int, int, int]] = []
                for idx in range(mmap.num_descriptors):
                    desc = mmap.descriptors[idx]
                    if desc.ptr and desc.len > 0:
                        regions.append((int(desc.start), int(desc.len), int(desc.ptr), int(desc.offset)))
                self._memory_regions = regions
                self._mem_reader.update_regions(regions)
                return True
            if cmd == RETRO_ENVIRONMENT_SET_GEOMETRY:
                return True
            return False

        def _video(data: int | None, width: int, height: int, pitch: int) -> None:
            if not data or width <= 0 or height <= 0:
                return
            buf = ctypes.string_at(data, height * pitch)
            if self._pixel_format == RETRO_PIXEL_FORMAT_RGB565:
                row_pixels = pitch // 2
                arr = np.frombuffer(buf, dtype=np.uint16).reshape((height, row_pixels))[:, :width]
                r = ((arr >> 11) & 0x1F).astype(np.uint8)
                g = ((arr >> 5) & 0x3F).astype(np.uint8)
                b = (arr & 0x1F).astype(np.uint8)
                rgb = np.stack(
                    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)],
                    axis=-1,
                )
            elif self._pixel_format == RETRO_PIXEL_FORMAT_XRGB8888:
                row_pixels = pitch // 4
                arr = np.frombuffer(buf, dtype=np.uint32).reshape((height, row_pixels))[:, :width]
                r = ((arr >> 16) & 0xFF).astype(np.uint8)
                g = ((arr >> 8) & 0xFF).astype(np.uint8)
                b = (arr & 0xFF).astype(np.uint8)
                rgb = np.stack([r, g, b], axis=-1)
            else:
                row_pixels = pitch // 2
                arr = np.frombuffer(buf, dtype=np.uint16).reshape((height, row_pixels))[:, :width]
                r = ((arr >> 10) & 0x1F).astype(np.uint8)
                g = ((arr >> 5) & 0x1F).astype(np.uint8)
                b = (arr & 0x1F).astype(np.uint8)
                rgb = np.stack(
                    [(r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2)],
                    axis=-1,
                )
            self._frame = rgb

        def _audio_sample(_left: int, _right: int) -> None:
            return None

        def _audio_batch(_data: ctypes.POINTER(ctypes.c_int16), frames: int) -> int:
            return frames

        def _input_poll() -> None:
            return None

        def _input_state(port: int, device: int, _index: int, btn_id: int) -> int:
            if port == 0 and device == RETRO_DEVICE_JOYPAD and btn_id in self._held_buttons:
                return 1
            return 0

        # Retain references to prevent garbage collection!
        self._cb_env = _ENV_CB(_env)
        self._cb_video = _VIDEO_CB(_video)
        self._cb_audio_sample = _AUDIO_SAMPLE_CB(_audio_sample)
        self._cb_audio_batch = _AUDIO_BATCH_CB(_audio_batch)
        self._cb_input_poll = _INPUT_POLL_CB(_input_poll)
        self._cb_input_state = _INPUT_STATE_CB(_input_state)

        self._lib.retro_set_environment(self._cb_env)
        self._lib.retro_set_video_refresh(self._cb_video)
        self._lib.retro_set_audio_sample(self._cb_audio_sample)
        self._lib.retro_set_audio_sample_batch(self._cb_audio_batch)
        self._lib.retro_set_input_poll(self._cb_input_poll)
        self._lib.retro_set_input_state(self._cb_input_state)

    def _boot_rom(self) -> None:
        self._lib.retro_init()
        info = _RetroGameInfo(
            path=self._rom_path_bytes,
            data=ctypes.cast(self._rom_buf, ctypes.c_void_p),
            size=len(self._rom_raw),
            meta=None,
        )
        ok = self._lib.retro_load_game(ctypes.byref(info))
        if not ok:
            self._lib.retro_deinit()
            raise RuntimeError(f"mgba_libretro failed to load ROM: {self.rom_path}")
        # Fallback WRAM mapping if core did not call SET_MEMORY_MAPS
        if not self._memory_regions:
            ptr = self._lib.retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM)
            size = self._lib.retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM)
            if ptr and size >= 0x40000:
                self._memory_regions = [(0x02000000, int(size), int(ptr), 0)]
                self._mem_reader.update_regions(self._memory_regions)
        # Load existing GBA battery Save RAM (`.srm`) if present so native in-game saves persist
        if self._sram_path.is_file():
            sram_ptr = self._lib.retro_get_memory_data(RETRO_MEMORY_SAVE_RAM)
            sram_size = int(self._lib.retro_get_memory_size(RETRO_MEMORY_SAVE_RAM))
            if sram_ptr and sram_size > 0:
                raw_sram = self._sram_path.read_bytes()
                copy_len = min(len(raw_sram), sram_size)
                if copy_len > 0:
                    ctypes.memmove(sram_ptr, raw_sram, copy_len)
        # Advance initial boot frames so framebuffer is populated
        self.step_frames(10)

    def sync_sram(self) -> None:
        if self._closed:
            return
        sram_ptr = self._lib.retro_get_memory_data(RETRO_MEMORY_SAVE_RAM)
        sram_size = int(self._lib.retro_get_memory_size(RETRO_MEMORY_SAVE_RAM))
        if not sram_ptr or sram_size <= 0:
            return
        data = ctypes.string_at(sram_ptr, sram_size)
        # Only persist once SRAM has been written (avoid clobbering with empty/uninitialized 0xFF/0x00)
        if not any(b not in (0x00, 0xFF) for b in data[:512]):
            return
        self.saves_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._sram_path.with_suffix(".srm.tmp")
        tmp_path.write_bytes(data)
        os.replace(tmp_path, self._sram_path)

    def step_frames(self, frames: int, held_buttons: set[GbaButton] | None = None) -> None:
        self._held_buttons = {int(b) for b in held_buttons} if held_buttons else set()
        for _ in range(max(1, frames)):
            self._lib.retro_run()
            self.total_frames += 1
        self._held_buttons = set()

    def get_frame_rgb(self) -> np.ndarray:
        return self._frame.copy()

    def read_wram_snapshot(self) -> WramSnapshot:
        return self._wram_probe.read_snapshot()

    def dump_state_bytes(self) -> bytes:
        size = int(self._lib.retro_serialize_size())
        if size <= 0:
            raise RuntimeError("mgba_libretro returned serialize size 0")
        buf = ctypes.create_string_buffer(size)
        if not self._lib.retro_serialize(buf, size):
            raise RuntimeError("mgba_libretro retro_serialize failed")
        return buf.raw

    def load_state_bytes(self, data: bytes) -> None:
        buf = ctypes.create_string_buffer(data, len(data))
        if not self._lib.retro_unserialize(buf, len(data)):
            raise RuntimeError("mgba_libretro retro_unserialize failed")

    def reset(self) -> None:
        self._lib.retro_reset()
        self.total_frames = 0
        self.step_frames(10)

    def close(self) -> None:
        if not self._closed:
            try:
                self.sync_sram()
            except Exception:
                pass
            self._closed = True
            try:
                self._lib.retro_unload_game()
            finally:
                self._lib.retro_deinit()
