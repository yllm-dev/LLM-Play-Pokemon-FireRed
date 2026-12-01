from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from emulator.base import GbaEmulator, PartyMember, WramSnapshot
from emulator.wram_probe import (
    EWRAM_END,
    EWRAM_START,
    KANTO_BADGE_NAMES,
    PARTY_MON_STRIDE,
    decode_gen3_species_id,
    resolve_species_name,
)

if TYPE_CHECKING:
    from config import Settings

# GBA cartridge header stores the 4-byte ASCII Game Code at ROM offset 0xAC..0xB0.
GBA_GAME_CODE_OFFSET = 0xAC

HOENN_BADGE_NAMES: tuple[str, ...] = (
    "Stone",
    "Knuckle",
    "Dynamo",
    "Heat",
    "Balance",
    "Feather",
    "Mind",
    "Rain",
)

# Emerald (BPEE) verified pret/pokeemerald WRAM addresses
_EMERALD_SB1_PTR = 0x03005D8C
_EMERALD_SB2_PTR = 0x03005D90
_EMERALD_PARTY_COUNT = 0x020244E9
_EMERALD_PARTY = 0x020244EC
_EMERALD_SB1_MONEY = 0x0490
_EMERALD_SB2_ENC_KEY = 0x00AC
_EMERALD_SB1_FLAGS = 0x1270
_EMERALD_BADGE01_FLAG = 0x867

# Ruby/Sapphire (AXVE/AXPE) verified pret/pokeruby static WRAM addresses
_RS_SB1_BASE = 0x02025734
_RS_PARTY_COUNT = 0x03004350
_RS_PARTY = 0x03004360
_RS_SB1_MONEY = 0x0490
_RS_SB1_FLAGS = 0x1220
_RS_BADGE01_FLAG = 0x807

HOENN_MAP_NAMES: dict[tuple[int, int], str] = {
    (0, 0): "草根镇/未白镇 (Littleroot Town)",
    (0, 1): "古玫镇 (Oldale Town)",
    (0, 2): "武斗镇 (Dewford Town)",
    (0, 3): "釜炎镇 (Lavaridge Town)",
    (0, 4): "秋叶镇 (Fallarbor Town)",
    (0, 5): "绿荫镇 (Verdanturf Town)",
    (0, 6): "暮水镇 (Pacifidlog Town)",
    (0, 7): "橙华市 (Petalburg City)",
    (0, 8): "凯那市 (Slateport City)",
    (0, 9): "紫堇市 (Mauville City)",
    (0, 10): "卡那兹市 (Rustboro City)",
    (0, 11): "茵郁市 (Fortree City)",
    (0, 12): "水静市 (Lilycove City)",
    (0, 13): "绿岭市 (Mossdeep City)",
    (0, 14): "琉璃市 (Sootopolis City)",
    (0, 15): "彩幽市 (Ever Grande City)",
    (0, 16): "101号道路 (Route 101)",
    (0, 17): "102号道路 (Route 102)",
    (0, 18): "103号道路 (Route 103)",
    (0, 19): "104号道路 (Route 104)",
}


def detect_gba_game_code(rom_path: str | Path | None) -> str:
    """Read the 4-byte ASCII Game Code at offset `0xAC` of a GBA ROM header.

    Examples: `BPRE` (FireRed US), `BPGE` (LeafGreen US), `AXVE` (Ruby US),
    `AXPE` (Sapphire US), `BPEE` (Emerald US). Returns `""` if unavailable.
    """
    if rom_path is None:
        return ""
    path = Path(rom_path)
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(GBA_GAME_CODE_OFFSET)
            raw = fh.read(4)
        if len(raw) != 4:
            return ""
        code = raw.decode("ascii", errors="ignore").strip().upper()
        if len(code) == 4 and code.isalnum():
            return code
    except OSError:
        return ""
    return ""


def _extract_memory_reader(emulator: GbaEmulator) -> Any | None:
    """Return an object exposing `read_bytes(addr, length)` if the emulator supports raw GBA RAM reads."""
    mem_reader = getattr(emulator, "_mem_reader", None)
    if mem_reader is not None and callable(getattr(mem_reader, "read_bytes", None)):
        return mem_reader
    probe = getattr(emulator, "_wram_probe", None)
    probe_reader = getattr(probe, "reader", None) if probe is not None else None
    if probe_reader is not None and callable(getattr(probe_reader, "read_bytes", None)):
        return probe_reader
    return None


def _decode_bit_flags(reader: Any, flags_base: int, start_flag: int, names: tuple[str, ...]) -> tuple[int, list[str]]:
    mask = 0
    badges: list[str] = []
    for idx, name in enumerate(names):
        flag_id = start_flag + idx
        byte_raw = reader.read_bytes(flags_base + (flag_id >> 3), 1)
        if byte_raw and (byte_raw[0] & (1 << (flag_id & 7))):
            mask |= 1 << idx
            badges.append(name)
    return mask, badges


def _read_gen3_party(reader: Any, party_addr: int, count: int) -> list[PartyMember]:
    party: list[PartyMember] = []
    count = max(0, min(6, count))
    if count <= 0:
        return party
    blob = reader.read_bytes(party_addr, count * PARTY_MON_STRIDE)
    if not blob or len(blob) != count * PARTY_MON_STRIDE:
        return party
    for idx in range(count):
        chunk = blob[idx * PARTY_MON_STRIDE : (idx + 1) * PARTY_MON_STRIDE]
        species_id = decode_gen3_species_id(chunk)
        status = struct.unpack_from("<I", chunk, 0x50)[0]
        level = chunk[0x54]
        hp, max_hp = struct.unpack_from("<HH", chunk, 0x56)
        if species_id == 0 and max_hp == 0:
            continue
        party.append(
            PartyMember(
                slot=idx + 1,
                species_id=species_id,
                species_name=resolve_species_name(species_id),
                level=int(level),
                hp=int(hp),
                max_hp=int(max_hp),
                status=int(status),
            )
        )
    return party


class GameAdapter(ABC):
    """Game-agnostic abstraction layer separating memory/telemetry details from the Harness core."""

    def __init__(self, game_code: str = "") -> None:
        self._game_code = game_code

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Short machine identifier (`firered`, `hoenn`, `pure_vision`)."""

    @property
    @abstractmethod
    def game_title(self) -> str:
        """Human-readable game family title."""

    @property
    def game_code(self) -> str:
        return self._game_code

    @property
    @abstractmethod
    def supports_wram(self) -> bool:
        """Whether this adapter can read structured WRAM telemetry."""

    @property
    def badge_names(self) -> tuple[str, ...]:
        return KANTO_BADGE_NAMES

    @abstractmethod
    def read_state(self, emulator: GbaEmulator, enable_wram: bool = True) -> WramSnapshot:
        """Read structured telemetry from the emulator, or return a pure-vision snapshot when unavailable."""

    def classify_scene(self, frame_rgb: np.ndarray, wram: WramSnapshot | None = None) -> str:
        """Game-agnostic Gen 3 GBA visual scene classifier (title / battle / dialog / menu / overworld).

        Uses strictly generic GBA UI layout geometry (bottom textbox contrast, battle HUD bar bands,
        title/menu screens) without relying on WRAM or hardcoding any game-specific plot/map.
        """
        if wram is not None and self.supports_wram and wram.source != "vision_only" and not wram.in_game:
            return "title"

        arr = frame_rgb.astype(np.float32)
        h, w, _ = arr.shape
        if h < 120 or w < 160:
            return "overworld"
        # Dark boot / fade / blackout screens (darkest real indoor rooms have mean >= 40)
        if float(arr.mean()) < 32.0:
            return "title"

        # Bottom dialog/battle textbox band (y=116..152, x=16..224).
        # Note: bright indoor floors (e.g. Lab/Center tiles ~232,232,240) must NOT trigger dialog;
        # real Gen 3 speech boxes use pure white interior pixels (>= 240 on all RGB channels).
        bottom_band = arr[116:152, 16:224, :]
        bright_white_ratio = float(
            np.mean((bottom_band[:, :, 0] >= 240) & (bottom_band[:, :, 1] >= 240) & (bottom_band[:, :, 2] >= 240))
        )
        dark_slate_ratio = float(
            np.mean(
                (bottom_band[:, :, 0] > 20)
                & (bottom_band[:, :, 0] < 95)
                & (bottom_band[:, :, 1] > 40)
                & (bottom_band[:, :, 1] < 120)
                & (bottom_band[:, :, 2] > 55)
                & (bottom_band[:, :, 2] < 140)
            )
        )

        # Gen 3 battle screen: full dark-slate battle textbox (including trainer send-out) or HUD strips
        upper_hud = arr[16:44, 12:120, :]
        upper_cream = float(
            np.mean((upper_hud[:, :, 0] > 205) & (upper_hud[:, :, 1] > 200) & (upper_hud[:, :, 2] > 170))
        )
        lower_hud = arr[74:108, 124:232, :]
        lower_cream = float(
            np.mean((lower_hud[:, :, 0] > 205) & (lower_hud[:, :, 1] > 200) & (lower_hud[:, :, 2] > 170))
        )
        if dark_slate_ratio > 0.60 or (dark_slate_ratio > 0.35 and (upper_cream > 0.25 or lower_cream > 0.25)):
            return "battle"

        # Standard GBA pure-white bottom dialogue box
        if bright_white_ratio > 0.55:
            return "dialog"

        # Start menu / Bag / Party / Yes-No full overlay box on right side
        right_panel = arr[8:132, 168:234, :]
        right_white = float(
            np.mean((right_panel[:, :, 0] >= 240) & (right_panel[:, :, 1] >= 240) & (right_panel[:, :, 2] >= 240))
        )
        if right_white > 0.65:
            return "menu"

        # Full-screen Naming / Info Card (upper-middle white panel without bottom dialog box)
        mid_card = arr[24:76, 36:204, :]
        mid_white = float(
            np.mean((mid_card[:, :, 0] >= 240) & (mid_card[:, :, 1] >= 240) & (mid_card[:, :, 2] >= 240))
        )
        if mid_white > 0.45:
            return "title"

        # Intro spotlight, controls help banner, cinematic letterbox, and uniform battle-flash frames
        top_corner = arr[0:14, 0:44, :]
        top_mid = arr[0:14, 52:132, :]
        whole_interior_std = float(np.max(arr[20:140, 20:220, :].std(axis=(0, 1))))
        if (
            float(np.max(top_corner.std(axis=(0, 1)))) < 5.5
            and float(top_corner.mean()) > 15.0
            and whole_interior_std > 12.0
        ):
            return "title"
        if (
            float(np.max(top_mid.std(axis=(0, 1)))) < 5.5
            and float(top_mid.mean()) > 15.0
            and float(top_mid[:, :, 2].mean()) > float(top_mid[:, :, 0].mean()) + 50.0
            and whole_interior_std > 12.0
        ):
            return "title"
        if float(arr[12:30, 0:120, :].mean()) < 4.0 and float(arr[0:10, 0:44, :].mean()) > 30.0:
            return "title"
        if (
            whole_interior_std < 2.0
            and float(np.max(top_corner.std(axis=(0, 1)))) < 2.0
            and 40.0 < float(arr.mean()) < 180.0
        ):
            return "title"

        return "overworld"


class FireRedAdapter(GameAdapter):
    """Pokémon FireRed / LeafGreen (Kanto Gen 3, BPRE/BPGE) WRAM + visual adapter."""

    def __init__(self, game_code: str = "BPRE") -> None:
        super().__init__(game_code=game_code)

    @property
    def adapter_name(self) -> str:
        return "firered"

    @property
    def game_title(self) -> str:
        return "Pokémon FireRed / LeafGreen (Gen 3)"

    @property
    def supports_wram(self) -> bool:
        return True

    @property
    def badge_names(self) -> tuple[str, ...]:
        return KANTO_BADGE_NAMES

    def read_state(self, emulator: GbaEmulator, enable_wram: bool = True) -> WramSnapshot:
        if not enable_wram:
            return WramSnapshot(in_game=False, map_name="Pure Vision Mode", source="vision_only")
        return emulator.read_wram_snapshot()


class HoennGen3Adapter(GameAdapter):
    """Pokémon Ruby / Sapphire / Emerald (Hoenn Gen 3, AXVE/AXPE/BPEE) WRAM + visual adapter.

    Demonstrates cross-game Harness portability: reads Hoenn SaveBlock1 coordinates, party, money,
    and Hoenn badges directly from GBA WRAM when a raw memory reader is exposed, and gracefully
    falls back to pure vision when running without raw RAM access.
    """

    def __init__(self, game_code: str = "BPEE") -> None:
        super().__init__(game_code=game_code)

    @property
    def adapter_name(self) -> str:
        return "hoenn"

    @property
    def game_title(self) -> str:
        if self._game_code.startswith("AXV"):
            return "Pokémon Ruby (Gen 3 Hoenn)"
        if self._game_code.startswith("AXP"):
            return "Pokémon Sapphire (Gen 3 Hoenn)"
        return "Pokémon Emerald / Ruby / Sapphire (Gen 3 Hoenn)"

    @property
    def supports_wram(self) -> bool:
        return True

    @property
    def badge_names(self) -> tuple[str, ...]:
        return HOENN_BADGE_NAMES

    def read_state(self, emulator: GbaEmulator, enable_wram: bool = True) -> WramSnapshot:
        if not enable_wram:
            return WramSnapshot(in_game=False, map_name="Pure Vision Mode", source="vision_only")
        reader = _extract_memory_reader(emulator)
        if reader is None:
            return WramSnapshot(in_game=False, map_name="Hoenn (Vision Fallback)", source="vision_only")

        is_emerald = self._game_code.startswith("BPE")
        if is_emerald:
            raw_sb1 = reader.read_bytes(_EMERALD_SB1_PTR, 4)
            if not raw_sb1 or len(raw_sb1) < 4:
                return WramSnapshot(in_game=False, source="hoenn_wram")
            sb1_base = struct.unpack("<I", raw_sb1)[0]
            if not (EWRAM_START <= sb1_base <= EWRAM_END - 0x2000):
                return WramSnapshot(in_game=False, source="hoenn_wram")
            party_count_addr = _EMERALD_PARTY_COUNT
            party_addr = _EMERALD_PARTY
            money_addr = sb1_base + _EMERALD_SB1_MONEY
            flags_base = sb1_base + _EMERALD_SB1_FLAGS
            badge01 = _EMERALD_BADGE01_FLAG
        else:
            sb1_base = _RS_SB1_BASE
            party_count_addr = _RS_PARTY_COUNT
            party_addr = _RS_PARTY
            money_addr = sb1_base + _RS_SB1_MONEY
            flags_base = sb1_base + _RS_SB1_FLAGS
            badge01 = _RS_BADGE01_FLAG

        header = reader.read_bytes(sb1_base, 8)
        if not header or len(header) < 8:
            return WramSnapshot(in_game=False, source="hoenn_wram")
        x, y = struct.unpack_from("<hh", header, 0)
        map_group = int(header[4])
        map_num = int(header[5])
        if map_group == 0 and map_num == 0 and x == 0 and y == 0:
            return WramSnapshot(in_game=False, source="hoenn_wram")

        raw_money_b = reader.read_bytes(money_addr, 4)
        money = struct.unpack("<I", raw_money_b)[0] if raw_money_b and len(raw_money_b) == 4 else 0
        if is_emerald:
            raw_sb2 = reader.read_bytes(_EMERALD_SB2_PTR, 4)
            if raw_sb2 and len(raw_sb2) == 4:
                sb2_base = struct.unpack("<I", raw_sb2)[0]
                if EWRAM_START <= sb2_base <= EWRAM_END - 0x1000:
                    raw_key = reader.read_bytes(sb2_base + _EMERALD_SB2_ENC_KEY, 4)
                    if raw_key and len(raw_key) == 4:
                        enc_key = struct.unpack("<I", raw_key)[0]
                        if enc_key:
                            dec = (money ^ enc_key) & 0xFFFFFFFF
                            if dec <= 999999:
                                money = dec

        raw_cnt = reader.read_bytes(party_count_addr, 1)
        party_count = int(raw_cnt[0]) if raw_cnt else 0
        party = _read_gen3_party(reader, party_addr, party_count)
        badge_mask, badges = _decode_bit_flags(reader, flags_base, badge01, HOENN_BADGE_NAMES)
        map_name = HOENN_MAP_NAMES.get((map_group, map_num), f"HoennMap({map_group},{map_num})")
        return WramSnapshot(
            in_game=True,
            map_group=map_group,
            map_num=map_num,
            map_name=map_name,
            x=int(x),
            y=int(y),
            party_count=len(party),
            party=party,
            badge_mask=badge_mask,
            badges=badges,
            money=int(money),
            source="hoenn_wram",
        )


class PureVisionAdapter(GameAdapter):
    """Zero-WRAM pure-vision adapter usable on any tile-based GBA RPG."""

    def __init__(self, game_code: str = "") -> None:
        super().__init__(game_code=game_code)

    @property
    def adapter_name(self) -> str:
        return "pure_vision"

    @property
    def game_title(self) -> str:
        return f"Generic GBA ({self._game_code})" if self._game_code else "Generic GBA (Pure Vision)"

    @property
    def supports_wram(self) -> bool:
        return False

    def read_state(self, emulator: GbaEmulator, enable_wram: bool = True) -> WramSnapshot:
        _ = (emulator, enable_wram)
        return WramSnapshot(in_game=False, map_name="Pure Vision Mode", source="vision_only")


def create_game_adapter(
    settings: Settings,
    emulator: GbaEmulator | None = None,
    rom_path: str | Path | None = None,
) -> GameAdapter:
    """Instantiate the best-matching `GameAdapter` from settings and GBA ROM header."""
    resolved_rom = Path(rom_path) if rom_path is not None else settings.resolve_rom_path()
    code = detect_gba_game_code(resolved_rom)

    mode = settings.game_adapter
    if mode == "firered":
        return FireRedAdapter(game_code=code or "BPRE")
    if mode == "hoenn":
        return HoennGen3Adapter(game_code=code or "BPEE")
    if mode == "pure_vision":
        return PureVisionAdapter(game_code=code)

    # Auto-detection from 4-byte GBA ROM code
    if code.startswith(("BPR", "BPG")):
        return FireRedAdapter(game_code=code)
    if code.startswith(("AXV", "AXP", "BPE")):
        return HoennGen3Adapter(game_code=code)
    if code:
        return PureVisionAdapter(game_code=code)

    # No ROM file present (e.g., mock backend / unit tests)
    if emulator is not None and emulator.backend_name == "mock":
        return FireRedAdapter(game_code="MOCK")
    if not settings.enable_wram_probe:
        return PureVisionAdapter()
    return FireRedAdapter(game_code="BPRE")
