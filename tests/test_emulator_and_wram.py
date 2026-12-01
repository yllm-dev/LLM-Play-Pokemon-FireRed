from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image

from emulator.base import GBA_HEIGHT, GBA_WIDTH
from emulator.mock_backend import MockGbaEmulator
from emulator.vision import (
    PLAYER_TILE_ROW,
    compute_dhash,
    compute_ui_signature,
    draw_overworld_grid,
    prepare_ai_frame,
    upscale_nearest,
)
from emulator.wram_probe import (
    _SUBSTRUCT_ORDERS,
    ADDR_PLAYER_PARTY,
    ADDR_PLAYER_PARTY_COUNT,
    ADDR_SAVE_BLOCK_1_PTR,
    ADDR_SAVE_BLOCK_2_PTR,
    EWRAM_START,
    IWRAM_START,
    PARTY_MON_STRIDE,
    SB1_BADGE_BYTE_OFFSET,
    SB1_MAP_GROUP,
    SB1_MAP_NUM,
    SB1_MONEY,
    SB1_POS_X,
    SB2_ENCRYPTION_KEY_OFFSET,
    FireRedWramProbe,
)


class _DictMemoryReader:
    def __init__(self, ewram: bytearray, iwram: bytearray) -> None:
        self.ewram = ewram
        self.iwram = iwram

    def read_bytes(self, address: int, length: int) -> bytes | None:
        if EWRAM_START <= address and address + length <= EWRAM_START + len(self.ewram):
            off = address - EWRAM_START
            return bytes(self.ewram[off : off + length])
        if IWRAM_START <= address and address + length <= IWRAM_START + len(self.iwram):
            off = address - IWRAM_START
            return bytes(self.iwram[off : off + length])
        return None


def _encode_gen3_pokemon(
    *,
    species_id: int,
    level: int,
    hp: int,
    max_hp: int,
    personality: int = 0x12345678,
    ot_id: int = 0x0000BEEF,
) -> bytes:
    buf = bytearray(PARTY_MON_STRIDE)
    struct.pack_into("<II", buf, 0x00, personality, ot_id)
    order = _SUBSTRUCT_ORDERS[personality % 24]
    growth_idx = order.index("G")
    sub_off = 0x20 + growth_idx * 12
    key = personality ^ ot_id
    encrypted_growth_word0 = (species_id & 0xFFFF) ^ key
    struct.pack_into("<I", buf, sub_off, encrypted_growth_word0)
    buf[0x54] = level
    struct.pack_into("<HH", buf, 0x56, hp, max_hp)
    return bytes(buf)


def test_wram_probe_decodes_bpre_saveblock_party_and_badges() -> None:
    ewram = bytearray(0x40000)
    iwram = bytearray(0x8000)

    sb1_addr = EWRAM_START + 0x5000
    sb2_addr = EWRAM_START + 0x9000
    struct.pack_into("<I", iwram, ADDR_SAVE_BLOCK_1_PTR - IWRAM_START, sb1_addr)
    struct.pack_into("<I", iwram, ADDR_SAVE_BLOCK_2_PTR - IWRAM_START, sb2_addr)

    sb1_off = sb1_addr - EWRAM_START
    sb2_off = sb2_addr - EWRAM_START
    enc_key = 0x72AB1D85
    struct.pack_into("<I", ewram, sb2_off + SB2_ENCRYPTION_KEY_OFFSET, enc_key)

    struct.pack_into("<hh", ewram, sb1_off + SB1_POS_X, 11, 23)
    ewram[sb1_off + SB1_MAP_GROUP] = 6
    ewram[sb1_off + SB1_MAP_NUM] = 2  # Pewter Gym
    # Store XOR-encrypted money matching real FireRed Gen 3 behavior (`3000 ^ enc_key`)
    struct.pack_into("<I", ewram, sb1_off + SB1_MONEY, 3000 ^ enc_key)
    ewram[sb1_off + SB1_BADGE_BYTE_OFFSET] = 0b00000011  # Boulder + Cascade badges

    ewram[ADDR_PLAYER_PARTY_COUNT - EWRAM_START] = 2
    p0 = _encode_gen3_pokemon(species_id=1, level=14, hp=39, max_hp=41, personality=101, ot_id=5555)
    p1 = _encode_gen3_pokemon(species_id=25, level=11, hp=28, max_hp=32, personality=202, ot_id=5555)
    party_off = ADDR_PLAYER_PARTY - EWRAM_START
    ewram[party_off : party_off + PARTY_MON_STRIDE] = p0
    ewram[party_off + PARTY_MON_STRIDE : party_off + 2 * PARTY_MON_STRIDE] = p1

    probe = FireRedWramProbe(_DictMemoryReader(ewram, iwram))
    snap = probe.read_snapshot()

    assert snap.in_game is True
    assert "Pewter Gym" in snap.map_name and "深灰道馆" in snap.map_name
    assert (snap.x, snap.y) == (11, 23)
    assert snap.money == 3000
    assert snap.badges == ["Boulder", "Cascade"]
    assert snap.party_count == 2
    assert "Bulbasaur" in snap.party[0].species_name and "妙蛙种子" in snap.party[0].species_name
    assert snap.party[0].level == 14
    assert snap.party[0].hp == 39 and snap.party[0].max_hp == 41
    assert "Pikachu" in snap.party[1].species_name and "皮卡丘" in snap.party[1].species_name
    assert PLAYER_TILE_ROW == 5


def test_mock_gba_movement_collision_warp_brock_and_savestate(tmp_path: Path) -> None:
    emu = MockGbaEmulator(saves_dir=tmp_path / "saves")
    frame = emu.get_frame_rgb()
    assert frame.shape == (GBA_HEIGHT, GBA_WIDTH, 3)

    # Initial position in Pallet Town is (7, 6)
    snap0 = emu.read_wram_snapshot()
    assert snap0.map_name == "Pallet Town" and (snap0.x, snap0.y) == (7, 6)

    # Save state at slot1
    slot_info = emu.save_state("slot1", step=1)
    assert slot_info.slot == "slot1"
    assert slot_info.thumbnail_b64

    # Walk into southern border wall repeatedly -> must collide and stay inside map
    for _ in range(6):
        emu.execute_action("DOWN")
    walled = emu.read_wram_snapshot()
    assert walled.y == 8  # y=9 is wall
    emu.execute_action("DOWN")
    assert emu.read_wram_snapshot().y == 8  # Still blocked!

    # Restore slot1 -> back at (7, 6)
    emu.load_state("slot1")
    assert (emu.read_wram_snapshot().x, emu.read_wram_snapshot().y) == (7, 6)

    # Walk north through Pallet Town -> Route 1 -> Viridian Forest -> Pewter Gym -> defeat Brock!
    for _ in range(6):
        emu.execute_action("UP")
    assert emu.read_wram_snapshot().map_name == "Route 1"

    for _ in range(10):
        if emu.mode in {"wild_battle", "dialog"}:
            emu.execute_action("A")
        else:
            emu.execute_action("UP")
        if emu.read_wram_snapshot().map_name == "Viridian Forest":
            break
    assert emu.read_wram_snapshot().map_name == "Viridian Forest"

    for _ in range(15):
        if emu.mode in {"wild_battle", "dialog"}:
            emu.execute_action("A")
        else:
            emu.execute_action("UP")
        if emu.read_wram_snapshot().map_name == "Pewter Gym":
            break
    assert emu.read_wram_snapshot().map_name == "Pewter Gym"

    # Walk up to Brock at (7, 3) -> stop at (7, 4), press A to fight & win Boulder Badge
    for _ in range(6):
        emu.execute_action("UP")
    assert (emu.read_wram_snapshot().x, emu.read_wram_snapshot().y) == (7, 4)

    for _ in range(5):
        emu.execute_action("A")
    final_snap = emu.read_wram_snapshot()
    assert "Boulder" in final_snap.badges


def test_vision_upscale_grid_overlay_and_dhash() -> None:
    emu = MockGbaEmulator()
    native = emu.get_frame_image()

    up2 = upscale_nearest(native, scale=2)
    up3 = upscale_nearest(native, scale=3)
    assert up2.size == (480, 320)
    assert up3.size == (720, 480)

    gridded = draw_overworld_grid(native, scale=2)
    assert gridded.size == (480, 320)
    # Grid overlay modifies pixels relative to clean upscaled image
    assert not np.array_equal(np.asarray(up2), np.asarray(gridded))

    # Non-overworld scenes skip grid overlay to keep dialog/menus clean
    dialog_frame = prepare_ai_frame(native, scale=2, enable_grid_overlay=True, scene_hint="dialog")
    assert np.array_equal(np.asarray(up2), np.asarray(dialog_frame))

    h1 = compute_dhash(native)
    assert len(h1) == 16
    emu.execute_action("UP")
    h2 = compute_dhash(emu.get_frame_image())
    assert h1 != h2


def test_ui_signature_detects_tiny_menu_cursor_movement_missed_by_dhash() -> None:
    # Build two 240x160 white dialog/Yes-No frames where only a tiny 6x8 black `▶` cursor moves down 16px
    arr_top = np.full((GBA_HEIGHT, GBA_WIDTH, 3), 248, dtype=np.uint8)
    arr_bot = arr_top.copy()
    arr_top[72:80, 176:182, :] = 16  # Row 1 ("YES")
    arr_bot[88:96, 176:182, :] = 16  # Row 2 ("NO")

    img_top = Image.fromarray(arr_top, mode="RGB")
    img_bot = Image.fromarray(arr_bot, mode="RGB")

    # 4x4-block Nyquist UI signature MUST distinguish the cursor row cleanly
    sig_top = compute_ui_signature(img_top)
    sig_bot = compute_ui_signature(img_bot)
    assert sig_top != sig_bot
    # Identical frame yields identical signature
    assert compute_ui_signature(img_top.copy()) == sig_top
