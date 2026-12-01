from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from adapters import (
    FireRedAdapter,
    HoennGen3Adapter,
    PureVisionAdapter,
    create_game_adapter,
    detect_gba_game_code,
)
from ai.loop import DualBrainLoop, StuckDetector
from ai.models import CampaignPlan, DecisionResult, PlannerResult, QuestState, TokenUsageMetrics
from ai.planner_client import PlannerClient
from ai.prompts import build_decisions_payload, build_planner_messages, get_planner_tools
from config import Settings, load_settings
from emulator.base import WramSnapshot
from emulator.mock_backend import MockGbaEmulator
from emulator.vision import draw_overworld_grid
from harness import (
    DirectedGridPathfinder,
    MechanicalSkillRunner,
    SkillSpec,
    VisualOdometry,
    WorldMemory,
    detect_choice_box_with_dialog,
    detect_text_entry_screen,
    inspect_text_entry_keyboard,
    lookup_gba_keyboard_char,
)
from studio.server import create_app
from walkthrough.index import WalkthroughIndex


def test_world_memory_directed_edges_temp_npc_ttl_warps_and_serialization() -> None:
    wm = WorldMemory(temp_actor_ttl=6)
    wm.record_visit("4:1", "Player's House 2F", 10, 2)
    wm.record_visit("4:1", "Player's House 2F", 11, 3)

    # 1. Directed edges: blocking UP from (11,3) does NOT block RIGHT from (10,2) onto side-entry stairs (11,2)
    tag = wm.record_blocked("4:1", "Player's House 2F", 11, 3, "UP", step=10)
    assert tag == "SOLID_BLOCKED"
    assert wm.is_edge_blocked("4:1", 11, 3, "UP", current_step=11) is True
    assert wm.is_edge_blocked("4:1", 10, 2, "RIGHT", current_step=11) is False

    # 2. Wandering NPC TTL: previously visited tile blocked later becomes TEMP_ACTOR and expires cleanly
    wm.record_visit("4:1", "Player's House 2F", 9, 2)
    npc_tag = wm.record_blocked("4:1", "Player's House 2F", 10, 2, "LEFT", step=20)
    assert npc_tag == "TEMP_ACTOR"
    assert wm.is_edge_blocked("4:1", 10, 2, "LEFT", current_step=23) is True
    assert wm.is_edge_blocked("4:1", 10, 2, "LEFT", current_step=26) is False  # Expired after TTL=6!

    # 3. One-way 2-tile ledge jump recording
    jump_tag = wm.record_move("3:19", "Route 1", 5, 5, "DOWN", "3:19", "Route 1", 5, 7, step=30)
    assert jump_tag == "JUMPED"
    assert wm.get_jump_landing("3:19", 5, 5, "DOWN") == (5, 7)

    # 4. Warp auto-tagging: outbound warp + reverse arrival doorway tile on destination map
    warp_tag = wm.record_move("4:3", "Oak's Lab", 6, 12, "DOWN", "3:0", "Pallet Town", 12, 11, step=35)
    assert warp_tag == "WARPED"
    assert wm.is_warp_edge("4:3", 6, 12, "DOWN") is True
    assert wm.is_warp_tile("3:0", 12, 11) is True

    # 5. Episodic notes, ASCII map rendering & visual affordances
    wm.add_note("Stairs entered from the side", map_key="4:1", map_name="Player's House 2F")
    wm.add_note("Need Water/Grass move for Rock Gym", map_key=None)
    ascii_map = wm.render_ascii_map("4:1", 10, 2, current_step=27, radius=4)
    assert "@" in ascii_map
    assert "Adjacent edges:" in ascii_map
    assert "Stairs entered from the side" in ascii_map

    aff = wm.get_visual_affordances("3:0", 12, 12, current_step=36, planned_tiles=[(12, 13), (13, 13)])
    assert (0, -1) in aff["warps"]
    assert (0, 1) in aff["planned_path"]

    rendered = draw_overworld_grid(Image.new("RGB", (240, 160), (60, 120, 60)), scale=2, affordances=aff)
    assert rendered.size == (480, 320)

    # 6. Lossless serialization round-trip
    raw = wm.to_dict()
    wm2 = WorldMemory()
    wm2.load_dict(raw)
    assert wm2.is_edge_blocked("4:1", 11, 3, "UP", current_step=50) is True
    assert wm2.is_warp_tile("3:0", 12, 11) is True
    assert wm2.get_jump_landing("3:19", 5, 5, "DOWN") == (5, 7)
    assert any("Rock Gym" in n for n in wm2.get_notes_for_prompt("4:1"))


def test_directed_pathfinder_astar_anti_door_bounce_and_frontier_discovery() -> None:
    wm = WorldMemory()
    pf = DirectedGridPathfinder()

    # Warp arrival at (12, 11) tags (12, 11) as a known doorway warp tile
    wm.record_move("4:3", "Oak's Lab", 6, 12, "DOWN", "3:0", "Pallet Town", 12, 11, step=1)
    for x in range(10, 15):
        for y in range(10, 13):
            if (x, y) != (12, 11):
                wm.record_visit("3:0", "Pallet Town", x, y)

    # 1. Anti-door-bounce: walking from (11,11) to (13,11) MUST bypass warp tile (12,11) when allow_warp_at_goal=False
    detour = pf.find_path(wm, "3:0", (11, 11), (13, 11), current_step=2, allow_warp_at_goal=False)
    assert detour is not None
    tiles = pf.simulate_path_tiles(wm, "3:0", (11, 11), detour)
    assert (12, 11) not in tiles
    assert tiles[-1] == (13, 11)

    # 2. Explicitly targeting the doorway with allow_warp_at_goal=True steps straight onto (12,11)
    enter_door = pf.find_path(wm, "3:0", (11, 11), (12, 11), current_step=2, allow_warp_at_goal=True)
    assert enter_door == ["RIGHT"]

    # 3. Direct target with allow_warp_at_goal=False refuses to enter the warp tile
    assert pf.find_path(wm, "3:0", (11, 11), (12, 11), current_step=2, allow_warp_at_goal=False) is None

    # 4. Frontier discovery respects preferred_direction="NORTH" and never enters warp tile (12,11)
    found = pf.find_nearest_frontier(wm, "3:0", (12, 10), current_step=2, preferred_direction="NORTH")
    assert found is not None
    target_tile, path = found
    assert target_tile[1] < 10  # Northern unexplored row!
    assert path and path[0] == "UP"


class _SkillEmittingPlanner:
    """Stub Tactical Agent that dispatches mechanical skills on cold_start and tracks wakeups."""

    def __init__(self, skills: list[dict[str, Any]]) -> None:
        self._skills = skills
        self.calls = 0

    async def plan(self, *, trigger_reason: str, current_step: int, **_kwargs: Any) -> PlannerResult:
        self.calls += 1
        return PlannerResult(
            trigger_reason=trigger_reason,
            reasoning_content="Dispatching mechanical skill directly.",
            final_summary="Mechanical skill armed.",
            updated_quest=QuestState(
                chapter_id="01_pallet_town_start",
                sub_goal="Follow mechanical skill",
                updated_at_step=current_step,
            ),
            skills=list(self._skills) if self.calls == 1 else [],
            memory_notes=[{"scope": "map", "note": "Verified open corridor"}],
            usage=TokenUsageMetrics(input_tokens=500, cached_tokens=400, output_tokens=60),
            model="stub-tactical",
            rounds_used=1,
        )

    async def aclose(self) -> None:
        return None


class _CountingDecisionsClient:
    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, **_kwargs: Any) -> DecisionResult:
        self.calls += 1
        return DecisionResult(
            scene="overworld",
            action="WAIT",
            action_confidence=0.9,
            action_probabilities={"WAIT": 0.9, "A": 0.1},
        )

    async def aclose(self) -> None:
        return None


class _ObstacleMockEmulator(MockGbaEmulator):
    """Mock emulator with a single custom obstacle tile to verify live A* rerouting."""

    def __init__(self, saves_dir: Path, extra_walls: set[tuple[int, int]]) -> None:
        super().__init__(saves_dir=saves_dir)
        self.extra_walls = set(extra_walls)

    def execute_action(self, action: str, scene_hint: str = "overworld", speed_multiplier: float = 1.0) -> int:
        act = action.upper()
        if self.mode == "overworld" and act in {"UP", "DOWN", "LEFT", "RIGHT"}:
            dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[act]
            if (self.x + dx, self.y + dy) in self.extra_walls:
                self.facing = act
                self.last_action = act
                return 10
        return super().execute_action(action, scene_hint=scene_hint, speed_multiplier=speed_multiplier)


@pytest.mark.asyncio
async def test_mechanical_skill_runner_option_a_zero_decisions_calls_and_live_reroute(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        harness_nav_mode="mechanical",
        saves_dir=tmp_path / "saves",
        autosave_enabled=False,
    )
    # Place player at (7, 7), put an unmapped solid obstacle directly ahead at (7, 6), target (7, 5)
    emu = _ObstacleMockEmulator(saves_dir=settings.saves_dir, extra_walls={(7, 6)})
    emu.map_id = "pallet_town"
    emu.x, emu.y = 7, 7
    emu.facing = "UP"

    kb = WalkthroughIndex("./walkthrough/guides")
    dec_client = _CountingDecisionsClient()
    planner = _SkillEmittingPlanner(
        skills=[{"kind": "navigate_to", "dx": 0, "dy": -2, "max_steps": 12, "reason": "Reach 2 tiles north"}]
    )

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=dec_client,
        planner_client=planner,
        async_planner=False,
    )
    try:
        # Execute up to 6 mechanical steps: Step 1 bumps hidden wall (0,-1) -> learns SOLID_BLOCKED ->
        # A* immediately reroutes around obstacle -> arrives at (7,5) / local (0,-2) with ZERO Decisions calls!
        for _ in range(6):
            if (emu.x, emu.y) == (7, 5):
                break
            await loop.step_once()

        assert (emu.x, emu.y) == (7, 5)
        assert (loop.odometry.pose.x, loop.odometry.pose.y) == (0, -2)
        assert dec_client.calls == 0  # Option A smooth mechanical navigation burned ZERO Decisions calls!
        assert loop.world_memory.is_edge_blocked("area_1", 0, 0, "UP", current_step=loop.step_count) is True

        # Checkpoint persists WorldMemory, VisualOdometry & CampaignPlan cleanly
        loop.campaign_plan = CampaignPlan(
            milestone_goal="Beat Pewter Gym",
            lead_pokemon="Bulbasaur",
            target_level=14,
            updated_at_step=loop.step_count,
        )
        loop.save_checkpoint("v2_slot")
    finally:
        await loop.aclose()

    emu2 = _ObstacleMockEmulator(saves_dir=settings.saves_dir, extra_walls={(7, 6)})
    loop2 = DualBrainLoop(
        settings=settings,
        emulator=emu2,
        walkthrough=kb,
        decisions_client=_CountingDecisionsClient(),
        planner_client=planner,
    )
    try:
        loop2.load_checkpoint("v2_slot")
        assert loop2.odometry.pose.area_id == "area_1"
        assert (loop2.odometry.pose.x, loop2.odometry.pose.y) == (0, -2)
        assert loop2.world_memory.is_edge_blocked("area_1", 0, 0, "UP", current_step=loop2.step_count) is True
        assert loop2.campaign_plan.lead_pokemon == "Bulbasaur"
        assert loop2.campaign_plan.target_level == 14
    finally:
        await loop2.aclose()


class _AtomicYesNoEmulator(MockGbaEmulator):
    def __init__(self, saves_dir: Path) -> None:
        super().__init__(saves_dir=saves_dir)
        self.mode = "dialog"
        self.cursor_row = 0
        self.confirmed_row: int | None = None

    def get_frame_image(self) -> Image.Image:
        arr = np.full((160, 240, 3), 248, dtype=np.uint8)
        if self.confirmed_row is None:
            y0 = 72 if self.cursor_row == 0 else 88
            arr[y0 : y0 + 8, 176:182, :] = 16
        else:
            arr[40:120, 40:200, :] = 90
        return Image.fromarray(arr, mode="RGB")

    def execute_action(self, action: str, scene_hint: str = "overworld", speed_multiplier: float = 1.0) -> int:
        _ = (scene_hint, speed_multiplier)
        act = action.upper()
        self.last_action = act
        if self.confirmed_row is None:
            if act == "DOWN":
                self.cursor_row = min(1, self.cursor_row + 1)
            elif act == "UP":
                self.cursor_row = max(0, self.cursor_row - 1)
            elif act == "A":
                self.confirmed_row = self.cursor_row
                self.mode = "overworld"
        return 8


@pytest.mark.asyncio
async def test_atomic_press_buttons_eliminates_yes_no_ping_pong(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        harness_nav_mode="mechanical",
        saves_dir=tmp_path / "saves",
        autosave_enabled=False,
    )
    emu = _AtomicYesNoEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")
    dec_client = _CountingDecisionsClient()
    planner = _SkillEmittingPlanner(
        skills=[{"kind": "press_buttons", "buttons": ["DOWN", "A"], "reason": "Select No atomically"}]
    )

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=dec_client,
        planner_client=planner,
        async_planner=False,
    )
    try:
        r1 = await loop.step_once()
        assert r1.action == "DOWN"
        assert emu.cursor_row == 1
        assert emu.confirmed_row is None

        r2 = await loop.step_once()
        assert r2.action == "A"
        assert emu.confirmed_row == 1
        assert dec_client.calls == 0  # Clean 2-step atomic macro, zero Yes/No bounce!
    finally:
        await loop.aclose()

    # Also verify advance_dialog yields automatically after 2 VISUAL_STATIC frames (choice prompt!)
    runner = MechanicalSkillRunner()
    wm = WorldMemory()
    pf = DirectedGridPathfinder()
    wram = WramSnapshot(in_game=True, map_group=4, map_num=3, x=9, y=5)
    runner.set_skills([SkillSpec(kind="advance_dialog", max_steps=10)], map_key="4:3", scene="dialog")
    o1 = runner.next_action("dialog", wram, wm, pf, current_step=1)
    assert o1.action == "A"
    runner.notify_step_feedback("VISUAL_STATIC", "dialog", "4:3")
    o2 = runner.next_action("dialog", wram, wm, pf, current_step=2)
    assert o2.action == "A"
    runner.notify_step_feedback("VISUAL_STATIC", "dialog", "4:3")
    o3 = runner.next_action("dialog", wram, wm, pf, current_step=3)
    assert o3.status == "interrupted" and o3.reason == "dialog_choice_or_static"


def test_no_walkthrough_mode_omits_guides_and_tools_and_runtime_inject_api(tmp_path: Path) -> None:
    # 1. Plain guides dir stays at 12; mounting mechanics dir adds Gen 3 universal mechanics references!
    kb_plain = WalkthroughIndex("./walkthrough/guides")
    assert len(kb_plain.documents) == 12

    kb_full = WalkthroughIndex("./walkthrough/guides", extra_dirs=[Path("./walkthrough/mechanics")])
    assert len(kb_full.documents) == 15
    hits_cs = kb_full.search_walkthrough("宝可梦中心 地垫 小写 SELECT", top_k=2)
    assert hits_cs and "89_gba_world_and_ui_common_sense" in hits_cs[0].doc_id
    hits_split = kb_full.search_walkthrough("暗影球 物理 特殊", top_k=2)
    assert hits_split and "gen3_battle_types" in hits_split[0].doc_id
    hits_hm = kb_full.search_walkthrough("秘传机 Cut 遗忘", top_k=2)
    assert hits_hm and "party_catching" in hits_hm[0].doc_id

    # 2. enable_walkthrough=False strips search/read tools and chapter text, while keeping Universal Common Sense & Player Name
    tools_on = {t["function"]["name"] for t in get_planner_tools(enable_walkthrough=True)}
    tools_off = {t["function"]["name"] for t in get_planner_tools(enable_walkthrough=False)}
    assert "search_walkthrough" in tools_on and "navigate_to" in tools_on
    assert "search_walkthrough" not in tools_off and "read_walkthrough_section" not in tools_off
    assert "navigate_to" in tools_off and "press_buttons" in tools_off

    dec_payload = build_decisions_payload(
        model="gpt-6-luna",
        walkthrough_chapter_md="# Secret Walkthrough Hint",
        quest_state=QuestState(),
        recent_steps=[],
        wram=None,
        enable_wram_probe=False,
        image_b64="AAAA",
        enable_walkthrough=False,
        player_name="jasl",
    )
    static_dec = dec_payload["input"][0]["content"][0]["text"]
    assert "Secret Walkthrough Hint" not in static_dec
    assert "PURE EXPLORATION MODE" in static_dec
    assert "UNIVERSAL GBA COMMON SENSE & PLAYER PROFILE" in static_dec
    assert '"jasl"' in static_dec

    plan_msgs = build_planner_messages(
        walkthrough_toc="- Chapter 01",
        walkthrough_chapter_md="# Secret Walkthrough Hint",
        quest_state=QuestState(),
        recent_steps=[],
        wram=None,
        enable_wram_probe=False,
        trigger_reason="cold_start",
        image_b64="AAAA",
        enable_walkthrough=False,
        player_name="ash7",
    )
    assert "Secret Walkthrough Hint" not in plan_msgs[0]["content"]
    assert "PURE EXPLORATION MODE" in plan_msgs[0]["content"]
    assert "UNIVERSAL GBA COMMON SENSE & PLAYER PROFILE" in plan_msgs[0]["content"]
    assert '"ash7"' in plan_msgs[0]["content"]

    # 3. Studio API: runtime knowledge injection + live toggle
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        recordings_dir=tmp_path / "recordings",
        walkthrough_dir=Path("./walkthrough/guides"),
        mechanics_dir=Path("./walkthrough/mechanics"),
    )
    app = create_app(settings=settings, force_mock=True, start_paused=True, auto_run_loop=False)
    with TestClient(app) as client:
        inj = client.post(
            "/api/walkthrough/inject",
            json={
                "doc_id": "custom_emerald_note",
                "title": "Emerald Gym 1 Tip",
                "markdown": "Roxanne uses Nosepass (Rock). Use Mudkip Water Gun!",
                "persist": False,
            },
        )
        assert inj.status_code == 200
        assert inj.json()["doc_id"] == "custom_emerald_note"
        assert inj.json()["total_documents"] >= 15

        doc_get = client.get("/api/walkthrough/custom_emerald_note")
        assert doc_get.status_code == 200
        assert "Roxanne" in doc_get.json()["markdown"]

        toggle_res = client.post("/api/control/settings", json={"enable_walkthrough": False})
        assert toggle_res.status_code == 200
        assert toggle_res.json()["options"]["enable_walkthrough"] is False


def _write_fake_gba_rom(path: Path, game_code: str) -> Path:
    buf = bytearray(0x100)
    buf[0xAC:0xB0] = game_code.encode("ascii")[:4]
    path.write_bytes(bytes(buf))
    return path


class _FakeHoennMemReader:
    """Minimal GBA EWRAM/IWRAM byte store simulating Emerald (BPEE) SaveBlock1."""

    def __init__(self) -> None:
        self._mem: dict[int, bytes] = {}
        sb1 = 0x02025000
        self.write(0x03005D8C, struct.pack("<I", sb1))
        # Pos (8, 9), Map (0, 0) = Littleroot Town
        self.write(sb1, struct.pack("<hhBB", 8, 9, 0, 0) + b"\x00\x00")
        self.write(sb1 + 0x0490, struct.pack("<I", 4500))
        self.write(0x020244E9, bytes([0]))
        # Stone Badge flag 0x867 -> byte offset 0x867 >> 3 = 0x10C, bit 7
        self.write(sb1 + 0x1270 + (0x867 >> 3), bytes([1 << (0x867 & 7)]))

    def write(self, addr: int, data: bytes) -> None:
        self._mem[addr] = data

    def read_bytes(self, address: int, length: int) -> bytes | None:
        for base, blob in self._mem.items():
            if base <= address and address + length <= base + len(blob):
                off = address - base
                return blob[off : off + length]
        return b"\x00" * length


def test_game_adapters_rom_code_detection_hoenn_and_pure_vision(tmp_path: Path) -> None:
    fr_rom = _write_fake_gba_rom(tmp_path / "firered.gba", "BPRE")
    em_rom = _write_fake_gba_rom(tmp_path / "emerald.gba", "BPEE")
    unk_rom = _write_fake_gba_rom(tmp_path / "other.gba", "Z99E")

    assert detect_gba_game_code(fr_rom) == "BPRE"
    assert detect_gba_game_code(em_rom) == "BPEE"
    assert detect_gba_game_code(unk_rom) == "Z99E"

    a_fr = create_game_adapter(Settings(game_adapter="auto"), rom_path=fr_rom)
    assert isinstance(a_fr, FireRedAdapter) and a_fr.game_code == "BPRE"

    a_em = create_game_adapter(Settings(game_adapter="auto"), rom_path=em_rom)
    assert isinstance(a_em, HoennGen3Adapter) and a_em.game_code == "BPEE"
    assert a_em.badge_names[0] == "Stone"

    a_pv = create_game_adapter(Settings(game_adapter="auto"), rom_path=unk_rom)
    assert isinstance(a_pv, PureVisionAdapter) and a_pv.supports_wram is False

    # Verify HoennGen3Adapter reads synthetic Emerald WRAM cleanly
    emu = MockGbaEmulator(saves_dir=tmp_path / "saves")
    emu._mem_reader = _FakeHoennMemReader()  # type: ignore[attr-defined]
    snap = a_em.read_state(emu, enable_wram=True)
    assert snap.in_game is True
    assert snap.map_key == "0:0"
    assert (snap.x, snap.y) == (8, 9)
    assert "Stone" in snap.badges
    assert snap.money == 4500

    # Verify classify_scene distinguishes bright indoor lab floor (232,232,240) from pure-white GBA dialog box (248,248,248)
    in_game_snap = WramSnapshot(in_game=True, map_group=4, map_num=3, x=6, y=5)
    lab_floor_frame = np.full((160, 240, 3), [232, 232, 240], dtype=np.uint8)
    assert a_fr.classify_scene(lab_floor_frame, in_game_snap) == "overworld"

    dialog_frame = lab_floor_frame.copy()
    dialog_frame[114:156, 12:228, :] = [248, 248, 248]
    assert a_fr.classify_scene(dialog_frame, in_game_snap) == "dialog"


@pytest.mark.asyncio
async def test_tactical_escalation_triggers_strategic_director_campaign_plan(tmp_path: Path) -> None:
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]

        # Strategic Director call
        if "STRATEGIC DIRECTOR RULES" in sys_prompt:
            if not any(m["role"] == "tool" for m in body["messages"]):
                return httpx.Response(
                    200,
                    json={
                        "id": "dir-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "deepseek-flash",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning_content": "Party is underleveled; need Lv.14 grass lead.",
                                    "tool_calls": [
                                        {
                                            "id": "call_camp_1",
                                            "type": "function",
                                            "function": {
                                                "name": "update_campaign_plan",
                                                "arguments": json.dumps(
                                                    {
                                                        "milestone_goal": "Train to Lv.14 before challenging Gym 1",
                                                        "lead_pokemon": "Bulbasaur",
                                                        "target_level": 14,
                                                        "catch_targets": ["Nidoran", "Pidgey"],
                                                        "resource_notes": "Buy 5 Potions & 3 Antidotes",
                                                        "current_directive": "Grind wild battles in nearby grass until Lv.14",
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "dir-2",
                    "object": "chat.completion",
                    "created": 2,
                    "model": "deepseek-flash",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Campaign updated."}}],
                },
            )

        # Tactical Agent call: emits navigate_to + record_memory_note + escalate_to_director + update_quest_state
        if not any(m["role"] == "tool" for m in body["messages"]):
            return httpx.Response(
                200,
                json={
                    "id": "tac-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Queueing navigation and escalating underleveled party to Director.",
                                "tool_calls": [
                                    {
                                        "id": "t1",
                                        "type": "function",
                                        "function": {
                                            "name": "navigate_to",
                                            "arguments": json.dumps({"dx": 0, "dy": -1}),
                                        },
                                    },
                                    {
                                        "id": "t2",
                                        "type": "function",
                                        "function": {
                                            "name": "record_memory_note",
                                            "arguments": json.dumps({"note": "North grass good for training", "scope": "map"}),
                                        },
                                    },
                                    {
                                        "id": "t3",
                                        "type": "function",
                                        "function": {
                                            "name": "escalate_to_director",
                                            "arguments": json.dumps({"reason": "party_underleveled_for_gym"}),
                                        },
                                    },
                                    {
                                        "id": "t4",
                                        "type": "function",
                                        "function": {
                                            "name": "update_quest_state",
                                            "arguments": json.dumps(
                                                {
                                                    "chapter_id": "01_pallet_town_start",
                                                    "main_objective": "Train party",
                                                    "sub_goal": "Walk north to training grass",
                                                    "route_hints": ["Follow A* north"],
                                                    "hazards": ["Watch HP"],
                                                }
                                            ),
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "tac-2",
                "object": "chat.completion",
                "created": 2,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Skills armed."}}],
            },
        )

    settings = Settings(
        planner_base_url="http://127.0.0.1:8002",
        planner_api_key="",
        planner_model="deepseek-flash",
        harness_nav_mode="mechanical",
        saves_dir=tmp_path / "saves",
        autosave_enabled=False,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    emu.map_id = "pallet_town"
    emu.x, emu.y = 7, 6
    kb = WalkthroughIndex("./walkthrough/guides", extra_dirs=[Path("./walkthrough/mechanics")])
    planner = PlannerClient(settings, transport=httpx.MockTransport(handler))
    dec_client = _CountingDecisionsClient()

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=dec_client,
        planner_client=planner,
        async_planner=False,
    )
    try:
        rec = await loop.step_once()
        # Tactical Agent queued navigate_to(dx=0, dy=-1), recorded memory note, and spawned Strategic Director!
        assert rec.action == "UP"
        assert (emu.x, emu.y) == (7, 5)
        assert dec_client.calls == 0
        assert any("North grass good for training" in n for n in loop.world_memory.get_notes_for_prompt("area_1"))

        # Wait briefly for async Strategic Director task to finish updating CampaignPlan
        if loop._bg_director_task is not None:
            await asyncio.wait_for(loop._bg_director_task, timeout=2.0)

        assert loop.campaign_plan.target_level == 14
        assert loop.campaign_plan.lead_pokemon == "Bulbasaur"
        assert "Lv.14" in loop.campaign_plan.milestone_goal
    finally:
        await loop.aclose()


def test_player_name_env_and_25_step_keyboard_macro_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Default PLAYER_NAME is "jasl"; env overrides & clamps cleanly to GBA 7-char max
    monkeypatch.delenv("PLAYER_NAME", raising=False)
    assert load_settings(env_file=None).player_name == "jasl"

    monkeypatch.setenv("PLAYER_NAME", "jasl")
    assert load_settings(env_file=None).player_name == "jasl"

    monkeypatch.setenv("PLAYER_NAME", "VeryLongTrainerName")
    assert load_settings(env_file=None).player_name == "VeryLon"

    # 2. Full 25-button "jasl" naming keyboard sequence is NOT truncated at 12 buttons
    jasl_buttons = [
        "SELECT",
        "DOWN", "RIGHT", "RIGHT", "RIGHT", "A",
        "UP", "LEFT", "LEFT", "LEFT", "A",
        "DOWN", "DOWN", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "A",
        "UP", "LEFT", "A",
        "START", "A",
    ]
    assert len(jasl_buttons) == 25

    kb = WalkthroughIndex("./walkthrough/guides")
    client = PlannerClient(Settings(planner_base_url="http://127.0.0.1:8002", planner_api_key=""))
    _, _, _, skill_dict, _, _ = client._dispatch_tool(
        fn_name="press_buttons",
        args={"buttons": jasl_buttons, "reason": "Spell jasl on naming keyboard"},
        walkthrough=kb,
        current_quest=QuestState(),
        current_step=1,
    )
    assert skill_dict is not None
    assert skill_dict["buttons"] == jasl_buttons

    runner = MechanicalSkillRunner()
    runner.set_skills([SkillSpec.model_validate(skill_dict)], map_key="", scene="cutscene_or_title")
    emitted: list[str] = []
    wm = WorldMemory()
    pf = DirectedGridPathfinder()
    wram = WramSnapshot(in_game=False)
    for step_idx in range(30):
        out = runner.next_action("cutscene_or_title", wram, wm, pf, current_step=step_idx)
        if out.status == "running" and out.action is not None:
            emitted.append(out.action)
        else:
            assert out.status == "completed"
            break
    assert emitted == jasl_buttons

    # 3. StuckDetector catches 3 consecutive START presses in cutscene_or_title even when sprite animates (changing dHash)
    det = StuckDetector(threshold=4)
    triggered_reason = ""
    for i in range(3):
        stuck, reason = det.record(
            action="START",
            scene="cutscene_or_title",
            frame_dhash=f"animated_sprite_hash_{i}",
            wram=None,
            enable_wram_probe=False,
        )
        if stuck:
            triggered_reason = reason
    assert "stuck_ui_repeated_start" in triggered_reason


def test_pure_screen_visual_odometry_and_choice_box_detection(tmp_path: Path) -> None:
    wm = WorldMemory()
    odo = VisualOdometry()

    # 1. Real 16px shift (MOVED), 0px wall collision (BLOCKED), 32px jump (JUMPED), and bidirectional WARP
    emu = MockGbaEmulator(saves_dir=tmp_path / "saves")
    emu.map_id = "pallet_town"
    emu.x, emu.y = 7, 3
    emu.facing = "UP"

    odo.ensure_initialized("overworld", wm)
    assert odo.pose.area_id == "area_1"
    assert (odo.pose.x, odo.pose.y) == (0, 0)

    # 16px shift north -> MOVED to (0, -1)
    f0 = emu.get_frame_rgb()
    emu.execute_action("UP")
    f1 = emu.get_frame_rgb()
    out1, p1 = odo.observe_step(
        pre_rgb=f0, post_rgb=f1, pre_scene="overworld", post_scene="overworld",
        action="UP", world=wm, step=1,
    )
    assert out1 == "MOVED"
    assert (p1.area_id, p1.x, p1.y) == ("area_1", 0, -1)

    # 0px identical background -> BLOCKED & recorded in WorldMemory
    out_blk, p_blk = odo.observe_step(
        pre_rgb=f1, post_rgb=f1.copy(), pre_scene="overworld", post_scene="overworld",
        action="LEFT", world=wm, step=2,
    )
    assert out_blk == "BLOCKED"
    assert (p_blk.x, p_blk.y) == (0, -1)
    assert wm.is_edge_blocked("area_1", 0, -1, "LEFT", current_step=2) is True

    # 32px shift south (synthetic 2-tile ledge jump) -> JUMPED from (0, -1) to (0, 1)
    emu.x, emu.y = 7, 4  # 2 tiles south of (7, 2)
    f_jump = emu.get_frame_rgb()
    out_jmp, p_jmp = odo.observe_step(
        pre_rgb=f1, post_rgb=f_jump, pre_scene="overworld", post_scene="overworld",
        action="DOWN", world=wm, step=3,
    )
    assert out_jmp == "JUMPED"
    assert (p_jmp.x, p_jmp.y) == (0, 1)
    assert wm.get_jump_landing("area_1", 0, -1, "DOWN") == (0, 1)

    # WARP into new area -> allocates area_2@(0, 0), and stepping back out arrival doorway restores area_1!
    emu.map_id = "route_1"
    emu.x, emu.y = 7, 8
    f_r1 = emu.get_frame_rgb()
    out_w1, p_w1 = odo.observe_step(
        pre_rgb=f_jump, post_rgb=f_r1, pre_scene="overworld", post_scene="overworld",
        action="UP", world=wm, step=4, saw_fade=True,
    )
    assert out_w1 == "WARPED"
    assert (p_w1.area_id, p_w1.x, p_w1.y) == ("area_2", 0, 0)
    assert wm.is_warp_edge("area_1", 0, 1, "UP") is True
    assert wm.is_warp_tile("area_2", 0, 0) is True

    # Stepping back DOWN out of arrival doorway (0, 0) on area_2 restores area_1@(0, 1)!
    out_w2, p_w2 = odo.observe_step(
        pre_rgb=f_r1, post_rgb=f_jump, pre_scene="overworld", post_scene="overworld",
        action="DOWN", world=wm, step=5, saw_fade=True,
    )
    assert out_w2 == "WARPED"
    assert (p_w2.area_id, p_w2.x, p_w2.y) == ("area_1", 0, 1)

    # 2. Pure-pixel choice box detection above an open bottom dialog box
    plain_dialog = np.full((160, 240, 3), [72, 118, 86], dtype=np.uint8)
    plain_dialog[114:156, 10:230, :] = [248, 248, 248]
    assert detect_choice_box_with_dialog(plain_dialog) is False

    # Add a bordered white Yes/No popup box on the upper-right with dark border & text
    choice_dialog = plain_dialog.copy()
    choice_dialog[62:102, 168:228, :] = [48, 56, 72]  # Dark outer border
    choice_dialog[65:99, 171:225, :] = [250, 250, 250]  # Pure-white interior
    choice_dialog[72:78, 178:184, :] = [32, 32, 40]  # Selection cursor triangle
    assert detect_choice_box_with_dialog(choice_dialog) is True

    # Bright indoor lab floor (232,232,240) without white dialog box -> False
    lab_floor = np.full((160, 240, 3), [232, 232, 240], dtype=np.uint8)
    assert detect_choice_box_with_dialog(lab_floor) is False


class _IronLawChoiceEmulator(_ObstacleMockEmulator):
    """Obstacle + visual Yes/No choice dialog emulator for strict Zero-WRAM Iron Law testing."""

    def __init__(self, saves_dir: Path, extra_walls: set[tuple[int, int]]) -> None:
        super().__init__(saves_dir=saves_dir, extra_walls=extra_walls)
        self.choice_open: bool = False
        self.cursor_row: int = 0
        self.confirmed_row: int | None = None

    def get_frame_rgb(self) -> np.ndarray:
        if self.mode == "dialog" and self.choice_open:
            arr = np.full((160, 240, 3), [68, 112, 82], dtype=np.uint8)
            # Bottom white dialog box
            arr[114:156, 10:230, :] = [248, 248, 248]
            arr[124:132, 24:140, :] = [40, 44, 52]
            # Upper-right bordered white Yes/No choice popup
            arr[62:102, 168:228, :] = [44, 52, 72]
            arr[65:99, 171:225, :] = [250, 250, 250]
            y0 = 72 if self.cursor_row == 0 else 86
            arr[y0 : y0 + 6, 176:182, :] = [24, 24, 32]
            return arr
        return super().get_frame_rgb()

    def execute_action(self, action: str, scene_hint: str = "overworld", speed_multiplier: float = 1.0) -> int:
        act = action.upper()
        if self.mode == "dialog" and self.choice_open:
            self.last_action = act
            if act == "DOWN":
                self.cursor_row = min(1, self.cursor_row + 1)
            elif act == "UP":
                self.cursor_row = max(0, self.cursor_row - 1)
            elif act == "A":
                self.confirmed_row = self.cursor_row
                self.choice_open = False
                self.mode = "overworld"
            return 10
        return super().execute_action(action, scene_hint=scene_hint, speed_multiplier=speed_multiplier)


@pytest.mark.asyncio
async def test_iron_law_ai_and_harness_never_read_wram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces the Iron Law: AI & Harness perceive ONLY 240x160 pixels and output ONLY GBA buttons (0 WRAM reads)."""
    from ai.decisions_client import MockDecisionsClient

    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        harness_nav_mode="mechanical",
        saves_dir=tmp_path / "saves",
        recordings_dir=tmp_path / "recordings",
        autosave_enabled=True,
        autosave_on_badge=False,
        spectator_wram_hud=False,
        enable_wram_probe=False,
    )
    emu = _IronLawChoiceEmulator(saves_dir=settings.saves_dir, extra_walls={(7, 6)})
    emu.map_id = "pallet_town"
    emu.x, emu.y = 7, 7
    emu.facing = "UP"

    # Hard-forbid ANY WRAM read on the emulator — any violation crashes the test immediately!
    def _forbid_wram() -> WramSnapshot:
        raise RuntimeError("IRON LAW VIOLATION: AI or Harness attempted to read emulator WRAM!")

    monkeypatch.setattr(emu, "read_wram_snapshot", _forbid_wram)

    class _IronLawAuditPlanner:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def plan(
            self,
            *,
            trigger_reason: str,
            wram: WramSnapshot | None,
            enable_wram_probe: bool,
            current_step: int,
            extra_context: str = "",
            **_kwargs: Any,
        ) -> PlannerResult:
            assert wram is None
            assert enable_wram_probe is False
            self.calls.append(trigger_reason)
            skills: list[dict[str, Any]] = []
            if trigger_reason == "cold_start":
                # Screen-relative dx=0, dy=-2 walks around unmapped obstacle at (7, 6) to (7, 5)
                skills = [{"kind": "navigate_to", "dx": 0, "dy": -2, "max_steps": 12, "reason": "Go north 2 tiles"}]
            elif "choice_box_detected" in trigger_reason:
                # Visually detected choice box halted advance_dialog -> pick row 1 ("No") atomically!
                skills = [{"kind": "press_buttons", "buttons": ["DOWN", "A"], "reason": "Choose row 1"}]
            return PlannerResult(
                trigger_reason=trigger_reason,
                reasoning_content=f"Pure-screen plan for {trigger_reason}",
                final_summary="Screen-only tactical plan.",
                updated_quest=QuestState(
                    chapter_id="01_pallet_town_start",
                    sub_goal=f"Handle {trigger_reason}",
                    updated_at_step=current_step,
                ),
                skills=skills,
                usage=TokenUsageMetrics(input_tokens=600, cached_tokens=500, output_tokens=60),
                model="iron-law-planner",
                rounds_used=1,
            )

        async def aclose(self) -> None:
            return None

    class _IronLawAuditDecisions(MockDecisionsClient):
        def __init__(self, cfg: Settings) -> None:
            super().__init__(cfg)
            self.audited_calls = 0

        async def decide(self, **kwargs: Any) -> DecisionResult:
            assert kwargs.get("wram") is None
            assert kwargs.get("enable_wram_probe") is False
            self.audited_calls += 1
            res = await super().decide(**kwargs)
            assert self.last_payload is not None
            tail_txt = self.last_payload["input"][1]["content"][0]["text"]
            assert "SCREEN-ONLY + CONTROLLER-ONLY MODE" in tail_txt
            assert "MapGroup" not in tail_txt and "Badges:" not in tail_txt
            return res

    kb = WalkthroughIndex("./walkthrough/guides", extra_dirs=[Path("./walkthrough/mechanics")])
    planner = _IronLawAuditPlanner()
    decisions = _IronLawAuditDecisions(settings)
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=decisions,
        planner_client=planner,
        async_planner=False,
    )

    try:
        # 1. Pure-screen navigate_to(dx=0, dy=-2) hits obstacle -> visual odometry BLOCKED -> A* reroutes -> arrives!
        for _ in range(6):
            if (emu.x, emu.y) == (7, 5):
                break
            await loop.step_once()
        assert (emu.x, emu.y) == (7, 5)
        assert (loop.odometry.pose.x, loop.odometry.pose.y) == (0, -2)
        assert decisions.audited_calls == 0

        # 2. Pure-pixel choice-box interruption: arm advance_dialog on a Yes/No popup ->
        # MUST halt BEFORE pressing A, wake planner with choice_box_detected, and execute DOWN + A!
        emu.mode = "dialog"
        emu.choice_open = True
        emu.cursor_row = 0
        emu.confirmed_row = None
        loop.skill_runner.set_skills(
            [SkillSpec(kind="advance_dialog", max_steps=10)],
            map_key=loop.odometry.pose.area_id,
            scene="dialog",
            current_pos=(loop.odometry.pose.x, loop.odometry.pose.y),
        )
        r_down = await loop.step_once()
        assert "choice_box_detected" in r_down.planner_reason
        assert r_down.action == "DOWN"
        assert emu.confirmed_row is None  # advance_dialog did NOT accidentally confirm row 0 ("Yes")!

        r_confirm = await loop.step_once()
        assert r_confirm.action == "A"
        assert emu.confirmed_row == 1  # Confirmed row 1 ("No") atomically!
        assert emu.mode == "overworld"

        # 3. System 1 pure-screen forward pass + manual_action + save/load + Studio payload with ZERO WRAM reads
        await loop.step_once()
        assert decisions.audited_calls >= 1

        payload = loop.build_studio_payload()
        assert payload["iron_law_screen_only"] is True
        assert payload["options"]["enable_wram_probe"] is False
        assert payload["visual_pose"]["in_overworld"] is True
        assert payload["wram"]["source"] == "vision_only"

        await loop.manual_action("LEFT")
        loop.save_checkpoint("iron_law_slot")
        loop.load_checkpoint("iron_law_slot")
    finally:
        await loop.aclose()


class _SyntheticNamingKeyboardEmulator(MockGbaEmulator):
    """Pure-screen 240x160 GBA 3-page toroidal naming keyboard simulator for testing `enter_text`."""

    ROW_YS = (87.5, 103.5, 119.5, 135.5)
    COL_XS_ALPHA = (37.5, 49.5, 61.5, 93.5, 105.5, 117.5, 129.5, 160.5)
    COL_XS_DIGITS = (37.5, 59.5, 81.5, 103.5, 125.5, 147.5)
    PAGES = ("upper", "lower", "digits")

    def __init__(self, saves_dir: Path, initial_typed: str = "", page_idx: int = 0, on_ok: bool = False) -> None:
        super().__init__(saves_dir=saves_dir)
        self.mode = "cutscene_or_title"
        self.on_naming = True
        self.page_idx = page_idx
        self.row = 3 if on_ok else 0
        self.col = 8 if on_ok else 0  # 8 = right panel (alpha), 6 = right panel (digits)
        self.typed = initial_typed
        self.submitted_name: str | None = None

    def _num_cols(self) -> int:
        return 7 if self.PAGES[self.page_idx] == "digits" else 9  # includes right_panel col

    def get_frame_rgb(self) -> np.ndarray:
        if not self.on_naming:
            # Confirmation screen: uniform spotlight background + bottom white dialog box
            arr = np.full((160, 240, 3), [231, 243, 239], dtype=np.uint8)
            arr[114:156, 10:230, :] = [248, 248, 248]
            return arr

        arr = np.full((160, 240, 3), [248, 244, 214], dtype=np.uint8)
        # Solid blue top header bar
        arr[0:16, :, :] = [30, 130, 195]
        # Upper-middle white name entry card
        arr[22:76, 36:204, :] = [252, 252, 252]
        # Draw dark glyph pixels above underscores when characters are typed
        if self.typed:
            w_px = min(60, len(self.typed) * 8)
            arr[52:60, 98 : 98 + w_px, :] = [48, 48, 56]
        # Lower keyboard background tinted by page
        page = self.PAGES[self.page_idx]
        bg = {"upper": [123, 170, 198], "lower": [214, 154, 115], "digits": [148, 186, 107]}[page]
        arr[80:154, 18:176, :] = bg
        # Render blink-invariant cursor bracket top/bottom bars when on character grid
        cols = self.COL_XS_DIGITS if page == "digits" else self.COL_XS_ALPHA
        if 0 <= self.col < len(cols):
            cy = self.ROW_YS[self.row]
            cx = cols[self.col]
            arr[int(cy - 7), int(cx - 4) : int(cx + 5), :] = [248, 120, 112]
            arr[int(cy + 8), int(cx - 4) : int(cx + 5), :] = [248, 120, 112]
        return arr

    def execute_action(self, action: str, scene_hint: str = "cutscene_or_title", speed_multiplier: float = 1.0) -> int:
        _ = (scene_hint, speed_multiplier)
        act = action.upper()
        self.last_action = act
        if not self.on_naming:
            return 8
        page = self.PAGES[self.page_idx]
        ncols = self._num_cols()
        if act == "SELECT":
            self.page_idx = (self.page_idx + 1) % 3
            self.col = min(self.col, self._num_cols() - 1)
        elif act == "B":
            if self.typed:
                self.typed = self.typed[:-1]
        elif act == "START":
            self.row = 3
            self.col = ncols - 1  # Jump to OK on right_panel
        elif act == "UP":
            self.row = (self.row - 1) % 4
        elif act == "DOWN":
            self.row = (self.row + 1) % 4
        elif act == "LEFT":
            self.col = (self.col - 1) % ncols
        elif act == "RIGHT":
            self.col = (self.col + 1) % ncols
        elif act == "A":
            if self.col == ncols - 1:
                self.submitted_name = self.typed or "RED"
                self.on_naming = False
                self.mode = "dialog"
            else:
                # Reverse lookup char at (page, row, col)
                for ch, spec in (
                    (c, lookup_gba_keyboard_char(c))
                    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,-!?/"
                ):
                    if spec == (page, self.row, self.col):
                        if len(self.typed) < 7:
                            self.typed += ch
                        break
        return 8


@pytest.mark.asyncio
async def test_pure_screen_naming_scene_classify_enter_text_wait_guard_and_skill_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = PureVisionAdapter()

    # 1. Scene classification: naming screen, intro spotlight, dark fade, battle send-out vs indoor floor
    kb_emu = _SyntheticNamingKeyboardEmulator(
        saves_dir=tmp_path / "saves",
        initial_typed="w",
        page_idx=1,
        on_ok=True,
    )
    kb_frame = kb_emu.get_frame_rgb()
    assert adapter.classify_scene(kb_frame, None) == "title"
    assert detect_text_entry_screen(kb_frame) is True
    obs = inspect_text_entry_keyboard(kb_frame)
    assert obs is not None and obs.page == "lower" and obs.cursor == "right_panel" and obs.has_typed_chars is True

    spotlight_frame = np.full((160, 240, 3), [231, 243, 239], dtype=np.uint8)
    spotlight_frame[90:150, :, :] = [68, 132, 128]
    assert adapter.classify_scene(spotlight_frame, None) == "title"

    dark_fade = np.full((160, 240, 3), [18, 18, 18], dtype=np.uint8)
    assert adapter.classify_scene(dark_fade, None) == "title"

    battle_sendout = np.full((160, 240, 3), [240, 240, 240], dtype=np.uint8)
    battle_sendout[114:156, 8:232, :] = [48, 82, 104]
    assert adapter.classify_scene(battle_sendout, None) == "battle"

    lab_floor = np.full((160, 240, 3), [232, 232, 240], dtype=np.uint8)
    assert adapter.classify_scene(lab_floor, None) == "overworld"

    # 2. Closed-loop `enter_text("jasl")` via DualBrainLoop with ZERO WRAM reads (recovering from stray "w" + OK!)
    def _forbid_wram() -> WramSnapshot:
        raise RuntimeError("IRON LAW VIOLATION")

    monkeypatch.setattr(kb_emu, "read_wram_snapshot", _forbid_wram)

    class _EnterTextPlanner:
        def __init__(self) -> None:
            self.triggers: list[str] = []

        async def plan(self, *, trigger_reason: str, current_step: int, extra_context: str = "", **_kwargs: Any) -> PlannerResult:
            self.triggers.append(trigger_reason)
            assert "Text-Entry Naming Keyboard Active" in extra_context
            return PlannerResult(
                trigger_reason=trigger_reason,
                reasoning_content="Entering configured player name via closed-loop enter_text.",
                final_summary="enter_text armed.",
                updated_quest=QuestState(sub_goal="Finish naming as jasl", updated_at_step=current_step),
                skills=[{"kind": "enter_text", "text": "jasl", "clear_existing": True, "submit": True}],
                usage=TokenUsageMetrics(input_tokens=400, cached_tokens=300, output_tokens=40),
                model="stub-naming-planner",
                rounds_used=1,
            )

        async def aclose(self) -> None:
            return None

    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        harness_nav_mode="mechanical",
        saves_dir=tmp_path / "saves",
        autosave_enabled=False,
        spectator_wram_hud=False,
        enable_wram_probe=False,
    )
    kb = WalkthroughIndex("./walkthrough/guides", extra_dirs=[Path("./walkthrough/mechanics")])
    planner = _EnterTextPlanner()
    dec = _CountingDecisionsClient()
    loop = DualBrainLoop(
        settings=settings,
        emulator=kb_emu,
        walkthrough=kb,
        decisions_client=dec,
        planner_client=planner,
        async_planner=False,
    )
    loop.has_planned_once = True  # Test direct `text_entry_screen_opened` pre-trigger!
    try:
        for _ in range(45):
            if not kb_emu.on_naming:
                break
            await loop.step_once()
        assert planner.triggers == ["text_entry_screen_opened"]
        assert kb_emu.on_naming is False
        assert kb_emu.submitted_name == "jasl"
        assert dec.calls == 0  # Pure closed-loop mechanical skill burned 0 System 1 calls!
    finally:
        await loop.aclose()

    # 3. StuckDetector wakes System 2 after 3 consecutive WAIT steps
    det = StuckDetector(threshold=4)
    wait_reason = ""
    for i in range(3):
        stuck, reason = det.record(
            action="WAIT",
            scene="cutscene_or_title",
            frame_dhash=f"blink_{i}",
        )
        if stuck:
            wait_reason = reason
    assert "stuck_repeated_wait" in wait_reason

    # 4. PlannerClient same-turn skill deduplication prevents blind stacking
    skills_bag: list[dict[str, Any]] = []
    PlannerClient._merge_skill(skills_bag, {"kind": "press_buttons", "buttons": ["LEFT", "LEFT"]})
    PlannerClient._merge_skill(skills_bag, {"kind": "enter_text", "text": "jasl"})
    PlannerClient._merge_skill(skills_bag, {"kind": "advance_dialog", "max_steps": 8})
    assert skills_bag == [{"kind": "enter_text", "text": "jasl"}]

    nav_bag: list[dict[str, Any]] = []
    PlannerClient._merge_skill(nav_bag, {"kind": "navigate_to", "dx": 1, "dy": 0})
    PlannerClient._merge_skill(nav_bag, {"kind": "navigate_to", "dx": 2, "dy": -1})
    PlannerClient._merge_skill(nav_bag, {"kind": "press_buttons", "buttons": ["UP", "A"]})
    assert len(nav_bag) == 2
    assert nav_bag[0]["dx"] == 2 and nav_bag[1]["kind"] == "press_buttons"



