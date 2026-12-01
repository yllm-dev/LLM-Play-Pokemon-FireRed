from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path

import pytest

from ai.decisions_client import MockDecisionsClient
from ai.loop import DualBrainLoop, StuckDetector, compute_call_cost_usd
from ai.models import DecisionResult, PlannerResult, QuestState, StepRecord, TokenUsageMetrics
from ai.planner_client import MockPlannerClient
from ai.prompts import build_decisions_payload
from config import Settings
from emulator.base import WramSnapshot
from emulator.mock_backend import MockGbaEmulator
from walkthrough.index import WalkthroughIndex


def test_walkthrough_bilingual_search_read_and_live_edit(tmp_path: Path) -> None:
    guides_copy = tmp_path / "guides"
    shutil.copytree("./walkthrough/guides", guides_copy)

    kb = WalkthroughIndex(guides_copy)
    assert len(kb.documents) == 12

    hits_naming = kb.search_walkthrough("你的名字 START OK", top_k=2)
    assert hits_naming and "01_pallet_town" in hits_naming[0].doc_id

    # Chapter 01 walkthrough must stay human-level without hardcoded `(x, y)` tile coordinate scripts
    ch1_md = kb.get_document_markdown("01_pallet_town_start")
    assert not re.search(r"\(\d+,\s*\d+\)", ch1_md)

    hits_zh = kb.search_walkthrough("常磐森林 路线", top_k=2)
    assert hits_zh and "viridian_forest" in hits_zh[0].doc_id

    hits_silph = kb.search_walkthrough("西尔佛公司 钥匙卡 乘龙", top_k=2)
    assert hits_silph and "silph_co" in hits_silph[0].doc_id

    hits_safari = kb.search_walkthrough("狩猎地带 冲浪 金假牙", top_k=2)
    assert hits_safari and "fuchsia_koga" in hits_safari[0].doc_id

    hits_e4 = kb.search_walkthrough("四天王 科拿 渡 冠军之路", top_k=2)
    assert hits_e4 and "elite_four" in hits_e4[0].doc_id

    hits_en = kb.search_walkthrough("Brock Onix Rock Tomb", top_k=2)
    assert hits_en and "brock" in hits_en[0].doc_id

    sec_text = kb.read_walkthrough_section(hits_en[0].section_id)
    assert "Onix" in sec_text or "大岩蛇" in sec_text

    # Live edit persists and re-indexes
    kb.save_document_markdown("04_pewter_city_brock_gym", "# Custom Brock Note\nUse Surf or Vine Whip!\n")
    hits_new = kb.search_walkthrough("Custom Brock Note", top_k=1)
    assert hits_new and hits_new[0].doc_id == "04_pewter_city_brock_gym"


def test_prefix_cache_static_prefix_byte_invariance() -> None:
    quest = QuestState()
    chapter_md = "# Chapter 01\nStatic walkthrough rules..."

    p1 = build_decisions_payload(
        model="gpt-6-luna",
        walkthrough_chapter_md=chapter_md,
        quest_state=quest,
        recent_steps=[StepRecord(step=1, action="UP", confidence=0.9)],
        wram=WramSnapshot(in_game=True, map_name="Pallet Town", x=7, y=6),
        enable_wram_probe=True,
        image_b64="FRAME_1_BASE64",
    )
    p2 = build_decisions_payload(
        model="gpt-6-luna",
        walkthrough_chapter_md=chapter_md,
        quest_state=quest,
        recent_steps=[
            StepRecord(step=1, action="UP", confidence=0.9),
            StepRecord(step=2, action="UP", confidence=0.88),
        ],
        wram=WramSnapshot(in_game=True, map_name="Pallet Town", x=7, y=5),
        enable_wram_probe=True,
        image_b64="FRAME_2_BASE64",
    )

    # Static developer prefix MUST be byte-for-byte identical across steps for >90% KV cache hit!
    assert p1["input"][0]["content"][0]["text"] == p2["input"][0]["content"][0]["text"]
    # Dynamic user tail MUST reflect updated step history and frame
    assert p1["input"][1]["content"][0]["text"] != p2["input"][1]["content"][0]["text"]
    assert p1["input"][1]["content"][1]["image_url"] != p2["input"][1]["content"][1]["image_url"]


def test_stuck_detector_wram_and_pure_vision() -> None:
    # 1. WRAM wall-bump streak
    det = StuckDetector(threshold=4)
    wram = WramSnapshot(in_game=True, map_group=3, map_num=0, map_name="Pallet Town", x=7, y=8)
    triggered = False
    for i in range(5):
        stuck, reason = det.record(
            action="DOWN",
            scene="overworld",
            frame_dhash=f"hash_{i}",
            wram=wram,
            enable_wram_probe=True,
        )
        if stuck:
            triggered = True
            assert "wall_collision" in reason
            break
    assert triggered

    # 2. Pure-Vision oscillation A <-> B without WRAM
    det_pv = StuckDetector(threshold=4)
    osc_triggered = False
    for i in range(6):
        stuck, reason = det_pv.record(
            action="LEFT" if i % 2 == 0 else "RIGHT",
            scene="overworld",
            frame_dhash="aaaaaaaaaaaaaaaa" if i % 2 == 0 else "bbbbbbbbbbbbbbbb",
            wram=None,
            enable_wram_probe=False,
        )
        if stuck:
            osc_triggered = True
            assert "visual_oscillation" in reason
            break
    assert osc_triggered


class _ScriptedDecisionsClient:
    def __init__(self, script: list[DecisionResult]) -> None:
        self._script = list(script)
        self.calls = 0

    async def decide(self, **_kwargs) -> DecisionResult:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return self._script[idx]

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_dual_brain_loop_wakeup_triggers(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        recordings_dir=tmp_path / "recordings",
        confidence_threshold=0.35,
        needs_planner_threshold=0.60,
        stuck_steps_threshold=4,
        planner_cooldown_steps=0,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")

    script = [
        # Step 1 (after cold start planner): high confidence -> no post wakeup
        DecisionResult(scene="overworld", action="UP", action_confidence=0.90, needs_planner_prob=0.10, action_probabilities={"UP": 0.9}, usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920)),
        # Step 2: low confidence (< 0.35) -> triggers System 2 wakeup & re-decide!
        DecisionResult(scene="overworld", action="UP", action_confidence=0.22, needs_planner_prob=0.15, action_probabilities={"UP": 0.22}, usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920)),
        DecisionResult(scene="overworld", action="UP", action_confidence=0.88, needs_planner_prob=0.10, action_probabilities={"UP": 0.88}, usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920)),
        # Step 3: high needs_planner (> 0.60) -> triggers System 2 wakeup!
        DecisionResult(scene="overworld", action="UP", action_confidence=0.75, needs_planner_prob=0.78, action_probabilities={"UP": 0.75}, usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920)),
        DecisionResult(scene="overworld", action="UP", action_confidence=0.85, needs_planner_prob=0.10, action_probabilities={"UP": 0.85}, usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920)),
    ]

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=_ScriptedDecisionsClient(script),
        planner_client=MockPlannerClient(settings),
    )

    try:
        r1 = await loop.step_once()
        assert r1.planner_triggered and r1.planner_reason == "cold_start"

        r2 = await loop.step_once()
        assert r2.planner_triggered and "low_confidence" in r2.planner_reason

        r3 = await loop.step_once()
        assert r3.planner_triggered and "needs_planner" in r3.planner_reason

        assert loop.telemetry.sys2_wakeups == 3
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_mock_dual_brain_prefix_cache_exceeds_ninety_percent(tmp_path: Path) -> None:
    settings = Settings(ai_mode="mock", emulator_backend="mock", saves_dir=tmp_path / "saves")
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=MockDecisionsClient(settings),
        planner_client=MockPlannerClient(settings),
    )
    try:
        for _ in range(4):
            await loop.step_once()
        # After step 1 warms the prefix cache, subsequent System 1 steps hit >90% prefix cache
        assert loop.telemetry.current_cache_hit_rate > 90.0
        assert loop.telemetry.total_steps == 4
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_autosave_rotation_badge_milestone_exit_save_and_restore(tmp_path: Path) -> None:
    saves_dir = tmp_path / "saves"
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=saves_dir,
        autosave_enabled=True,
        autosave_interval_steps=2,
        autosave_on_badge=True,
    )
    emu = MockGbaEmulator(saves_dir=saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=MockDecisionsClient(settings),
        planner_client=MockPlannerClient(settings),
    )

    try:
        # Steps 1..2 -> triggers periodic autosave_latest at step 2
        await loop.step_once()
        await loop.step_once()
        assert (saves_dir / "autosave_latest.state").is_file()
        assert not (saves_dir / "autosave_prev.state").is_file()
        assert loop.telemetry.last_autosave_slot == "autosave_latest"
        assert loop.telemetry.last_autosave_step == 2

        # Steps 3..4 -> triggers second periodic save, rotating previous latest into autosave_prev!
        await loop.step_once()
        await loop.step_once()
        assert (saves_dir / "autosave_prev.state").is_file()
        prev_meta = emu.read_slot_meta("autosave_prev")
        latest_meta = emu.read_slot_meta("autosave_latest")
        assert prev_meta is not None and prev_meta.step == 2
        assert latest_meta is not None and latest_meta.step == 4
        assert latest_meta.ai_context is not None
        assert latest_meta.ai_context["step_count"] == 4

        # Simulate earning the Boulder Badge in Pewter Gym -> permanent `badge_1_boulder` milestone save!
        emu.map_id = "pewter_gym"
        emu.x, emu.y = 7, 4
        emu.facing = "UP"
        emu.mode = "trainer_battle"
        emu.battle_enemy_name = "ONIX"
        emu.battle_enemy_lv = 14
        emu.battle_enemy_hp = 10
        emu.battle_enemy_max_hp = 32
        await loop.step_once()  # Step 5: defeats Onix and earns Boulder Badge!
        assert (saves_dir / "badge_1_boulder.state").is_file()

        # Step 6 (not a multiple of 2? 6 is -> step 7 unsaved) -> test graceful exit auto-save in aclose()
        await loop.step_once()
        await loop.step_once()
        assert loop.step_count == 7
    finally:
        await loop.aclose()

    # Exit save in aclose() persisted step 7 into autosave_latest!
    after_exit_meta = emu.read_slot_meta("autosave_latest")
    assert after_exit_meta is not None and after_exit_meta.step == 7

    # Fresh loop restores BOTH emulator position AND AI quest_state / step_count from `autosave_latest`!
    emu2 = MockGbaEmulator(saves_dir=saves_dir)
    loop2 = DualBrainLoop(
        settings=settings,
        emulator=emu2,
        walkthrough=kb,
        decisions_client=MockDecisionsClient(settings),
        planner_client=MockPlannerClient(settings),
    )
    try:
        info = loop2.load_checkpoint("autosave_latest")
        assert info.step == 7
        assert loop2.step_count == 7
        assert loop2.has_planned_once is True
        assert loop2.quest_state.chapter_id == loop.quest_state.chapter_id
    finally:
        await loop2.aclose()


def test_api_cost_calculation_matches_gpt6_luna_and_deepseek_flash_rates() -> None:
    s = Settings()
    # System 1 (gpt-6-luna): 3650 input (2540 cached + 1110 uncached), 0 output
    sys1_usage = TokenUsageMetrics(input_tokens=3650, cached_tokens=2540, cache_write_tokens=0, output_tokens=0)
    c1 = compute_call_cost_usd(sys1_usage, s, is_planner=False, is_free=False)
    expected_c1 = (1110 * 0.10 + 2540 * 0.01) / 1_000_000.0
    assert c1 == pytest.approx(expected_c1, rel=1e-6)

    # System 2 (deepseek-flash Peak): 18000 input (15000 hit + 3000 miss), 1500 output
    sys2_usage = TokenUsageMetrics(input_tokens=18000, cached_tokens=15000, output_tokens=1500)
    c2 = compute_call_cost_usd(sys2_usage, s, is_planner=True, is_free=False)
    expected_c2 = (3000 * 0.30 + 15000 * 0.006 + 1500 * 1.20) / 1_000_000.0
    assert c2 == pytest.approx(expected_c2, rel=1e-6)

    # Free local/mock inference reports $0.00
    assert compute_call_cost_usd(sys1_usage, s, is_planner=False, is_free=True) == 0.0


class _SlowPlannerClient:
    def __init__(self, delay_sec: float = 0.25) -> None:
        self.delay_sec = delay_sec
        self.calls = 0

    async def plan(self, *, trigger_reason: str, current_step: int, **_kwargs) -> PlannerResult:
        self.calls += 1
        await asyncio.sleep(self.delay_sec)
        return PlannerResult(
            trigger_reason=trigger_reason,
            reasoning_content="Async background plan completed cleanly.",
            final_summary="Updated quest state asynchronously.",
            updated_quest=QuestState(
                chapter_id="02_route1_viridian_parcel",
                sub_goal="Async updated sub-goal from background System 2",
                updated_at_step=current_step,
            ),
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=800, output_tokens=100),
            model="slow-mock-planner",
            rounds_used=1,
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_async_dual_brain_does_not_block_high_confidence_sys1_steps(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        async_dual_brain=True,
        async_continue_confidence=0.60,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")
    slow_planner = _SlowPlannerClient(delay_sec=0.25)

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=MockDecisionsClient(settings),
        planner_client=slow_planner,
        async_planner=True,
    )
    try:
        # Step 1 triggers cold_start background System 2 AND still executes high-conf System 1 immediately!
        r1 = await loop.step_once()
        assert r1.planner_triggered and r1.planner_reason == "cold_start"
        assert r1.action == "UP"  # High confidence (0.89 >= 0.60) -> did NOT freeze waiting for System 2!
        assert loop.planner_active is True

        # Step 2 ALSO executes smoothly while System 2 is still running in the background!
        r2 = await loop.step_once()
        assert r2.action == "UP"
        assert loop.planner_active is True

        # Wait briefly for background System 2 task to finish and hot-swap `quest_state`
        await asyncio.sleep(0.32)
        assert loop.planner_active is False
        assert loop.quest_state.chapter_id == "02_route1_viridian_parcel"
        assert "Async updated sub-goal" in loop.quest_state.sub_goal
        assert slow_planner.calls == 1
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_reflex_masks_blocked_overworld_direction_and_repeat_npc_dialog(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        stuck_steps_threshold=4,
        planner_cooldown_steps=3,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    # Place player directly south of an impassable wall in Pallet Town mock map: (7, 5) facing UP into wall at (7, 4)?
    # Check any impassable tile in MockGbaEmulator by positioning next to top border (x=0, y=1 -> UP blocked by border at y=0)
    emu.map_id = "pallet_town"
    emu.x, emu.y = 1, 1
    emu.facing = "UP"
    kb = WalkthroughIndex("./walkthrough/guides")

    script = [
        # Step 1: overworld UP hits solid top wall at (1, 0) while already facing UP -> blocked immediately!
        DecisionResult(
            scene="overworld",
            action="UP",
            action_confidence=0.80,
            needs_planner_prob=0.10,
            action_probabilities={"UP": 0.80, "RIGHT": 0.15, "DOWN": 0.05},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        # Step 2: System 1 still proposes UP, but reflex mask blocks UP -> selects RIGHT cleanly!
        DecisionResult(
            scene="overworld",
            action="UP",
            action_confidence=0.75,
            needs_planner_prob=0.10,
            action_probabilities={"UP": 0.75, "RIGHT": 0.20, "DOWN": 0.05},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        # Step 3: overworld A starts an NPC dialog at (2, 1) (simulate visual change by switching scene to dialog next)
        DecisionResult(
            scene="overworld",
            action="A",
            action_confidence=0.85,
            needs_planner_prob=0.10,
            action_probabilities={"A": 0.85, "DOWN": 0.10, "RIGHT": 0.05},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        # Step 4: inside `dialog`, A MUST NOT be masked so dialog advances cleanly!
        DecisionResult(
            scene="dialog",
            action="A",
            action_confidence=0.95,
            needs_planner_prob=0.05,
            action_probabilities={"A": 0.95, "B": 0.05},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        # Step 5: returned to overworld on the exact same tile (2, 1) with unchanged party/badges ->
        # A is masked out -> reflex switches to DOWN!
        DecisionResult(
            scene="overworld",
            action="A",
            action_confidence=0.72,
            needs_planner_prob=0.10,
            action_probabilities={"A": 0.72, "DOWN": 0.22, "LEFT": 0.06},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
    ]

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=_ScriptedDecisionsClient(script),
        planner_client=MockPlannerClient(settings),
    )
    try:
        r1 = await loop.step_once()
        assert r1.action == "UP"
        assert r1.outcome == "BLOCKED"

        r2 = await loop.step_once()
        assert r2.action == "RIGHT"
        assert any("reflex_masked(UP->RIGHT)" in w for w in r2.diag_warnings)
        assert (emu.x, emu.y) == (2, 1)

        # Simulate NPC interaction opening a dialog cleanly (so step 3 isn't VISUAL_STATIC)
        r3 = await loop.step_once()
        assert r3.action == "A"
        r4 = await loop.step_once()
        assert r4.scene == "dialog" and r4.action == "A"
        r5 = await loop.step_once()
        assert r5.scene == "overworld" and r5.action == "DOWN"
        assert any("reflex_masked(A->DOWN)" in w for w in r5.diag_warnings)
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_non_overworld_naming_stuck_detector_and_ui_noop_mask(tmp_path: Path) -> None:
    # 1. StuckDetector wakes System 2 on 4 identical non-overworld UI frames
    det = StuckDetector(threshold=4)
    woke = False
    for _ in range(4):
        stuck, reason = det.record(
            action="A",
            scene="cutscene_or_title",
            frame_dhash="deadbeef12345678",
            wram=None,
            enable_wram_probe=False,
        )
        if stuck:
            woke = True
            assert "stuck_ui_visual_static" in reason
    assert woke

    # 2. UI no-op reflex masks `A` after 2 VISUAL_STATIC presses on same frame -> picks `START`
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        enable_wram_probe=False,
        planner_cooldown_steps=5,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    emu.mode = "title"
    kb = WalkthroughIndex("./walkthrough/guides")

    # On MockGbaEmulator title mode, pressing `A` leaves the screen unchanged (VISUAL_STATIC)
    script = [
        DecisionResult(
            scene="cutscene_or_title",
            action="A",
            action_confidence=0.80,
            needs_planner_prob=0.10,
            action_probabilities={"A": 0.80, "START": 0.18, "DOWN": 0.02},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        DecisionResult(
            scene="cutscene_or_title",
            action="A",
            action_confidence=0.80,
            needs_planner_prob=0.10,
            action_probabilities={"A": 0.80, "START": 0.18, "DOWN": 0.02},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        DecisionResult(
            scene="cutscene_or_title",
            action="A",
            action_confidence=0.80,
            needs_planner_prob=0.10,
            action_probabilities={"A": 0.80, "START": 0.18, "DOWN": 0.02},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
    ]
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=_ScriptedDecisionsClient(script),
        planner_client=MockPlannerClient(settings),
    )
    try:
        r1 = await loop.step_once()
        r2 = await loop.step_once()
        assert r1.outcome == "VISUAL_STATIC" and r2.outcome == "VISUAL_STATIC"
        r3 = await loop.step_once()
        assert r3.action == "START"
        assert any("ui_noop_masked(A->START)" in w for w in r3.diag_warnings)
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_async_hold_for_plan_coalesces_without_wasting_decisions_calls_and_respects_cooldown(
    tmp_path: Path,
) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        async_dual_brain=True,
        async_continue_confidence=0.45,
        confidence_threshold=0.35,
        planner_cooldown_steps=3,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")
    slow_planner = _SlowPlannerClient(delay_sec=0.22)

    # Low confidence on step 1 -> triggers cold_start hold (`_awaiting_bg_plan=True`).
    # Step 2 (once bg planner finishes) STILL has low confidence (0.25 < 0.35),
    # yet cooldown (`planner_cooldown_steps=3`) prevents immediate back-to-back System 2 re-trigger paralysis!
    script = [
        DecisionResult(
            scene="overworld",
            action="UP",
            action_confidence=0.20,
            needs_planner_prob=0.80,
            action_probabilities={"UP": 0.40, "RIGHT": 0.35, "DOWN": 0.25},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
        DecisionResult(
            scene="overworld",
            action="UP",
            action_confidence=0.25,
            needs_planner_prob=0.75,
            action_probabilities={"UP": 0.45, "RIGHT": 0.30, "DOWN": 0.25},
            usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
        ),
    ]
    dec_client = _ScriptedDecisionsClient(script)
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=dec_client,
        planner_client=slow_planner,
        async_planner=True,
    )
    try:
        # Step 1 enters HOLD_FOR_PLAN while slow_planner runs in background
        r1 = await loop.step_once()
        assert r1.outcome == "HOLD_FOR_PLAN"
        assert loop._awaiting_bg_plan is True
        assert dec_client.calls == 1

        # Step 2 coalesces and waits cleanly for slow_planner instead of burning Decisions calls,
        # then executes UP immediately without re-triggering System 2 (cooldown=3)!
        r2 = await loop.step_once()
        assert r2.action == "UP"
        assert r2.outcome == "MOVED"
        assert r2.planner_triggered is False
        assert dec_client.calls == 2
        assert slow_planner.calls == 1
    finally:
        await loop.aclose()


class _MapEchoSlowPlanner:
    """Returns a plan tagged with the WRAM map name seen at trigger time after `delay_sec`."""

    def __init__(self, delay_sec: float = 0.18) -> None:
        self.delay_sec = delay_sec
        self.started_maps: list[str] = []

    async def plan(self, *, trigger_reason: str, wram: WramSnapshot | None, current_step: int, **_kwargs) -> PlannerResult:
        mname = wram.map_name if wram and wram.in_game else "Unknown"
        self.started_maps.append(mname)
        await asyncio.sleep(self.delay_sec)
        return PlannerResult(
            trigger_reason=trigger_reason,
            reasoning_content=f"Planned for {mname}",
            final_summary=f"Plan for {mname}",
            updated_quest=QuestState(
                chapter_id="02_route1_viridian_parcel" if mname == "Route 1" else "01_pallet_town_start",
                sub_goal=f"Active objective for {mname}",
                done_when=f"Leave {mname}",
                updated_at_step=current_step,
            ),
            usage=TokenUsageMetrics(input_tokens=800, cached_tokens=700, output_tokens=80),
            model="echo-slow-planner",
            rounds_used=1,
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_async_map_transition_preempts_stale_planner_without_clobbering_new_map(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        async_dual_brain=True,
        async_continue_confidence=0.45,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    # Place player 1 tile south of Pallet Town's north warp (7, 0) -> Route 1
    emu.map_id = "pallet_town"
    emu.x, emu.y = 7, 1
    kb = WalkthroughIndex("./walkthrough/guides")
    planner = _MapEchoSlowPlanner(delay_sec=0.18)

    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=MockDecisionsClient(settings),
        planner_client=planner,
        async_planner=True,
    )
    try:
        # Step 1 on Pallet Town launches async cold_start planner AND moves UP into Route 1 warp!
        r1 = await loop.step_once()
        assert r1.planner_triggered and r1.planner_reason == "cold_start"
        assert r1.outcome == "WARPED"
        assert emu.map_id == "route_1"

        # Step 2 arrives on Route 1 while the Pallet Town planner is still running ->
        # MUST preempt the stale Pallet Town task and launch a fresh Route 1 plan!
        r2 = await loop.step_once()
        assert r2.planner_triggered and "map_transition" in r2.planner_reason

        # Wait for the new Route 1 planner to complete; verify Pallet Town did NOT clobber Route 1!
        await asyncio.sleep(0.28)
        assert loop.planner_active is False
        assert "Route 1" in loop.quest_state.sub_goal
        assert "Pallet Town" not in loop.quest_state.sub_goal
        assert planner.started_maps == ["Pallet Town", "Route 1"]
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_manhattan_diagonal_tie_does_not_falsely_trigger_low_confidence_or_freeze(tmp_path: Path) -> None:
    settings = Settings(
        ai_mode="mock",
        emulator_backend="mock",
        saves_dir=tmp_path / "saves",
        async_dual_brain=True,
        confidence_threshold=0.35,
        async_continue_confidence=0.45,
        planner_cooldown_steps=0,
    )
    emu = MockGbaEmulator(saves_dir=settings.saves_dir)
    kb = WalkthroughIndex("./walkthrough/guides")

    # Classic 2D grid diagonal tie: RIGHT (34%) vs DOWN (32%) -> top-2 dir mass = 66% >= 60%,
    # needs_planner_prob = 0.12 < 0.40, even though scalar confidence (0.31) < 0.35!
    tie_decision = DecisionResult(
        scene="overworld",
        action="RIGHT",
        action_confidence=0.31,
        needs_planner_prob=0.12,
        action_probabilities={"RIGHT": 0.34, "DOWN": 0.32, "UP": 0.14, "LEFT": 0.10, "A": 0.10},
        usage=TokenUsageMetrics(input_tokens=1000, cached_tokens=920),
    )
    slow_planner = _SlowPlannerClient(delay_sec=0.20)
    loop = DualBrainLoop(
        settings=settings,
        emulator=emu,
        walkthrough=kb,
        decisions_client=_ScriptedDecisionsClient([tie_decision]),
        planner_client=slow_planner,
        async_planner=True,
    )
    try:
        # Step 1 triggers cold_start async planner, yet MUST keep moving RIGHT instead of HOLD_FOR_PLAN!
        r1 = await loop.step_once()
        assert r1.action == "RIGHT"
        assert r1.outcome == "MOVED"
        assert loop._awaiting_bg_plan is False

        # Wait for cold_start planner to finish, then Step 2 (even with cooldown=0) must NOT falsely fire low_confidence!
        await asyncio.sleep(0.25)
        r2 = await loop.step_once()
        assert r2.action == "RIGHT"
        assert r2.outcome == "MOVED"
        assert r2.planner_triggered is False
        assert slow_planner.calls == 1
    finally:
        await loop.aclose()

