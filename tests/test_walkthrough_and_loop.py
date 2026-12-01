from __future__ import annotations

import asyncio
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

