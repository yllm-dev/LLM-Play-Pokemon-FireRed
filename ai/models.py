from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from emulator.base import WramSnapshot

SceneType = Literal[
    "overworld",
    "wild_battle",
    "trainer_battle",
    "dialog",
    "menu",
    "cutscene_or_title",
]

ALL_SCENES: tuple[SceneType, ...] = (
    "overworld",
    "wild_battle",
    "trainer_battle",
    "dialog",
    "menu",
    "cutscene_or_title",
)


class TokenUsageMetrics(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return max(0.0, min(1.0, self.cached_tokens / self.input_tokens))


class QuestState(BaseModel):
    """Structured planning state maintained by System 2 and pinned in System 1's static prefix."""

    chapter_id: str = "01_pallet_town_start"
    main_objective: str = "从真新镇出发，拿到御三家并击败尼比道馆小刚赢得首枚灰色徽章 (Boulder Badge)"
    sub_goal: str = "探索当前地图，按路线推进剧情与主线目标"
    done_when: str = "进入下一张地图、队伍宝可梦或关键道具发生变化、或当前子目标达成"
    route_hints: list[str] = Field(
        default_factory=lambda: [
            "开局标题按 START/A 进入游戏；室内优先找到楼梯或门口向南走出",
            "在真新镇向北触发大木博士并挑选妙蛙种子/杰尼龟",
            "沿 1号道路 -> 常磐市 -> 2号道路 -> 常磐森林 -> 尼比市推进",
        ]
    )
    hazards: list[str] = Field(
        default_factory=lambda: [
            "避免对着树墙或岩石连续撞墙；遇到障碍立刻绕行",
            "HP 低于 35% 时及时使用伤药或回宝可梦中心恢复",
        ]
    )
    battle_notes: str = "对战小刚岩石系优先使用草/水系招式（藤鞭/水枪）"
    updated_at_step: int = 0

    def to_stable_json(self) -> str:
        """Deterministic key-sorted JSON so System 1 static prefix remains byte-identical across frames."""
        return self.model_dump_json(indent=2)


class DecisionResult(BaseModel):
    """Parsed output of one System 1 `POST /v1/decisions` evaluation."""

    scene: SceneType = "overworld"
    scene_confidence: float = 0.0
    scene_probabilities: dict[str, float] = Field(default_factory=dict)
    needs_planner_prob: float = 0.0
    action: str = "WAIT"
    action_confidence: float = 0.0
    action_probabilities: dict[str, float] = Field(default_factory=dict)
    refused_questions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    usage: TokenUsageMetrics = Field(default_factory=TokenUsageMetrics)
    model: str = ""
    raw_answers: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""


class PlannerResult(BaseModel):
    """Output of a System 2 slow-thinking wakeup turn."""

    trigger_reason: str
    reasoning_content: str = ""
    final_summary: str = ""
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    retrieved_snippets: list[str] = Field(default_factory=list)
    updated_quest: QuestState | None = None
    suggested_immediate_action: str | None = None
    latency_ms: float = 0.0
    usage: TokenUsageMetrics = Field(default_factory=TokenUsageMetrics)
    model: str = ""
    rounds_used: int = 0


class StepRecord(BaseModel):
    """Compact step record used both in the 8-step sliding window and in `trajectory.jsonl`."""

    step: int
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    scene: SceneType = "overworld"
    action: str = "WAIT"
    confidence: float = 0.0
    needs_planner_prob: float = 0.0
    action_probabilities: dict[str, float] = Field(default_factory=dict)
    top_actions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    wram: WramSnapshot | None = None
    pre_pos: str = ""
    post_pos: str = ""
    outcome: str = ""
    diag_warnings: list[str] = Field(default_factory=list)
    frame_dhash: str = ""
    stuck_score: int = 0
    planner_triggered: bool = False
    planner_reason: str = ""
    sys1_usage: TokenUsageMetrics = Field(default_factory=TokenUsageMetrics)

    def to_compact_line(self, include_wram: bool = True) -> str:
        outcome_tag = f" [{self.outcome}]" if self.outcome else ""
        warn_tag = f" warn={','.join(self.diag_warnings)}" if self.diag_warnings else ""
        plan_tag = f" [PLAN:{self.planner_reason}]" if self.planner_triggered else ""
        if include_wram:
            if self.pre_pos or self.post_pos:
                return (
                    f"#{self.step}: scene={self.scene} | {self.pre_pos} --({self.action})--> "
                    f"{self.post_pos}{outcome_tag} conf={self.confidence:.2f} "
                    f"plan_p={self.needs_planner_prob:.2f}{warn_tag}{plan_tag}"
                )
            if self.wram and self.wram.in_game:
                return (
                    f"#{self.step}: scene={self.scene} action={self.action} "
                    f"@ {self.wram.map_name}({self.wram.x},{self.wram.y}){outcome_tag} "
                    f"conf={self.confidence:.2f} plan_p={self.needs_planner_prob:.2f}{warn_tag}{plan_tag}"
                )
        return (
            f"#{self.step}: scene={self.scene} action={self.action}{outcome_tag} "
            f"conf={self.confidence:.2f} plan_p={self.needs_planner_prob:.2f}{warn_tag}{plan_tag}"
        )


class TelemetrySummary(BaseModel):
    total_steps: int = 0
    sys1_calls: int = 0
    sys2_wakeups: int = 0
    last_sys1_latency_ms: float = 0.0
    avg_sys1_latency_ms: float = 0.0
    last_sys2_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    current_cache_hit_rate: float = 0.0
    avg_cache_hit_rate: float = 0.0
    sys1_cost_usd: float = 0.0
    sys2_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    autosave_count: int = 0
    last_autosave_slot: str = ""
    last_autosave_step: int = 0
    cache_hit_history: list[float] = Field(default_factory=list)
    latency_history: list[float] = Field(default_factory=list)

    def record_usage(
        self,
        usage: TokenUsageMetrics,
        latency_ms: float,
        is_planner: bool = False,
        cost_usd: float = 0.0,
    ) -> None:
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens
        self.total_cached_tokens += usage.cached_tokens

        if is_planner:
            self.sys2_wakeups += 1
            self.last_sys2_latency_ms = round(latency_ms, 1)
            self.sys2_cost_usd = round(self.sys2_cost_usd + max(0.0, cost_usd), 6)
        else:
            prev_total = self.avg_sys1_latency_ms * self.sys1_calls
            self.sys1_calls += 1
            self.last_sys1_latency_ms = round(latency_ms, 1)
            self.avg_sys1_latency_ms = round((prev_total + latency_ms) / self.sys1_calls, 1)
            self.sys1_cost_usd = round(self.sys1_cost_usd + max(0.0, cost_usd), 6)
            self.latency_history.append(round(latency_ms, 1))
            if len(self.latency_history) > 60:
                self.latency_history = self.latency_history[-60:]

        self.total_cost_usd = round(self.sys1_cost_usd + self.sys2_cost_usd, 6)

        if usage.input_tokens > 0:
            self.current_cache_hit_rate = round(usage.cache_hit_rate * 100.0, 1)
            self.cache_hit_history.append(self.current_cache_hit_rate)
            if len(self.cache_hit_history) > 60:
                self.cache_hit_history = self.cache_hit_history[-60:]

        if self.total_input_tokens > 0:
            self.avg_cache_hit_rate = round(
                (self.total_cached_tokens / self.total_input_tokens) * 100.0, 1
            )
