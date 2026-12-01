from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import httpx
from openai import BadRequestError

from ai.decisions_client import parse_usage_metrics
from ai.http_client import ManagedOpenAIClient, create_openai_client
from ai.models import PlannerResult, QuestState, StepRecord, TokenUsageMetrics, ToolCallTrace
from ai.prompts import PLANNER_TOOLS, build_planner_messages
from config import Settings
from emulator.base import WramSnapshot
from walkthrough.index import WalkthroughIndex

ThinkingCallback = Callable[[str, list[ToolCallTrace], list[str]], Awaitable[None]]


class BasePlannerClient(Protocol):
    async def plan(
        self,
        *,
        walkthrough: WalkthroughIndex,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        trigger_reason: str,
        image_b64: str,
        current_step: int,
        on_update: ThinkingCallback | None = None,
    ) -> PlannerResult: ...

    async def aclose(self) -> None: ...


def _extract_reasoning_content(msg: Any) -> str | None:
    rc = getattr(msg, "reasoning_content", None)
    if rc is not None:
        return str(rc)
    extra = getattr(msg, "model_extra", None)
    if isinstance(extra, dict) and extra.get("reasoning_content") is not None:
        return str(extra["reasoning_content"])
    return None


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls or []:
        if isinstance(tc, dict):
            serialized.append(tc)
        else:
            serialized.append(
                {
                    "id": tc.id,
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )
    return serialized


class PlannerClient:
    """System 2 Slow Thinking Strategist (`POST {PLANNER_BASE_URL}/chat/completions`).

    Supports Vision + Thinking Mode (`deepseek-flash` / OpenAI reasoning models) + multi-turn
    walkthrough Tool Calls while strictly preserving `reasoning_content` in assistant history
    for DeepSeek API compliance (preventing HTTP 400 errors).
    """

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.managed: ManagedOpenAIClient = create_openai_client(
            base_url=settings.planner_base_url,
            api_key=settings.planner_api_key,
            timeout=90.0,
            transport=transport,
        )
        self.last_messages_sent: list[dict[str, Any]] = []

    async def plan(
        self,
        *,
        walkthrough: WalkthroughIndex,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        trigger_reason: str,
        image_b64: str,
        current_step: int,
        on_update: ThinkingCallback | None = None,
    ) -> PlannerResult:
        chapter_md = walkthrough.get_document_markdown(quest_state.chapter_id)
        messages: list[dict[str, Any]] = build_planner_messages(
            walkthrough_toc=walkthrough.get_table_of_contents(),
            walkthrough_chapter_md=chapter_md,
            quest_state=quest_state,
            recent_steps=recent_steps,
            wram=wram,
            enable_wram_probe=enable_wram_probe,
            trigger_reason=trigger_reason,
            image_b64=image_b64,
        )

        thinking_style = self.settings.resolved_thinking_style()
        keep_reasoning = self.settings.should_preserve_reasoning_content()
        use_stream = self.settings.planner_stream and not isinstance(
            self.managed.http_client._transport,
            httpx.MockTransport,
        )

        accumulated_reasoning: list[str] = []
        tool_traces: list[ToolCallTrace] = []
        retrieved_snippets: list[str] = []
        updated_quest: QuestState | None = None
        total_usage = TokenUsageMetrics()
        final_summary = ""
        rounds_used = 0
        last_finish_reason = ""

        t0 = time.perf_counter()

        for _round in range(self.settings.planner_max_tool_rounds):
            rounds_used += 1
            self.last_messages_sent = [dict(m) for m in messages]

            req_kwargs: dict[str, Any] = {
                "model": self.settings.planner_model,
                "messages": messages,
                "tools": PLANNER_TOOLS,
                "tool_choice": "auto",
            }
            if self.settings.planner_max_tokens > 0:
                req_kwargs["max_tokens"] = self.settings.planner_max_tokens

            raw_effort = (self.settings.planner_reasoning_effort or "").strip().lower()
            thinking_off = (not self.settings.planner_thinking_enabled) or raw_effort in {
                "disabled",
                "none",
                "off",
            }

            if thinking_style == "deepseek":
                if thinking_off:
                    req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                else:
                    req_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                    effort = raw_effort or "low"
                    req_kwargs["reasoning_effort"] = effort
            elif thinking_style == "openai" and not thinking_off and raw_effort:
                req_kwargs["reasoning_effort"] = raw_effort

            if use_stream:
                content_str, rc, serialized_tcs, round_usage, finish_reason = await self._run_streaming_round(
                    req_kwargs=req_kwargs,
                    prior_reasoning="\n\n".join(accumulated_reasoning),
                    tool_traces=tool_traces,
                    retrieved_snippets=retrieved_snippets,
                    on_update=on_update,
                )
            else:
                resp = await self.managed.client.chat.completions.create(**req_kwargs)
                round_usage = parse_usage_metrics(getattr(resp, "usage", None))
                choice0 = resp.choices[0]
                finish_reason = str(getattr(choice0, "finish_reason", "") or "")
                msg = choice0.message
                rc = _extract_reasoning_content(msg)
                content_str = msg.content or ""
                serialized_tcs = _serialize_tool_calls(getattr(msg, "tool_calls", None) or [])

            last_finish_reason = finish_reason
            total_usage.input_tokens += round_usage.input_tokens
            total_usage.output_tokens += round_usage.output_tokens
            total_usage.cached_tokens += round_usage.cached_tokens
            total_usage.cache_write_tokens += round_usage.cache_write_tokens
            total_usage.total_tokens += round_usage.total_tokens

            if rc:
                accumulated_reasoning.append(rc)

            if not serialized_tcs:
                final_summary = content_str.strip()
                if on_update is not None:
                    await on_update("\n\n".join(accumulated_reasoning), tool_traces, retrieved_snippets)
                break

            # Build assistant turn for history — CRITICAL DeepSeek multi-turn tool-call rule:
            # preserve `reasoning_content` verbatim when enabled; strip for OpenAI models that reject it.
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content_str,
                "tool_calls": serialized_tcs,
            }
            if keep_reasoning and rc is not None:
                assistant_msg["reasoning_content"] = rc
            messages.append(assistant_msg)

            # Execute each requested tool and append `role: "tool"` outputs
            for tc in serialized_tcs:
                fn_obj = tc.get("function") or {}
                fn_name = str(fn_obj.get("name", ""))
                raw_args = str(fn_obj.get("arguments") or "{}")
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                if finish_reason == "length" and fn_name == "update_quest_state" and not parsed_args:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id", "")),
                            "content": json.dumps({"error": "truncated_arguments"}),
                        }
                    )
                    continue

                result_text, snippet, maybe_quest = self._dispatch_tool(
                    fn_name=fn_name,
                    args=parsed_args,
                    walkthrough=walkthrough,
                    current_quest=updated_quest or quest_state,
                    current_step=current_step,
                )
                if snippet:
                    retrieved_snippets.append(snippet)
                if maybe_quest is not None:
                    updated_quest = maybe_quest

                tool_traces.append(
                    ToolCallTrace(
                        name=fn_name,
                        arguments=parsed_args,
                        result_preview=result_text[:280],
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id", "")),
                        "content": result_text,
                    }
                )

            if on_update is not None:
                await on_update("\n\n".join(accumulated_reasoning), tool_traces, retrieved_snippets)

        # Graceful truncation recovery: if `max_tokens` cut off thinking before `update_quest_state`,
        # run one fast non-thinking finalizer turn so the partial reasoning still yields a QuestState.
        if updated_quest is None and last_finish_reason == "length":
            partial_notes = ("\n\n".join(accumulated_reasoning))[-1500:]
            finalize_messages = list(messages[:2]) + [
                {
                    "role": "user",
                    "content": (
                        "Thinking token budget reached. Immediately call `update_quest_state` "
                        f"with concise parameters based on your analysis below:\n\n{partial_notes}"
                    ),
                }
            ]
            finalize_kwargs: dict[str, Any] = {
                "model": self.settings.planner_model,
                "messages": finalize_messages,
                "tools": PLANNER_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "update_quest_state"}},
                "max_tokens": 512,
            }
            if thinking_style == "deepseek":
                finalize_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            try:
                rounds_used += 1
                f_resp = await self.managed.client.chat.completions.create(**finalize_kwargs)
                f_usage = parse_usage_metrics(getattr(f_resp, "usage", None))
                total_usage.input_tokens += f_usage.input_tokens
                total_usage.output_tokens += f_usage.output_tokens
                total_usage.cached_tokens += f_usage.cached_tokens
                total_usage.cache_write_tokens += f_usage.cache_write_tokens
                total_usage.total_tokens += f_usage.total_tokens

                f_msg = f_resp.choices[0].message
                f_tcs = _serialize_tool_calls(getattr(f_msg, "tool_calls", None) or [])
                for tc in f_tcs:
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name", ""))
                    raw_args = str(fn_obj.get("arguments") or "{}")
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                    if not parsed_args:
                        continue
                    result_text, snippet, maybe_quest = self._dispatch_tool(
                        fn_name=fn_name,
                        args=parsed_args,
                        walkthrough=walkthrough,
                        current_quest=updated_quest or quest_state,
                        current_step=current_step,
                    )
                    if snippet:
                        retrieved_snippets.append(snippet)
                    if maybe_quest is not None:
                        updated_quest = maybe_quest
                    tool_traces.append(
                        ToolCallTrace(
                            name=fn_name,
                            arguments=parsed_args,
                            result_preview=result_text[:280],
                        )
                    )
                if not final_summary and f_msg.content:
                    final_summary = str(f_msg.content).strip()
            except Exception:
                pass

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PlannerResult(
            trigger_reason=trigger_reason,
            reasoning_content="\n\n".join(accumulated_reasoning).strip(),
            final_summary=final_summary or "Quest state updated; returning control to System 1.",
            tool_calls=tool_traces,
            retrieved_snippets=retrieved_snippets,
            updated_quest=updated_quest,
            latency_ms=round(latency_ms, 2),
            usage=total_usage,
            model=self.settings.planner_model,
            rounds_used=rounds_used,
        )

    async def _run_streaming_round(
        self,
        *,
        req_kwargs: dict[str, Any],
        prior_reasoning: str,
        tool_traces: list[ToolCallTrace],
        retrieved_snippets: list[str],
        on_update: ThinkingCallback | None,
    ) -> tuple[str, str | None, list[dict[str, Any]], TokenUsageMetrics, str]:
        """Stream SSE chunks from Chat Completions so `reasoning_content` scrolls live in the UI."""
        try:
            stream = await self.managed.client.chat.completions.create(
                **req_kwargs,
                stream=True,
                stream_options={"include_usage": True},
            )
        except BadRequestError:
            # Some local inference servers do not support `stream_options`; retry with plain `stream=True`
            stream = await self.managed.client.chat.completions.create(**req_kwargs, stream=True)

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_builders: dict[int, dict[str, Any]] = {}
        usage = TokenUsageMetrics()
        finish_reason = ""
        last_emit = 0.0

        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = parse_usage_metrics(chunk_usage)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            if getattr(choices[0], "finish_reason", None):
                finish_reason = str(choices[0].finish_reason)
            delta = choices[0].delta

            rc_piece = _extract_reasoning_content(delta)
            if rc_piece:
                reasoning_parts.append(rc_piece)
                now = time.perf_counter()
                if on_update is not None and (now - last_emit) >= 0.12:
                    cur_rc = "".join(reasoning_parts)
                    merged = f"{prior_reasoning}\n\n{cur_rc}".strip() if prior_reasoning else cur_rc
                    await on_update(merged, tool_traces, retrieved_snippets)
                    last_emit = now

            c_piece = getattr(delta, "content", None)
            if c_piece:
                content_parts.append(str(c_piece))

            for tc_delta in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(tc_delta, "index", 0) or 0)
                entry = tc_builders.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if getattr(tc_delta, "id", None):
                    entry["id"] = str(tc_delta.id)
                if getattr(tc_delta, "type", None):
                    entry["type"] = str(tc_delta.type)
                fn_delta = getattr(tc_delta, "function", None)
                if fn_delta is not None:
                    if getattr(fn_delta, "name", None):
                        entry["function"]["name"] += str(fn_delta.name)
                    if getattr(fn_delta, "arguments", None):
                        entry["function"]["arguments"] += str(fn_delta.arguments)

        serialized_tcs = [tc_builders[i] for i in sorted(tc_builders)]
        full_reasoning = "".join(reasoning_parts) if reasoning_parts else None
        return "".join(content_parts), full_reasoning, serialized_tcs, usage, finish_reason

    def _dispatch_tool(
        self,
        *,
        fn_name: str,
        args: dict[str, Any],
        walkthrough: WalkthroughIndex,
        current_quest: QuestState,
        current_step: int,
    ) -> tuple[str, str | None, QuestState | None]:
        if fn_name == "search_walkthrough":
            query = str(args.get("query", ""))
            top_k = int(args.get("top_k", 3))
            hits = walkthrough.search_walkthrough(query=query, top_k=top_k)
            payload = [h.to_dict() for h in hits]
            snippet = (
                f"[search: {query}] " + " | ".join(f"{h.title} ({h.section_id})" for h in hits)
                if hits
                else f"[search: {query}] No matching sections."
            )
            return json.dumps(payload, ensure_ascii=False), snippet, None

        if fn_name == "read_walkthrough_section":
            section_id = str(args.get("section_id", ""))
            content = walkthrough.read_walkthrough_section(section_id)
            snippet = content[:420] + ("..." if len(content) > 420 else "")
            return content, snippet, None

        if fn_name == "update_quest_state":
            new_quest = QuestState(
                chapter_id=str(args.get("chapter_id") or current_quest.chapter_id),
                main_objective=str(args.get("main_objective") or current_quest.main_objective),
                sub_goal=str(args.get("sub_goal") or current_quest.sub_goal),
                done_when=str(args.get("done_when") or current_quest.done_when),
                route_hints=[str(x) for x in (args.get("route_hints") or current_quest.route_hints)],
                hazards=[str(x) for x in (args.get("hazards") or current_quest.hazards)],
                battle_notes=str(args.get("battle_notes") or current_quest.battle_notes),
                updated_at_step=current_step,
            )
            return json.dumps({"status": "ok", "quest_state": new_quest.model_dump()}, ensure_ascii=False), None, new_quest

        return json.dumps({"error": f"Unknown tool: {fn_name}"}), None, None

    async def aclose(self) -> None:
        await self.managed.aclose()


class MockPlannerClient:
    """Zero-API-key System 2 simulator that searches real Markdown guides and streams reasoning traces."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._wakeups = 0

    async def plan(
        self,
        *,
        walkthrough: WalkthroughIndex,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        trigger_reason: str,
        image_b64: str,
        current_step: int,
        on_update: ThinkingCallback | None = None,
    ) -> PlannerResult:
        _ = (recent_steps, image_b64)
        self._wakeups += 1
        t0 = time.perf_counter()

        map_name = wram.map_name if (enable_wram_probe and wram and wram.in_game) else "Pallet Town"
        query_map = {
            "Pallet Town": ("真新镇 御三家", "01_pallet_town_start"),
            "Route 1": ("1号道路 常磐市", "02_route1_viridian_parcel"),
            "Viridian Forest": ("常磐森林 路线", "03_route2_viridian_forest"),
            "Pewter Gym": ("小刚 尼比道馆 大岩蛇", "04_pewter_city_brock_gym"),
        }
        query, chapter_id = query_map.get(map_name, ("真新镇 小刚 灰色徽章", quest_state.chapter_id))

        hits = walkthrough.search_walkthrough(query, top_k=2)
        traces: list[ToolCallTrace] = [
            ToolCallTrace(
                name="search_walkthrough",
                arguments={"query": query, "top_k": 2},
                result_preview=json.dumps([h.to_dict() for h in hits], ensure_ascii=False)[:240],
            )
        ]
        snippets: list[str] = []
        if hits:
            sec_text = walkthrough.read_walkthrough_section(hits[0].section_id)
            traces.append(
                ToolCallTrace(
                    name="read_walkthrough_section",
                    arguments={"section_id": hits[0].section_id},
                    result_preview=sec_text[:240],
                )
            )
            snippets.append(sec_text[:360])

        reasoning_parts = [
            f"[Thinking Step 1] Wakeup trigger `{trigger_reason}` at `{map_name}`.",
            f"[Thinking Step 2] Queried local FireRed walkthrough for `{query}` -> matched `{hits[0].title if hits else chapter_id}`.",
            "[Thinking Step 3] Formulating crisp short-term sub-goal so System 1 keeps >90% prefix cache hit across upcoming steps.",
        ]

        # Stream reasoning progressively for impressive live UI animation
        accumulated = ""
        for part in reasoning_parts:
            accumulated = f"{accumulated}\n{part}".strip()
            if on_update is not None:
                await on_update(accumulated, traces, snippets)
            await asyncio.sleep(0.03)

        sub_goals = {
            "Pallet Town": "从真新镇沿中央通道向北 (UP) 穿过草丛出口进入 1号道路",
            "Route 1": "沿 1号道路笔直向北 (UP) 前进并注意避开矮崖，前往常磐森林方向",
            "Viridian Forest": "绕开树墙沿中央/东侧开阔通道向北 (UP) 穿过常磐森林进入尼比道馆",
            "Pewter Gym": "笔直向北走到馆主小刚面前按 A 开战，使用妙蛙种子藤鞭 (Vine Whip) 赢取灰色徽章！",
        }
        updated_quest = QuestState(
            chapter_id=chapter_id,
            main_objective="通关火红前期主线并击败尼比道馆小刚赢得灰色徽章 (Boulder Badge)",
            sub_goal=sub_goals.get(map_name, f"在 {map_name} 按攻略指引继续向主线目标推进"),
            done_when=f"离开 `{map_name}` 进入下一张地图、获得新徽章/宝可梦或当前目标达成",
            route_hints=[
                f"当前区域 `{map_name}`：对齐中心坐标 x=7 后稳步向北 (`UP`) 推进",
                "若前方为树墙或NPC阻挡，先向左右绕行 1 格再继续北上",
                "遇到对话或战斗菜单按 `A` 确认攻击/推进",
            ],
            hazards=[
                "连续撞墙超过 6 步会再次唤醒 System 2",
                "对战小刚大岩蛇 (Lv.14) 注意岩石封锁 (Rock Tomb) 伤害，优先草/水系克制秒杀",
            ],
            battle_notes="妙蛙种子 Lv.13 藤鞭 4倍克制小拳石与大岩蛇",
            updated_at_step=current_step,
        )
        traces.append(
            ToolCallTrace(
                name="update_quest_state",
                arguments={"chapter_id": chapter_id, "sub_goal": updated_quest.sub_goal},
                result_preview="QuestState persisted for System 1 prefix cache.",
            )
        )
        if on_update is not None:
            await on_update(accumulated, traces, snippets)

        latency_ms = (time.perf_counter() - t0) * 1000.0 + 180.0
        input_tok = 1950
        cached_tok = 1480 if self._wakeups > 1 else 0
        out_tok = 210
        return PlannerResult(
            trigger_reason=trigger_reason,
            reasoning_content=accumulated,
            final_summary=f"已根据攻略更新 `{map_name}` 子目标：{updated_quest.sub_goal}",
            tool_calls=traces,
            retrieved_snippets=snippets,
            updated_quest=updated_quest,
            latency_ms=round(latency_ms, 2),
            usage=TokenUsageMetrics(
                input_tokens=input_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                total_tokens=input_tok + out_tok,
            ),
            model="mock-deepseek-flash",
            rounds_used=2,
        )

    async def aclose(self) -> None:
        return None
