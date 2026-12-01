from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai.decisions_client import DecisionsClient, parse_usage_metrics
from ai.http_client import create_openai_client
from ai.models import QuestState, StepRecord
from ai.planner_client import PlannerClient
from config import Settings
from emulator.base import WramSnapshot
from walkthrough.index import WalkthroughIndex


@pytest.mark.asyncio
async def test_empty_api_key_strips_authorization_header() -> None:
    captured_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={"ok": True})

    for empty_key in ("", "   ", None):
        managed = create_openai_client(
            base_url="http://127.0.0.1:9999/v1",
            api_key=empty_key,
            transport=httpx.MockTransport(handler),
        )
        assert managed.auth_stripped is True
        try:
            res = await managed.client.post("/decisions", body={"ping": 1}, cast_to=object)
            assert res == {"ok": True}
        finally:
            await managed.aclose()

    assert len(captured_headers) == 3
    for hdrs in captured_headers:
        assert "authorization" not in hdrs


@pytest.mark.asyncio
async def test_non_empty_api_key_sends_bearer_header() -> None:
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json={"ok": True})

    managed = create_openai_client(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-secret-123",
        transport=httpx.MockTransport(handler),
    )
    assert managed.auth_stripped is False
    try:
        await managed.client.post("/decisions", body={}, cast_to=object)
    finally:
        await managed.aclose()

    assert seen_auth == ["Bearer sk-test-secret-123"]


@pytest.mark.asyncio
async def test_decisions_client_openai_ga_schema_and_cache_parsing() -> None:
    recorded_reqs: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_reqs.append((str(request.url), {k.lower(): v for k, v in request.headers.items()}, body))
        # Official OpenAI GA Decisions response shape (`probabilities` as list of `{value, probability}`)
        return httpx.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "choice",
                        "name": "scene",
                        "choice": "overworld",
                        "confidence": 0.94,
                        "probabilities": [
                            {"value": "overworld", "probability": 0.94},
                            {"value": "dialog", "probability": 0.04},
                            {"value": "menu", "probability": 0.02},
                        ],
                    },
                    {
                        "type": "predicate",
                        "name": "needs_planner",
                        "probability": 0.11,
                    },
                    {
                        "type": "choice",
                        "name": "action",
                        "choice": "UP",
                        "confidence": 0.87,
                        "probabilities": [
                            {"value": "UP", "probability": 0.87},
                            {"value": "RIGHT", "probability": 0.08},
                            {"value": "A", "probability": 0.05},
                        ],
                    },
                ],
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 1820, "cache_write_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 2000,
                },
            },
        )

    settings = Settings(
        decisions_base_url="http://127.0.0.1:8001/v1",
        decisions_api_key="",  # Local zero-auth!
        decisions_model="gpt-6-luna",
    )
    client = DecisionsClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await client.decide(
            walkthrough_chapter_md="# Chapter 01\nGo north from Pallet Town.",
            quest_state=QuestState(),
            recent_steps=[StepRecord(step=1, action="UP", confidence=0.8)],
            wram=WramSnapshot(in_game=True, map_group=3, map_num=0, map_name="Pallet Town", x=7, y=6),
            enable_wram_probe=True,
            image_b64="iVBORw0KGgo=",
        )
    finally:
        await client.aclose()

    assert len(recorded_reqs) == 1
    url, hdrs, req_body = recorded_reqs[0]
    assert url.endswith("/v1/decisions")
    assert "authorization" not in hdrs
    # Verify prefix-cache order: developer static prefix first, user dynamic tail + string input_image last
    assert req_body["input"][0]["role"] == "developer"
    assert req_body["input"][1]["role"] == "user"
    img_part = req_body["input"][1]["content"][1]
    assert img_part["type"] == "input_image"
    assert isinstance(img_part["image_url"], str)
    assert img_part["image_url"].startswith("data:image/png;base64,")
    assert [q["name"] for q in req_body["questions"]] == ["scene", "needs_planner", "action"]

    # Verify parsed results & cache hit rate
    assert res.scene == "overworld"
    assert res.needs_planner_prob == pytest.approx(0.11)
    assert res.action == "UP"
    assert res.action_confidence == pytest.approx(0.87)
    assert res.action_probabilities["UP"] == pytest.approx(0.87, abs=1e-4)
    assert res.usage.cached_tokens == 1820
    assert res.usage.cache_hit_rate == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_decisions_client_handles_dict_probabilities_and_refusal() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "local-decisions",
                "answers": [
                    {"type": "choice", "name": "scene", "choice": "dialog", "confidence": 0.9, "probabilities": {"dialog": 0.9, "overworld": 0.1}},
                    {"type": "predicate", "name": "needs_planner", "probability": 0.05},
                    {"type": "refusal", "name": "action"},
                ],
                "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 920},
            },
        )

    settings = Settings(decisions_base_url="http://localhost:8001/v1", decisions_api_key="")
    client = DecisionsClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await client.decide(
            walkthrough_chapter_md="",
            quest_state=QuestState(),
            recent_steps=[],
            wram=None,
            enable_wram_probe=False,
            image_b64="AAAA",
        )
    finally:
        await client.aclose()

    assert res.scene == "dialog"
    assert "action" in res.refused_questions
    assert res.needs_planner_prob == 1.0
    assert res.usage.cached_tokens == 920


@pytest.mark.asyncio
async def test_planner_client_preserves_reasoning_content_on_deepseek_tool_calls() -> None:
    captured_payloads: list[dict[str, Any]] = []
    captured_headers: list[dict[str, str]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        captured_headers.append({k.lower(): v for k, v in request.headers.items()})
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)

        if call_idx == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Let me search the walkthrough for Pewter Gym Brock strategy first.",
                                "tool_calls": [
                                    {
                                        "id": "call_wt_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_walkthrough",
                                            "arguments": json.dumps({"query": "小刚 大岩蛇", "top_k": 2}),
                                        },
                                    },
                                    {
                                        "id": "call_quest_1",
                                        "type": "function",
                                        "function": {
                                            "name": "update_quest_state",
                                            "arguments": json.dumps(
                                                {
                                                    "chapter_id": "04_pewter_city_brock_gym",
                                                    "main_objective": "Defeat Gym Leader Brock for Boulder Badge",
                                                    "sub_goal": "Walk north in Pewter Gym and use Vine Whip vs Onix",
                                                    "route_hints": ["Go straight UP to Brock", "Press A to fight"],
                                                    "hazards": ["Watch out for Rock Tomb"],
                                                    "battle_notes": "Vine Whip 4x effective",
                                                }
                                            ),
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 90,
                        "total_tokens": 1290,
                        "prompt_cache_hit_tokens": 1000,
                    },
                },
            )

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 1700000001,
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Quest state saved cleanly. Handing back to System 1.",
                            "content": "Updated plan for Pewter Gym Brock battle.",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1500,
                    "completion_tokens": 45,
                    "total_tokens": 1545,
                    "prompt_tokens_details": {"cached_tokens": 1200},
                },
            },
        )

    settings = Settings(
        planner_base_url="http://127.0.0.1:8002",
        planner_api_key="",  # Test zero-auth stripping too
        planner_model="deepseek-flash",
        planner_thinking_style="deepseek",
        planner_thinking_enabled=True,
        planner_reasoning_passback="auto",
    )
    kb = WalkthroughIndex("./walkthrough/guides")
    client = PlannerClient(settings, transport=httpx.MockTransport(handler))
    try:
        res = await client.plan(
            walkthrough=kb,
            quest_state=QuestState(),
            recent_steps=[],
            wram=WramSnapshot(in_game=True, map_group=6, map_num=2, map_name="Pewter Gym", x=7, y=6),
            enable_wram_probe=True,
            trigger_reason="map_transition",
            image_b64="iVBORw0KGgo=",
            current_step=12,
        )
    finally:
        await client.aclose()

    assert len(captured_payloads) == 2
    assert all("authorization" not in h for h in captured_headers)
    # Round 1 sent DeepSeek thinking toggle
    assert captured_payloads[0]["thinking"] == {"type": "enabled"}
    # Round 2 MUST preserve `reasoning_content` on assistant message with tool_calls!
    round2_msgs = captured_payloads[1]["messages"]
    assistant_msgs = [m for m in round2_msgs if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "Let me search the walkthrough for Pewter Gym Brock strategy first."
    assert len(assistant_msgs[0]["tool_calls"]) == 2
    # Tool responses were appended
    tool_msgs = [m for m in round2_msgs if m["role"] == "tool"]
    assert len(tool_msgs) == 2

    # Result parsed cleanly including both `prompt_cache_hit_tokens` and `prompt_tokens_details.cached_tokens`
    assert res.updated_quest is not None
    assert res.updated_quest.chapter_id == "04_pewter_city_brock_gym"
    assert res.usage.cached_tokens == 2200
    assert res.rounds_used == 2


@pytest.mark.asyncio
async def test_planner_client_strips_reasoning_content_when_configured_for_openai() -> None:
    captured_payloads: list[dict[str, Any]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_idx == 1:
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-5",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Internal thought that OpenAI endpoint rejects on passback",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_walkthrough",
                                            "arguments": json.dumps({"query": "Pallet Town"}),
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
                "id": "c2",
                "object": "chat.completion",
                "created": 2,
                "model": "gpt-5",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}],
            },
        )

    settings = Settings(
        planner_base_url="https://api.openai.com/v1",
        planner_api_key="sk-fake",
        planner_model="gpt-5",
        planner_reasoning_effort="medium",
        planner_reasoning_passback="auto",
    )
    kb = WalkthroughIndex("./walkthrough/guides")
    client = PlannerClient(settings, transport=httpx.MockTransport(handler))
    try:
        await client.plan(
            walkthrough=kb,
            quest_state=QuestState(),
            recent_steps=[],
            wram=None,
            enable_wram_probe=False,
            trigger_reason="cold_start",
            image_b64="AAAA",
            current_step=0,
        )
    finally:
        await client.aclose()

    assert len(captured_payloads) == 2
    assert captured_payloads[0]["reasoning_effort"] == "medium"
    assistant_msgs = [m for m in captured_payloads[1]["messages"] if m["role"] == "assistant"]
    assert "reasoning_content" not in assistant_msgs[0]


def test_parse_usage_metrics_fallbacks() -> None:
    m1 = parse_usage_metrics({"input_tokens": 500, "input_tokens_details": {"cached_tokens": 450}})
    assert m1.cached_tokens == 450 and m1.cache_hit_rate == pytest.approx(0.9)

    m2 = parse_usage_metrics({"prompt_tokens": 400, "prompt_tokens_details": {"cached_tokens": 300}})
    assert m2.cached_tokens == 300 and m2.cache_hit_rate == pytest.approx(0.75)

    m3 = parse_usage_metrics({"prompt_tokens": 1000, "prompt_cache_hit_tokens": 880})
    assert m3.cached_tokens == 880 and m3.cache_hit_rate == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_deepseek_reasoning_effort_low_and_disabled() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "c-effort",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            },
        )

    kb = WalkthroughIndex("./walkthrough/guides")

    # 1. Default auto style + deepseek-flash + effort=low -> sends BOTH thinking.enabled AND reasoning_effort=low
    s_low = Settings(
        planner_base_url="https://api.deepseek.com",
        planner_api_key="sk-fake",
        planner_model="deepseek-flash",
        planner_thinking_style="auto",
        planner_reasoning_effort="low",
        planner_max_tokens=1024,
    )
    assert s_low.resolved_thinking_style() == "deepseek"
    c_low = PlannerClient(s_low, transport=httpx.MockTransport(handler))
    try:
        await c_low.plan(
            walkthrough=kb,
            quest_state=QuestState(),
            recent_steps=[],
            wram=None,
            enable_wram_probe=False,
            trigger_reason="test_low",
            image_b64="AAAA",
            current_step=1,
        )
    finally:
        await c_low.aclose()

    assert captured[0]["thinking"] == {"type": "enabled"}
    assert captured[0]["reasoning_effort"] == "low"
    assert captured[0]["max_tokens"] == 1024

    # 2. effort=disabled -> sends thinking.disabled and omits reasoning_effort
    s_off = Settings(
        planner_base_url="https://api.deepseek.com",
        planner_api_key="sk-fake",
        planner_model="deepseek-flash",
        planner_thinking_style="auto",
        planner_reasoning_effort="disabled",
    )
    c_off = PlannerClient(s_off, transport=httpx.MockTransport(handler))
    try:
        await c_off.plan(
            walkthrough=kb,
            quest_state=QuestState(),
            recent_steps=[],
            wram=None,
            enable_wram_probe=False,
            trigger_reason="test_off",
            image_b64="AAAA",
            current_step=2,
        )
    finally:
        await c_off.aclose()

    assert captured[1]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in captured[1]
