from __future__ import annotations

import asyncio
import base64
import io
import time
from typing import Any, Protocol

import httpx
import numpy as np
from PIL import Image

from adapters.base import PureVisionAdapter
from ai.http_client import ManagedOpenAIClient, create_openai_client
from ai.models import ALL_SCENES, DecisionResult, QuestState, SceneType, StepRecord, TokenUsageMetrics
from ai.prompts import ACTION_CHOICES, SCENE_CHOICES, build_decisions_payload
from config import Settings
from emulator.base import WramSnapshot


def parse_usage_metrics(usage_raw: Any) -> TokenUsageMetrics:
    """Extract normalized token & Prefix Cache metrics across OpenAI Decisions, Chat Completions, and DeepSeek."""
    if usage_raw is None:
        return TokenUsageMetrics()

    if hasattr(usage_raw, "model_dump"):
        data = usage_raw.model_dump()
        extra = getattr(usage_raw, "model_extra", None)
        if isinstance(extra, dict):
            data = {**extra, **data}
    elif isinstance(usage_raw, dict):
        data = usage_raw
    else:
        data = {
            "input_tokens": getattr(usage_raw, "input_tokens", None),
            "prompt_tokens": getattr(usage_raw, "prompt_tokens", None),
            "output_tokens": getattr(usage_raw, "output_tokens", None),
            "completion_tokens": getattr(usage_raw, "completion_tokens", None),
            "total_tokens": getattr(usage_raw, "total_tokens", None),
            "input_tokens_details": getattr(usage_raw, "input_tokens_details", None),
            "prompt_tokens_details": getattr(usage_raw, "prompt_tokens_details", None),
            "prompt_cache_hit_tokens": getattr(usage_raw, "prompt_cache_hit_tokens", None),
        }

    input_tokens = int(data.get("input_tokens") or data.get("prompt_tokens") or 0)
    output_tokens = int(data.get("output_tokens") or data.get("completion_tokens") or 0)
    total_tokens = int(data.get("total_tokens") or (input_tokens + output_tokens))

    cached_tokens = 0
    cache_write_tokens = 0

    def _get_field(obj: Any, name: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)

    in_details = data.get("input_tokens_details")
    prompt_details = data.get("prompt_tokens_details")

    if _get_field(in_details, "cached_tokens") is not None:
        cached_tokens = int(_get_field(in_details, "cached_tokens") or 0)
        cache_write_tokens = int(_get_field(in_details, "cache_write_tokens") or 0)
    elif _get_field(prompt_details, "cached_tokens") is not None:
        cached_tokens = int(_get_field(prompt_details, "cached_tokens") or 0)
        cache_write_tokens = int(_get_field(prompt_details, "cache_write_tokens") or 0)
    elif data.get("prompt_cache_hit_tokens") is not None:
        cached_tokens = int(data.get("prompt_cache_hit_tokens") or 0)

    return TokenUsageMetrics(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        total_tokens=total_tokens,
    )


def normalize_choice_probabilities(raw_probs: Any, legal_values: list[str]) -> dict[str, float]:
    """Normalize both OpenAI GA `[{value, probability}, ...]` and dict `{value: prob}` shapes."""
    probs: dict[str, float] = {val: 0.0 for val in legal_values}

    if isinstance(raw_probs, list):
        for item in raw_probs:
            if isinstance(item, dict) and "value" in item:
                key = str(item["value"])
                probs[key] = max(0.0, float(item.get("probability", 0.0)))
    elif isinstance(raw_probs, dict):
        for k, v in raw_probs.items():
            probs[str(k)] = max(0.0, float(v))

    total = sum(probs.values())
    if total > 0.0:
        probs = {k: round(v / total, 6) for k, v in probs.items()}
    return probs


class BaseDecisionsClient(Protocol):
    async def decide(
        self,
        *,
        walkthrough_chapter_md: str,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        image_b64: str,
        legal_actions: list[str] | None = None,
        extra_context: str = "",
        enable_walkthrough: bool = True,
    ) -> DecisionResult: ...

    async def aclose(self) -> None: ...


class DecisionsClient:
    """System 1 Fast Intuition Executor calling OpenAI Decisions GA (`POST {DECISIONS_BASE_URL}/decisions`)."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.managed: ManagedOpenAIClient = create_openai_client(
            base_url=settings.decisions_base_url,
            api_key=settings.decisions_api_key,
            timeout=30.0,
            transport=transport,
        )
        self.last_payload: dict[str, Any] | None = None

    async def decide(
        self,
        *,
        walkthrough_chapter_md: str,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        image_b64: str,
        legal_actions: list[str] | None = None,
        extra_context: str = "",
        enable_walkthrough: bool = True,
    ) -> DecisionResult:
        payload = build_decisions_payload(
            model=self.settings.decisions_model,
            walkthrough_chapter_md=walkthrough_chapter_md if enable_walkthrough else "",
            quest_state=quest_state,
            recent_steps=recent_steps,
            wram=wram,
            enable_wram_probe=enable_wram_probe,
            image_b64=image_b64,
            vision_detail=self.settings.vision_detail,
            explicit_cache_breakpoint=self.settings.decisions_explicit_cache_breakpoint,
            prompt_cache_key=self.settings.decisions_prompt_cache_key,
            legal_actions=legal_actions,
            extra_context=extra_context,
            enable_walkthrough=enable_walkthrough,
            player_name=self.settings.player_name,
        )
        self.last_payload = payload

        t0 = time.perf_counter()
        raw = await self.managed.client.post("/decisions", body=payload, cast_to=object)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data: dict[str, Any] = raw if isinstance(raw, dict) else {}
        return self._parse_response(data, latency_ms=latency_ms, legal_actions=legal_actions)

    def _parse_response(
        self,
        data: dict[str, Any],
        latency_ms: float,
        legal_actions: list[str] | None = None,
    ) -> DecisionResult:
        answers: list[dict[str, Any]] = list(data.get("answers") or [])
        by_name: dict[str, dict[str, Any]] = {}
        for idx, ans in enumerate(answers):
            if not isinstance(ans, dict):
                continue
            name = ans.get("name") or (["scene", "needs_planner", "action"][idx] if idx < 3 else f"q{idx}")
            by_name[str(name)] = ans

        refused: list[str] = []
        scene_legal = [c["value"] for c in SCENE_CHOICES]
        action_legal = legal_actions or [c["value"] for c in ACTION_CHOICES]

        # 1. Scene answer
        scene_ans = by_name.get("scene", {})
        scene: SceneType = "overworld"
        scene_conf = 0.0
        scene_probs: dict[str, float] = {k: 0.0 for k in scene_legal}
        if scene_ans.get("type") == "refusal":
            refused.append("scene")
        elif scene_ans:
            raw_choice = str(scene_ans.get("choice", "overworld"))
            if raw_choice in ALL_SCENES:
                scene = raw_choice  # type: ignore[assignment]
            scene_conf = float(scene_ans.get("confidence", 0.0))
            scene_probs = normalize_choice_probabilities(scene_ans.get("probabilities"), scene_legal)

        # 2. Needs planner predicate
        planner_ans = by_name.get("needs_planner", {})
        needs_planner_prob = 0.0
        if planner_ans.get("type") == "refusal":
            refused.append("needs_planner")
            needs_planner_prob = 1.0
        elif planner_ans:
            needs_planner_prob = max(0.0, min(1.0, float(planner_ans.get("probability", 0.0))))

        # 3. Action choice
        action_ans = by_name.get("action", {})
        action = "WAIT"
        action_conf = 0.0
        action_probs: dict[str, float] = {k: 0.0 for k in action_legal}
        if action_ans.get("type") == "refusal":
            refused.append("action")
            needs_planner_prob = max(needs_planner_prob, 1.0)
        elif action_ans:
            action = str(action_ans.get("choice", "WAIT")).upper()
            action_conf = float(action_ans.get("confidence", 0.0))
            action_probs = normalize_choice_probabilities(action_ans.get("probabilities"), action_legal)
            if action not in action_probs and action_probs:
                action = max(action_probs.items(), key=lambda kv: kv[1])[0]

        usage = parse_usage_metrics(data.get("usage"))

        return DecisionResult(
            scene=scene,
            scene_confidence=scene_conf,
            scene_probabilities=scene_probs,
            needs_planner_prob=needs_planner_prob,
            action=action,
            action_confidence=action_conf,
            action_probabilities=action_probs,
            refused_questions=refused,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            model=str(data.get("model") or self.settings.decisions_model),
            raw_answers=answers,
        )

    async def aclose(self) -> None:
        await self.managed.aclose()


class MockDecisionsClient:
    """Zero-API-key deterministic System 1 simulator for `--mock` preview & automated testing.

    Generates realistic probability distributions, confidence dips on new areas/obstacles,
    and simulated >92% Prefix Cache hit metrics once the static prefix warms up.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._call_count = 0
        self._last_prefix_hash = ""
        self.last_payload: dict[str, Any] | None = None

    async def decide(
        self,
        *,
        walkthrough_chapter_md: str,
        quest_state: QuestState,
        recent_steps: list[StepRecord],
        wram: WramSnapshot | None,
        enable_wram_probe: bool,
        image_b64: str,
        legal_actions: list[str] | None = None,
        extra_context: str = "",
        enable_walkthrough: bool = True,
    ) -> DecisionResult:
        payload = build_decisions_payload(
            model="mock-gpt-6-luna",
            walkthrough_chapter_md=walkthrough_chapter_md if enable_walkthrough else "",
            quest_state=quest_state,
            recent_steps=recent_steps,
            wram=wram,
            enable_wram_probe=enable_wram_probe,
            image_b64=image_b64,
            legal_actions=legal_actions,
            extra_context=extra_context,
            enable_walkthrough=enable_walkthrough,
            player_name=self.settings.player_name,
        )
        self.last_payload = payload

        self._call_count += 1
        t0 = time.perf_counter()
        await asyncio.sleep(0.015)

        action_legal = legal_actions or [c["value"] for c in ACTION_CHOICES]
        scene_legal = [c["value"] for c in SCENE_CHOICES]

        # Heuristic navigation for MockGbaEmulator maps (Pallet -> Route 1 -> Viridian Forest -> Pewter Gym)
        scene: SceneType = "overworld"
        best_action = "UP"
        confidence = 0.86
        needs_planner = 0.12

        if wram is not None and wram.in_game:
            mname = wram.map_name
            x, y = wram.x, wram.y
            # Detect Pewter Gym Brock encounter square (7, 4) facing Brock at (7, 3)
            if mname == "Pewter Gym":
                if x == 7 and y <= 4:
                    if "Boulder" not in wram.badges:
                        best_action = "A"
                        scene = "trainer_battle" if (recent_steps and recent_steps[-1].action == "A") else "overworld"
                        confidence = 0.78 if scene == "overworld" else 0.84
                        needs_planner = 0.68 if (recent_steps and recent_steps[-1].scene != "trainer_battle" and scene == "trainer_battle") else 0.18
                    else:
                        best_action = "DOWN"
                        confidence = 0.74
                elif x < 7:
                    best_action = "RIGHT"
                    confidence = 0.83
                elif x > 7:
                    best_action = "LEFT"
                    confidence = 0.83
                else:
                    best_action = "UP"
                    confidence = 0.88
            else:
                # Navigate toward northern warp exit at (7, 0) while sidestepping center walls
                if x < 7:
                    best_action = "RIGHT"
                    confidence = 0.82
                elif x > 7:
                    best_action = "LEFT"
                    confidence = 0.82
                else:
                    best_action = "UP"
                    confidence = 0.89

                # If previous move failed to change position (`prev.wram == last.wram`), drop confidence & sidestep
                if len(recent_steps) >= 2:
                    last = recent_steps[-1]
                    prev = recent_steps[-2]
                    if (
                        last.wram
                        and prev.wram
                        and last.wram.map_key == prev.wram.map_key
                        and (last.wram.x, last.wram.y) == (prev.wram.x, prev.wram.y)
                        and last.action in {"UP", "DOWN", "LEFT", "RIGHT"}
                    ):
                        best_action = "RIGHT" if x <= 7 else "LEFT"
                        confidence = 0.31
                        needs_planner = 0.66
        else:
            # 100% Pure-Screen simulator heuristics (classify attached PNG frame directly without WRAM!)
            vis_scene = "overworld"
            try:
                raw_png = base64.b64decode(image_b64)
                pil = Image.open(io.BytesIO(raw_png)).convert("RGB")
                if pil.size != (240, 160):
                    pil = pil.resize((240, 160), Image.Resampling.NEAREST)
                vis_scene = PureVisionAdapter().classify_scene(np.asarray(pil, dtype=np.uint8), None)
            except Exception:
                vis_scene = "overworld"

            if vis_scene == "battle":
                scene = "trainer_battle"
                best_action = "A"
                confidence = 0.86
                needs_planner = 0.14
            elif vis_scene == "dialog":
                scene = "dialog"
                best_action = "A"
                confidence = 0.88
                needs_planner = 0.10
            elif vis_scene == "menu":
                scene = "menu"
                best_action = "B"
                confidence = 0.80
                needs_planner = 0.15
            elif vis_scene == "title":
                scene = "cutscene_or_title"
                best_action = "START"
                confidence = 0.82
                needs_planner = 0.12
            else:
                scene = "overworld"
                best_action = "UP"
                confidence = 0.89
                needs_planner = 0.12
                if recent_steps and recent_steps[-1].outcome == "BLOCKED":
                    best_action = "RIGHT"
                    confidence = 0.31
                    needs_planner = 0.66

        # Construct realistic softmax-like probability distribution across actions
        weights: dict[str, float] = {a: 0.015 for a in action_legal}
        if best_action in weights:
            weights[best_action] = confidence
        alt_map = {"UP": "LEFT", "DOWN": "RIGHT", "LEFT": "UP", "RIGHT": "UP", "A": "B", "B": "A", "START": "A"}
        alt = alt_map.get(best_action, "A")
        if alt in weights and alt != best_action:
            weights[alt] = max(0.05, (1.0 - confidence) * 0.45)
        action_probs = normalize_choice_probabilities(weights, action_legal)

        scene_weights = {s: 0.02 for s in scene_legal}
        scene_weights[scene] = 0.90
        scene_probs = normalize_choice_probabilities(scene_weights, scene_legal)

        # Simulate realistic Prefix Cache warm-up vs >92% cached prefix hit
        static_text = payload["input"][0]["content"][0]["text"]
        prefix_sig = f"{len(static_text)}:{hash(static_text)}"
        static_tok = max(2400, len(static_text))
        tail_tok = 160  # compact dynamic history + 240x160 PNG tokens
        input_tok = static_tok + tail_tok
        cached_tok = static_tok if prefix_sig == self._last_prefix_hash else 0
        self._last_prefix_hash = prefix_sig

        latency_ms = (time.perf_counter() - t0) * 1000.0 + 38.0
        return DecisionResult(
            scene=scene,
            scene_confidence=0.90,
            scene_probabilities=scene_probs,
            needs_planner_prob=needs_planner,
            action=best_action,
            action_confidence=confidence,
            action_probabilities=action_probs,
            latency_ms=round(latency_ms, 2),
            usage=TokenUsageMetrics(
                input_tokens=input_tok,
                output_tokens=0,
                cached_tokens=cached_tok,
                cache_write_tokens=0 if cached_tok else static_tok,
                total_tokens=input_tok,
            ),
            model="mock-gpt-6-luna",
        )

    async def aclose(self) -> None:
        return None
