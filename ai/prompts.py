from __future__ import annotations

from typing import Any

from ai.models import QuestState, StepRecord
from emulator.base import WramSnapshot

SYSTEM1_STATIC_RULES = """You are System 1 (Fast Intuition Reflex Engine) playing a GBA Pokémon RPG.
Your job is to evaluate the current game screen rapidly and answer three structured questions simultaneously:
1. `scene`: classify the exact screen mode (`overworld`, `wild_battle`, `trainer_battle`, `dialog`, `menu`, `cutscene_or_title`).
2. `needs_planner`: judge whether System 2 (slow thinking planner) should be awakened because the current `done_when` condition is satisfied, the player is stuck/looping, entered an area not covered by the current sub-goal, entered an important trainer battle, or has critically low HP needing healing/item strategy.
3. `action`: pick the single best GBA button (`UP`, `DOWN`, `LEFT`, `RIGHT`, `A`, `B`, `START`, `SELECT`, `WAIT`) to make immediate progress along the active sub-goal.

Universal GBA Gameplay & UI Rules:
- When an overworld coordinate grid is overlaid, `(0,0)` is the player's current standing tile, `U=(0,-1)`, `D=(0,+1)`, `L=(-1,0)`, `R=(+1,0)`.
- Inspect adjacent tiles visually and walk around solid obstacles (trees, walls, furniture, water, counters, ledges, NPCs) cleanly rather than walking repeatedly into them.
- Title / start screens: press `START` or `A` to enter the game.
- Dialog boxes & info screens: press `A` ONLY while a text box or tutorial page is visibly open on screen; once back in `overworld`, resume moving instead of re-talking to the same NPC.
- Choice boxes & menus (Yes/No prompts, option lists, shops, bags): check where the `▶` cursor currently points and use `UP`/`DOWN` to select the desired option before pressing `A`.
- Character-grid text input keyboards: if the input field is empty, press `A` once to enter a character; once 1+ characters are entered, press `START` (GBA shortcut to `OK`) then `A` to confirm instead of typing endlessly.
- In `wild_battle` or `trainer_battle`, choose effective damaging moves (`A` / D-pad) or heal when HP is critical; avoid pointless status spam.
- Strictly follow the active Walkthrough Chapter and Current Quest State below."""

SYSTEM2_STATIC_RULES = """You are System 2 (Slow Thinking Strategist & Navigator) collaborating with System 1 (a fast zero-output-token Decisions classifier) to play a GBA Pokémon RPG.
You are awakened on demand: cold start, map or party transitions, low confidence, high `needs_planner` probability, movement/UI stagnation, or key trainer battles.
All 12 chapters of the walkthrough are pre-bundled locally offline—rely ONLY on `search_walkthrough` and `read_walkthrough_section` (no external web search).

Dual-Brain Collaboration Workflow on every wakeup:
1. Ground yourself in the attached screenshot, the causal `pre_pos --(action)--> post_pos [OUTCOME]` 8-step trajectory, the wakeup trigger reason, and optional WRAM telemetry. Trust what you see on screen and observed `[BLOCKED]`/`[MOVED]` outcomes over unverified assumptions.
2. Cutscene / `[ANIMATING]` awareness: If recent steps show `[ANIMATING]` (coordinates unchanged while outer screen pixels changed), controls are temporarily locked by a scripted animation—do not diagnose a dead-end wall.
3. Persistence & Phase-Invariance Rule (CRITICAL for System 1 collaboration):
   - Your `QuestState` remains pinned in System 1's static prompt across the next 15-50 frames while System 1 evaluates each frame without long-term memory.
   - NEVER make a transient single-frame instruction like "keep pressing A to finish this dialog" the main `sub_goal`—System 1 already advances open dialog boxes automatically, and leaving "press A" as the sub-goal causes System 1 to keep re-talking to NPCs after the dialog ends!
   - Always write `sub_goal` and `route_hints` describing the actionable `overworld`/`menu` objective once any open dialog or animation ends, anchored to visible on-screen landmarks and relative directions.
   - Always populate `done_when` with a crisp observable completion condition (e.g. map change, party count/HP/badge change, target menu/battle reached) so System 1's `needs_planner` predicate knows exactly when to wake you next.
4. Concise thinking & zero redundant lookups: The complete Markdown of the active chapter is ALREADY loaded below under `ACTIVE WALKTHROUGH CHAPTER`—do NOT call `search_walkthrough` or `read_walkthrough_section` for the current chapter unless switching chapters or searching an unloaded section.
5. ALWAYS call `update_quest_state` before finishing, then write a concise 2-3 sentence summary handing control back to System 1."""


SCENE_CHOICES: list[dict[str, str]] = [
    {
        "value": "overworld",
        "description": "Walking on outdoor route, town, indoor room, gym floor, or cave/forest with no dialog box open.",
    },
    {
        "value": "wild_battle",
        "description": "In battle against a wild Pokémon (wild HP bar and battle menu visible).",
    },
    {
        "value": "trainer_battle",
        "description": "In battle against an NPC trainer, rival, or Gym Leader.",
    },
    {
        "value": "dialog",
        "description": "Text box, NPC speech, battle narration message, or Yes/No prompt awaiting A/B.",
    },
    {
        "value": "menu",
        "description": "Start menu, Bag, Party Pokémon list, Pokédex, shop menu, choice list, or PC interface.",
    },
    {
        "value": "cutscene_or_title",
        "description": "Title screen, intro sequence, text-input/naming keyboard, fade transition, or scripted cutscene.",
    },
]

ACTION_CHOICES: list[dict[str, str]] = [
    {"value": "UP", "description": "Move north 1 tile (`U` = 0,-1) or move menu cursor up."},
    {"value": "DOWN", "description": "Move south 1 tile (`D` = 0,+1) or move cursor down in menus and choice lists."},
    {"value": "LEFT", "description": "Move west 1 tile (`L` = -1,0) or move menu cursor left."},
    {"value": "RIGHT", "description": "Move east 1 tile (`R` = +1,0) or move menu cursor right."},
    {"value": "A", "description": "Confirm, interact with facing NPC/object, advance open dialog, or use selected attack."},
    {"value": "B", "description": "Cancel, close menu, decline prompt, or run/back out."},
    {
        "value": "START",
        "description": "Open/close Start menu, start on title screen, or jump cursor to OK on text-input keyboards.",
    },
    {"value": "SELECT", "description": "Use registered key item or swap move order."},
    {"value": "WAIT", "description": "Advance frames without pressing a button during brief animation/fade."},
]


def build_static_prefix_text(
    rules: str,
    walkthrough_chapter_md: str,
    quest_state: QuestState,
    toc: str | None = None,
) -> str:
    """Build the strictly static/low-frequency leading prefix for >90% Prefix Cache hit rate.

    Layout: `[Fixed System Rules + (Optional TOC) + Active Walkthrough Chapter Markdown + Current QuestState JSON]`.
    This block stays byte-for-byte identical across all System 1 steps until System 2 updates `QuestState`
    or switches chapters.
    """
    parts = [
        "=== SYSTEM RULES ===",
        rules.strip(),
    ]
    if toc:
        parts.extend(["\n=== WALKTHROUGH TABLE OF CONTENTS ===", toc.strip()])
    parts.extend(
        [
            "\n=== ACTIVE WALKTHROUGH CHAPTER ===",
            walkthrough_chapter_md.strip() or "(No walkthrough chapter loaded)",
            "\n=== CURRENT QUEST STATE (SYSTEM 2 PLAN) ===",
            quest_state.to_stable_json(),
        ]
    )
    return "\n".join(parts)


def build_dynamic_tail_text(
    recent_steps: list[StepRecord],
    wram: WramSnapshot | None,
    enable_wram_probe: bool,
    extra_context: str = "",
) -> str:
    """Build the high-frequency trailing incremental context (last 8 steps + lightweight HUD)."""
    window = recent_steps[-8:]
    if window:
        history_block = "\n".join(rec.to_compact_line(include_wram=enable_wram_probe) for rec in window)
    else:
        history_block = "(Cold start — no previous steps yet)"

    hud_line = (
        wram.to_compact_hud()
        if (enable_wram_probe and wram is not None)
        else "PURE-VISION MODE: WRAM memory probe disabled — rely solely on screenshot + recent steps."
    )

    lines = [
        "=== RECENT 8 STEPS ===",
        history_block,
        "\n=== LIVE HUD STATE ===",
        hud_line,
    ]
    if extra_context:
        lines.extend(["\n=== CONTEXT ===", extra_context.strip()])
    lines.append("\nEvaluate the attached current GBA frame now.")
    return "\n".join(lines)


def build_decisions_payload(
    *,
    model: str,
    walkthrough_chapter_md: str,
    quest_state: QuestState,
    recent_steps: list[StepRecord],
    wram: WramSnapshot | None,
    enable_wram_probe: bool,
    image_b64: str,
    vision_detail: str = "high",
    explicit_cache_breakpoint: bool = False,
    prompt_cache_key: str = "",
    legal_actions: list[str] | None = None,
    extra_context: str = "",
) -> dict[str, Any]:
    """Assemble an OpenAI Decisions GA (`POST /v1/decisions`) request body with optimal Prefix Cache ordering."""
    static_text = build_static_prefix_text(
        rules=SYSTEM1_STATIC_RULES,
        walkthrough_chapter_md=walkthrough_chapter_md,
        quest_state=quest_state,
    )
    dynamic_text = build_dynamic_tail_text(
        recent_steps=recent_steps,
        wram=wram,
        enable_wram_probe=enable_wram_probe,
        extra_context=extra_context,
    )

    static_block: dict[str, Any] = {"type": "input_text", "text": static_text}
    if explicit_cache_breakpoint:
        static_block["prompt_cache_breakpoint"] = {"mode": "explicit"}

    action_choices = (
        [c for c in ACTION_CHOICES if c["value"] in set(legal_actions)]
        if legal_actions
        else ACTION_CHOICES
    )
    if len(action_choices) < 2:
        action_choices = ACTION_CHOICES

    payload: dict[str, Any] = {
        "model": model,
        "input": [
            {
                "role": "developer",
                "content": [static_block],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": dynamic_text},
                    {
                        # CRITICAL OpenAI Decisions GA schema: `input_image.image_url` is a plain string!
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_b64}",
                        "detail": vision_detail,
                    },
                ],
            },
        ],
        "questions": [
            {
                "name": "scene",
                "type": "choice",
                "instructions": "Classify the current Pokémon FireRed screen state from the screenshot.",
                "choices": SCENE_CHOICES,
            },
            {
                "name": "needs_planner",
                "type": "predicate",
                "instructions": (
                    "Return true if CURRENT QUEST STATE's `done_when` condition is now satisfied on screen/HUD, "
                    "OR if the agent is stuck/oscillating, entered an area not covered by `sub_goal`, entered "
                    "a major trainer battle, or has critically low HP needing healing strategy."
                ),
            },
            {
                "name": "action",
                "type": "choice",
                "instructions": (
                    "Choose the single best GBA button to advance the current sub-goal safely without "
                    "walking into walls or repeating stuck moves."
                ),
                "choices": action_choices,
            },
        ],
    }

    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key

    return payload


def build_planner_messages(
    *,
    walkthrough_toc: str,
    walkthrough_chapter_md: str,
    quest_state: QuestState,
    recent_steps: list[StepRecord],
    wram: WramSnapshot | None,
    enable_wram_probe: bool,
    trigger_reason: str,
    image_b64: str,
) -> list[dict[str, Any]]:
    """Assemble System 2 Chat Completions messages with Prefix-Cache-friendly static system message first."""
    static_system = build_static_prefix_text(
        rules=SYSTEM2_STATIC_RULES,
        walkthrough_chapter_md=walkthrough_chapter_md,
        quest_state=quest_state,
        toc=walkthrough_toc,
    )
    dynamic_user_text = build_dynamic_tail_text(
        recent_steps=recent_steps,
        wram=wram,
        enable_wram_probe=enable_wram_probe,
        extra_context=(
            f"System 2 Wakeup Trigger: {trigger_reason}\n"
            "Inspect the screenshot, consult the walkthrough via tools if needed, "
            "and call `update_quest_state` with clear next-step navigation instructions."
        ),
    )

    return [
        {"role": "system", "content": static_system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": dynamic_user_text},
                {
                    # Chat Completions multimodal schema uses `type: "image_url"` with nested `{"url": ...}`
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        },
    ]


PLANNER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_walkthrough",
            "description": "Search the local Pokémon FireRed Markdown walkthrough library by keywords (Chinese or English).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords, e.g. '常磐森林 路线', 'Brock Onix', 'Oak Parcel'.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of matching sections to return (1-5).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_walkthrough_section",
            "description": "Read the complete Markdown contents of a specific walkthrough section or chapter ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section_id": {
                        "type": "string",
                        "description": "Section ID (from search results / TOC) or chapter doc_id.",
                    }
                },
                "required": ["section_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_quest_state",
            "description": "Persist the updated structured quest state and immediate navigation notes for System 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chapter_id": {
                        "type": "string",
                        "description": "Active walkthrough chapter doc_id (e.g. '01_pallet_town_start', '03_route2_viridian_forest', '04_pewter_city_brock_gym').",
                    },
                    "main_objective": {
                        "type": "string",
                        "description": "Current overarching progression objective.",
                    },
                    "sub_goal": {
                        "type": "string",
                        "description": "Immediate actionable overworld/menu sub-goal for System 1 over the next 15-50 steps (never just 'press A in dialog').",
                    },
                    "done_when": {
                        "type": "string",
                        "description": "Observable completion condition when System 1 should wake System 2 next (e.g. 'Entered next map/building, party count increased, or target item/badge acquired').",
                    },
                    "route_hints": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered concise directional/landmark instructions.",
                    },
                    "hazards": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Obstacles, traps, low-HP warnings, or stuck avoidance notes.",
                    },
                    "battle_notes": {
                        "type": "string",
                        "description": "Recommended moves, type matchups, or healing thresholds.",
                    },
                },
                "required": ["chapter_id", "main_objective", "sub_goal", "route_hints", "hazards"],
            },
        },
    },
]
