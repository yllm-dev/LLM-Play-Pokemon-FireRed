from __future__ import annotations

from typing import Any

from ai.models import QuestState, StepRecord
from emulator.base import WramSnapshot

SYSTEM1_STATIC_RULES = """You are System 1 (Fast Intuition Reflex Engine) playing GBA Pokémon FireRed (宝可梦 火红).
Your job is to evaluate the current game screen rapidly and answer three structured questions simultaneously:
1. `scene`: classify the exact screen mode (`overworld`, `wild_battle`, `trainer_battle`, `dialog`, `menu`, `cutscene_or_title`).
2. `needs_planner`: judge whether System 2 (slow thinking planner) should be awakened because the player is stuck/looping, entered a new area/building not covered by the current sub-goal, entered an important Rival/Gym Leader battle, has critically low HP needing healing/item strategy, or just completed the current sub-goal.
3. `action`: pick the single best GBA button (`UP`, `DOWN`, `LEFT`, `RIGHT`, `A`, `B`, `START`, `SELECT`, `WAIT`) to make immediate progress along the active sub-goal.

Spatial & Gameplay Rules (including Simplified Chinese FireRed UI):
- When an overworld coordinate grid is overlaid, `(0,0)` is the player's current standing tile, `U=(0,-1)`, `D=(0,+1)`, `L=(-1,0)`, `R=(+1,0)`.
- Never walk repeatedly into trees, walls, furniture, water, counters, or NPCs; step around obstacles cleanly.
- Title screen (喷火龙封面 / PRESS START): press `START`. Main menu (`从头开始` / `继续游戏`): press `A`.
- Blue FireRed Controls Tutorial screens (`操作说明 / 按键帮助`): press `A` to advance pages.
- CRITICAL Naming Keyboard Anti-Loop Rule (`你的名字？` / `输入名字` with `A B C...` grid and bottom-right yellow `OK [START▶]`):
  * If the name field is empty (`_______`), press `A` ONCE to type a letter.
  * As soon as 1+ characters appear (`▶ A______`) and the red cursor is on the letters, press `START` to jump the cursor directly to bottom-right yellow `OK`, then on the next frame press `A` to confirm! NEVER spam `A` endlessly on the keyboard!
  * On preset name choice lists (e.g. Rival naming `自己决定 / 小茂 / 小绿`), press `DOWN` then `A` to pick a preset name immediately.
- In `dialog` or `cutscene_or_title`, press `A` to advance cleanly.
- In `wild_battle` or `trainer_battle`, press `A` to confirm `战斗 (FIGHT)` and use super-effective damaging moves; avoid pointless status spam.
- Strictly follow the active Walkthrough Chapter and Current Quest State below."""

SYSTEM2_STATIC_RULES = """You are System 2 (Slow Thinking Strategist & Navigator) for a GBA Pokémon FireRed (宝可梦 火红 简体中文版) autonomous player.
You are awakened ONLY when System 1 needs strategic planning: cold start, new map arrival, low action confidence, high `needs_planner` probability, movement stuck/oscillation, or a key Gym Leader / Rival battle.
All 12 chapters of the complete FireRed walkthrough (Pallet Town through all 8 Gym Badges, Sevii Islands, Victory Road, and Indigo Plateau Champion) are pre-bundled locally offline—rely ONLY on `search_walkthrough` and `read_walkthrough_section` (no external web search).

Workflow on every wakeup:
1. Inspect the current game screenshot (Chinese UI), recent 8-step trajectory, wakeup trigger reason, and optional WRAM telemetry.
2. Cutscene / `[ANIMATING]` awareness: If recent steps show `[ANIMATING]` (coordinates unchanged while outer screen pixels changed) or immediately follow an exclamation `!` / NPC trigger, player controls are temporarily locked by a scripted cutscene—do NOT diagnose a dead-end wall; instruct System 1 to press `A` or `WAIT` until the cutscene finishes.
3. Concise thinking & zero redundant lookups: Keep thinking focused and concise (avoid lengthy enumerations). The complete Markdown of the active chapter is ALREADY loaded below under `ACTIVE WALKTHROUGH CHAPTER`—do NOT call `search_walkthrough` or `read_walkthrough_section` for the current chapter unless you are switching to a different area/chapter or looking up an unloaded puzzle/boss.
4. ALWAYS call `update_quest_state` before finishing so System 1 receives an updated, concise, actionable `QuestState` (short-term sub-goal, concrete directional/coordinate route hints, hazards, and battle notes).
5. After updating `QuestState`, write a brief 2-3 sentence Chinese/bilingual summary handing control back to System 1."""


SCENE_CHOICES: list[dict[str, str]] = [
    {
        "value": "overworld",
        "description": "Walking on outdoor route, town, indoor room, gym floor, or forest with no dialog box open.",
    },
    {
        "value": "wild_battle",
        "description": "In battle against a wild Pokémon (wild HP bar and battle menu visible).",
    },
    {
        "value": "trainer_battle",
        "description": "In battle against an NPC trainer, rival, or Gym Leader (e.g. Brock).",
    },
    {
        "value": "dialog",
        "description": "Text box, NPC speech, battle narration message, or Yes/No prompt awaiting A/B.",
    },
    {
        "value": "menu",
        "description": "Start menu, Bag, Party Pokémon list, Pokédex, shop menu, or PC interface.",
    },
    {
        "value": "cutscene_or_title",
        "description": "Title screen, Prof. Oak intro, naming screen, fade transition, or scripted cutscene.",
    },
]

ACTION_CHOICES: list[dict[str, str]] = [
    {"value": "UP", "description": "Move north 1 tile (`U` = 0,-1) or move menu cursor up."},
    {"value": "DOWN", "description": "Move south 1 tile (`D` = 0,+1) or move menu cursor down."},
    {"value": "LEFT", "description": "Move west 1 tile (`L` = -1,0) or move menu cursor left."},
    {"value": "RIGHT", "description": "Move east 1 tile (`R` = +1,0) or move menu cursor right."},
    {"value": "A", "description": "Confirm, interact with facing NPC/object, advance dialog, or use selected attack."},
    {"value": "B", "description": "Cancel, close menu, decline prompt, or run/back out."},
    {"value": "START", "description": "Open/close Start menu or press Start on title screen."},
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
                    "Return true if the agent is stuck/oscillating, entered a new town/route/gym not covered "
                    "by the current sub-goal, entered a key Rival/Gym Leader battle, has critically low HP "
                    "needing healing strategy, or just finished the current short-term sub-goal."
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
                        "description": "Immediate short-term sub-goal for System 1 over the next 10-30 steps.",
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
