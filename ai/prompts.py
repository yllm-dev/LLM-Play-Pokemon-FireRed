from __future__ import annotations

from typing import Any

from ai.models import CampaignPlan, QuestState, StepRecord
from emulator.base import WramSnapshot

GBA_WORLD_COMMON_SENSE_PRIMER = """Universal GBA Pokémon Visual & Gameplay Common Sense (Beginner's Manual, applies across all Gen 3 titles):
- Building Exteriors & Landmarks:
  - Pokémon Center (Hospital): Red/orange rounded roof with `POKé` sign. Inside: Nurse at center counter heals full party HP/PP/status for free (face counter from south, press `A`, confirm Yes); PC sits to the right of counter.
  - Poké Mart (Shop): Blue roof with `MART` sign. Inside: face left counter clerk across desk and press `A` to buy/sell items.
  - Pokémon Gym: Large hall with `GYM` sign/plaque outside and twin statues flanking indoor entrance; Gym Leader stands at the deepest back platform.
  - Houses / Labs & Signposts: Wooden or metal signs beside doors/crossroads identify buildings & routes (stand south facing `UP` + `A` to read).
- Doors, Exit Mats, Stairs & Cave Entrances:
  - Indoor Exit Mats: Colored/patterned rectangular doormats along the bottom (south) wall exit the building. CRITICAL: stepping ONTO the mat tile alone rarely warps—you must press `DOWN` ONE MORE TIME while standing on the mat to exit!
  - Outdoor Doors: Walk `UP` directly onto a building's dark door tile to enter.
  - Indoor Stairs: Step into the open stair-mouth direction (often side-entry `LEFT`/`RIGHT` or vertical `UP`/`DOWN`, never pushing into the wall/railing behind stairs).
  - Cave Mouths / Gatehouses: Dark rock archways and gate corridors warp on contact.
- Terrain, Items & NPCs:
  - Light-green floor/dirt paths = safe walkway; dark-green tufted tall grass = wild Pokémon encounters.
  - Brown cliff ledges with bottom shadow = 1-way jump (press in shadow direction, usually `DOWN`, leaps 2 tiles; impassable going `UP`).
  - Ground Poké Ball sprites = collectible items/TMs (solid tile—stand adjacent facing it and press `A`).
  - Trainers challenge if you cross their facing line-of-sight (`!`); walking behind them avoids combat. Counter NPCs respond across 1-tile desks.
- 3-Page Character Naming Keyboard (`你的名字？` / Naming Screen):
  - Preferred tool: call `enter_text(text="<exact target name>")` so the Mechanical Harness visually tracks the live cursor bracket & page tint, clears stray letters with `B`, switches pages with `SELECT`, and submits cleanly via `START -> A`.
  - Actual grid is **4 rows × 8 character columns + col 8 right button panel (`SELECT`/`B`/`OK`)**, and **WRAPS AROUND** on all edges (NEVER spam `LEFT`/`UP` to "clamp" to `(0,0)`!).
  - Page 0 Uppercase (blue panel, default) & Page 1 Lowercase (tan panel):
    - Row 0: (0,0)=A/a (0,1)=B/b (0,2)=C/c (0,3)=D/d (0,4)=E/e (0,5)=F/f (0,6)=SPACE (0,7)=.
    - Row 1: (1,0)=G/g (1,1)=H/h (1,2)=I/i (1,3)=J/j (1,4)=K/k (1,5)=L/l (1,6)=SPACE (1,7)=,
    - Row 2: (2,0)=M/m (2,1)=N/n (2,2)=O/o (2,3)=P/p (2,4)=Q/q (2,5)=R/r (2,6)=S/s (2,7)=SPACE
    - Row 3: (3,0)=T/t (3,1)=U/u (3,2)=V/v (3,3)=W/w (3,4)=X/x (3,5)=Y/y (3,6)=Z/z (3,7)=SPACE
  - Page 2 Digits/Symbols (green panel, 4×6): Row 0 `0 1 2 3 4`, Row 1 `5 6 7 8 9`, Row 2 `! ? ♂ ♀ / -`.
  - Keys: `SELECT` cycles `Upper(blue) -> Lower(tan) -> Digits(green) -> Upper`; `A` enters highlighted char; `B` deletes last char; `START` jumps cursor to `OK` (then `A` submits; if already on `OK`, `LEFT` returns to the character grid)."""

SYSTEM1_STATIC_RULES = """You are System 1 (Fast Intuition Reflex & Sentinel Engine) playing a tile-based GBA RPG.
Your job is to evaluate the current game screen rapidly and answer three structured questions simultaneously:
1. `scene`: classify the exact screen mode (`overworld`, `wild_battle`, `trainer_battle`, `dialog`, `menu`, `cutscene_or_title`).
2. `needs_planner`: judge whether System 2 (Tactical Agent) should be awakened because the current `done_when` condition is satisfied, the player is stuck/looping, entered an area not covered by the current sub-goal, entered an important trainer battle, opened a Player naming keyboard, or has critically low HP needing healing/item strategy.
3. `action`: pick the single best GBA button (`UP`, `DOWN`, `LEFT`, `RIGHT`, `A`, `B`, `START`, `SELECT`, `WAIT`) to make immediate progress along the active sub-goal.

Universal GBA Gameplay & Visual Affordance Rules:
- When an overworld grid is overlaid, `(0,0)` is the player's standing tile (feet), `U=(0,-1)`, `D=(0,+1)`, `L=(-1,0)`, `R=(+1,0)`.
  - Visual affordances painted on the grid: green dot = visited walkable floor; red `Ux/Dx/Lx/Rx` or crimson border = confirmed solid wall/obstacle (do NOT push into it); amber `~` = transient NPC block; violet `W` = known doorway/stairs warp tile (do NOT re-enter unintentionally).
  - Note 2.5D top-down depth: tall character heads and furniture/bookcase roofs visually overlap the row above their solid base.
- Title / start screens: press `START` or `A` to enter the game.
- Dialog boxes & info screens: press `A` ONLY while a text box or tutorial page is visibly open on screen; once back in `overworld`, resume moving instead of re-talking to the same NPC.
- Choice boxes & menus (Yes/No prompts, option lists, shops, bags): check where the `▶` cursor currently points and use `UP`/`DOWN` to select the desired option before pressing `A`. On Yes/No or cancelable prompts, pressing `B` directly declines/selects No in 1 step.
- Temporal Progress Check: compare step numbers in `RECENT 8 STEPS` against `CURRENT QUEST STATE.updated_at_step`—any `#step > updated_at_step` with `[VISUAL_ADVANCE]` or `[MOVED]` has ALREADY executed under the active plan.
- Character-grid Naming Keyboards:
  - When naming the **Player** (`你的名字？` / `YOUR NAME?` with the player sprite) and the input slots do NOT yet display the exact `Configured Player Name` below: ALWAYS set `needs_planner = true` and pick `action = "WAIT"` so System 2 wakes immediately and spells the exact name cleanly via `press_buttons` without disturbing the `(0,0)` cursor!
  - Never press `START` blindly on an empty Player naming field. Once the confirmation prompt (`是/否` / `Yes/No`) asks if the configured player name is correct, press `A` to confirm Yes.
  - On Rival preset-name menus (`他叫什么名字？`) pick a preset option (`DOWN` then `A`); on optional Pokémon nickname prompts decline (`B` / No).
- In `wild_battle` or `trainer_battle`, pick effective damaging moves (`A` / D-pad) or heal when HP is critical; avoid pointless status spam."""

SYSTEM2_STATIC_RULES = """You are the Tactical Agent (System 2 Short-Horizon Planner & Harness Controller) playing a tile-based GBA RPG.
You collaborate with:
- A deterministic **Mechanical Harness** (`navigate_to`, `explore_frontier`, `enter_text`, `press_buttons`, `advance_dialog`) that executes smooth multi-step A* paths, closed-loop visual text entry, and atomic button macros on the 60Hz GBA clock without per-tile latency, auto-rerouting around newly discovered walls and interrupting immediately on warps, choice boxes, or battles.
- **System 1 Sentinel** (fast Decisions classifier) that handles freeform reactive frames and wakes you at real decision boundaries.
- **Strategic Director** (long-horizon macro strategist) whose current `CAMPAIGN PLAN` guides your team, grinding, catching, and milestone priorities.

Core Operating Principles (Screen-Only + Controller-Only Iron Law):
1. You perceive ONLY the GBA screen pixels and pure-screen visual odometry (`ASCII TOPOLOGICAL MAP`: `@`=player, `.`=visited floor, `#`=solid wall, `~`=temporary NPC, `W`=known warp/door, `?`=unknown) plus the `pre_pos --(action)--> post_pos [OUTCOME]` trajectory. You NEVER read game RAM.
2. **Use Mechanical Harness Skills instead of micro-managing individual steps in prose!**
   - **Overworld movement to a visible tile**: simply read the screen-relative `(dx, dy)` offset right off the `(0,0)` grid overlay on the screenshot (e.g. stairs 4 tiles right and 2 tiles up -> `navigate_to(dx=4, dy=-2, allow_warp_at_goal=True)`), OR pass local visual-map `(target_x, target_y)` read off the `ASCII TOPOLOGICAL MAP` to return to an off-screen door/landmark!
     - Set `allow_warp_at_goal=True` ONLY when intentionally stepping onto a stairs/doorway warp tile. Otherwise leave `False` so A* guarantees zero accidental door re-entry!
     - Remember indoor south-wall exit mats: after reaching the mat tile, step `DOWN` once more off the mat (`press_buttons(["DOWN"])` or `allow_warp_at_goal=True` on the exit step) to leave the building!
     - Never invent off-screen coordinates by guessing! If the target exit or landmark is off-screen / unmapped (`?`), call `explore_frontier(preferred_direction=...)` to map toward it smoothly.
   - **Player Naming / Text-Entry Keyboards (`你的名字？` / `YOUR NAME?`)**: ALWAYS call **`enter_text(text="<exact Configured Player Name>", clear_existing=True, submit=True)`**! The Mechanical Harness visually tracks the live cursor bracket & keyboard page color on every frame, clears any wrong letters with `B`, switches pages with `SELECT`, and submits cleanly via `START -> A`. Never hand-count D-pad macros or spam `LEFT`/`UP` (the keyboard wraps around!). Do NOT queue extra `press_buttons` or `advance_dialog` in the same turn—call `update_quest_state` and finish your turn so the Harness executes and shows you the confirmation screen.
   - **Menus, Yes/No prompts, Shops, Party Reordering**: execute multi-button UI maneuvers atomically via `press_buttons(buttons=[...])`. For **Rival** naming preset menus (`他叫什么名字？`), select a preset rival name (e.g. `press_buttons(["DOWN", "A"])`) rather than reusing the player's name; decline optional Pokémon nickname prompts (`press_buttons(["B"])`).
   - **Plain multi-page narration dialogs**: call `advance_dialog(max_steps=10)` so the Harness smoothly presses `A` until dialog ends or a choice prompt stops the UI.
   - You may chain 1–3 skills in one turn (e.g. `navigate_to` adjacent to an NPC + `press_buttons(["UP", "A"])`).
3. **Cutscene / `[ANIMATING]` awareness**: if recent steps show `[ANIMATING]`, controls are temporarily locked by a scripted animation—do not misdiagnose a dead-end wall.
4. **Episodic Memory (`record_memory_note`)**: whenever you discover an important fact (locked door, dead end, gym type, wild Pokémon area, trainer blocking a route, shop inventory), persist a short note via `record_memory_note` so future turns (and pure-memory `--no-walkthrough` runs!) never repeat the same exploration mistake.
5. **Strategic Escalation (`escalate_to_director`)**: if your party is underleveled, repeatedly blacking out, lacking type coverage for an upcoming boss, or missing key items/HMs, call `escalate_to_director(reason)` so the Strategic Director updates the macro `CampaignPlan`.
6. **Fallback `QuestState` discipline**: ALWAYS call `update_quest_state` with a phase-invariant `sub_goal` and crisp `done_when` condition (never a transient single-frame instruction like "press DOWN then A") so System 1 remains aligned after your mechanical skills finish.
7. Concise thinking & zero redundant lookups: if `ACTIVE WALKTHROUGH CHAPTER` is already loaded below, do NOT redundantly search/read that same chapter unless switching chapters or querying mechanics reference docs."""

DIRECTOR_STATIC_RULES = """You are the Strategic Director (Long-Horizon RPG Campaign Planner) overseeing an autonomous GBA RPG agent.
You are invoked only at macro inflection points: new badges, party blackouts, major party shifts, or when the Tactical Agent calls `escalate_to_director`.

Your responsibility is high-level campaign mastery—NOT tile-by-tile movement:
1. Evaluate party species, levels, HP/status, badges, money, current location, and episodic `WorldMemory` notes.
2. Consult reference mechanics (Gen 3 type chart, Physical/Special split, catching/HM discipline) and available guides (if walkthrough mode is enabled) when making strategic calls.
3. Decide concrete macro priorities and persist them via `update_campaign_plan`:
   - `milestone_goal`: next major progression milestone (next gym, key dungeon, key item, or league battle).
   - `lead_pokemon`: which party member should be placed in Slot 1 to gain XP or lead with type advantage.
   - `target_level`: minimum recommended level for the lead/core party before challenging the next major boss (direct Tactical Agent to grind in wild grass/trainers if underleveled!).
   - `catch_targets`: specific Pokémon types/roles worth catching to cover team weaknesses or carry low-power HMs without polluting core move slots.
   - `resource_notes`: healing, antidote/potion/Poké Ball restock reminders, or move/HM cautions.
   - `current_directive`: clear 1–2 sentence strategic directive for the Tactical Agent right now.
4. Optionally record durable lessons via `record_memory_note(scope="campaign", ...)` and finish with a crisp 2-sentence strategic brief."""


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
    enable_walkthrough: bool = True,
    campaign_plan: CampaignPlan | None = None,
    player_name: str = "jasl",
) -> str:
    """Build the strictly static/low-frequency leading prefix for >90% Prefix Cache hit rate.

    Universal GBA visual common sense & Player Profile remain active even when `enable_walkthrough=False`
    (since beginner manual basics are not plot spoilers), while story walkthrough TOC & chapters are omitted.
    """
    clean_name = (player_name or "jasl").strip()[:7] or "jasl"
    parts = [
        "=== SYSTEM RULES ===",
        rules.strip(),
        "\n=== UNIVERSAL GBA COMMON SENSE & PLAYER PROFILE ===",
        f'Configured Player Name (exact case-sensitive target for Player naming screen ONLY): "{clean_name}"',
        GBA_WORLD_COMMON_SENSE_PRIMER.strip(),
    ]
    if enable_walkthrough:
        if toc:
            parts.extend(["\n=== REFERENCE & WALKTHROUGH TABLE OF CONTENTS ===", toc.strip()])
        parts.extend(
            [
                "\n=== ACTIVE WALKTHROUGH CHAPTER ===",
                walkthrough_chapter_md.strip() or "(No walkthrough chapter loaded)",
            ]
        )
    else:
        parts.extend(
            [
                "\n=== KNOWLEDGE MODE ===",
                "PURE EXPLORATION MODE (Story walkthrough disabled): rely on universal GBA common sense above, "
                "visual observation, ASCII topological memory, and episodic notes recorded during play.",
            ]
        )
    if campaign_plan is not None:
        parts.extend(
            [
                "\n=== STRATEGIC CAMPAIGN PLAN (DIRECTOR) ===",
                campaign_plan.to_compact_text(),
            ]
        )
    parts.extend(
        [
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
        else "SCREEN-ONLY + CONTROLLER-ONLY MODE (Zero RAM access): perceive exclusively from screenshot, grid overlay, and Visual Odometry below."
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
    enable_walkthrough: bool = True,
    player_name: str = "jasl",
) -> dict[str, Any]:
    """Assemble an OpenAI Decisions GA (`POST /v1/decisions`) request body with optimal Prefix Cache ordering."""
    static_text = build_static_prefix_text(
        rules=SYSTEM1_STATIC_RULES,
        walkthrough_chapter_md=walkthrough_chapter_md,
        quest_state=quest_state,
        enable_walkthrough=enable_walkthrough,
        player_name=player_name,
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
                "instructions": "Classify the current GBA RPG screen state from the screenshot.",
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
    extra_context: str = "",
    enable_walkthrough: bool = True,
    campaign_plan: CampaignPlan | None = None,
    player_name: str = "jasl",
) -> list[dict[str, Any]]:
    """Assemble System 2 Tactical Agent messages with Prefix-Cache-friendly static system message first."""
    static_system = build_static_prefix_text(
        rules=SYSTEM2_STATIC_RULES,
        walkthrough_chapter_md=walkthrough_chapter_md,
        quest_state=quest_state,
        toc=walkthrough_toc if enable_walkthrough else None,
        enable_walkthrough=enable_walkthrough,
        campaign_plan=campaign_plan,
        player_name=player_name,
    )
    ctx_lines = [
        f"Tactical Wakeup Trigger: {trigger_reason}",
        "Inspect the screenshot + ASCII topological map, dispatch appropriate mechanical skills "
        "(`navigate_to`, `explore_frontier`, `press_buttons`, `advance_dialog`), and call `update_quest_state`.",
    ]
    if extra_context.strip():
        ctx_lines.append(extra_context.strip())
    dynamic_user_text = build_dynamic_tail_text(
        recent_steps=recent_steps,
        wram=wram,
        enable_wram_probe=enable_wram_probe,
        extra_context="\n".join(ctx_lines),
    )

    return [
        {"role": "system", "content": static_system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": dynamic_user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        },
    ]


def build_director_messages(
    *,
    walkthrough_toc: str,
    campaign_plan: CampaignPlan,
    quest_state: QuestState,
    recent_steps: list[StepRecord],
    wram: WramSnapshot | None,
    enable_wram_probe: bool,
    trigger_reason: str,
    image_b64: str,
    world_summary: str = "",
    enable_walkthrough: bool = True,
    player_name: str = "jasl",
) -> list[dict[str, Any]]:
    """Assemble Strategic Director messages for infrequent macro-campaign planning."""
    clean_name = (player_name or "jasl").strip()[:7] or "jasl"
    sys_parts = [
        "=== STRATEGIC DIRECTOR RULES ===",
        DIRECTOR_STATIC_RULES.strip(),
        f'\nPlayer Trainer Name: "{clean_name}"',
    ]
    if enable_walkthrough and walkthrough_toc:
        sys_parts.extend(["\n=== AVAILABLE REFERENCE & WALKTHROUGH INDEX ===", walkthrough_toc.strip()])
    sys_parts.extend(
        [
            "\n=== CURRENT CAMPAIGN PLAN ===",
            campaign_plan.model_dump_json(indent=2),
            "\n=== CURRENT TACTICAL QUEST STATE ===",
            quest_state.to_stable_json(),
        ]
    )
    extra_lines = [
        f"Strategic Escalation / Milestone Trigger: {trigger_reason}",
        "Review party strength, badges, resources, and memory notes, then call `update_campaign_plan`.",
    ]
    if world_summary.strip():
        extra_lines.append(world_summary.strip())

    dynamic_user = build_dynamic_tail_text(
        recent_steps=recent_steps,
        wram=wram,
        enable_wram_probe=enable_wram_probe,
        extra_context="\n".join(extra_lines),
    )
    return [
        {"role": "system", "content": "\n".join(sys_parts)},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": dynamic_user},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        },
    ]


_WALKTHROUGH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_walkthrough",
            "description": "Search the local reference & walkthrough Markdown library (including Gen 3 battle/party mechanics) by keywords (Chinese or English).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords, e.g. '属性相克 物理特殊', '捕捉 秘传机', or area/gym keywords.",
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
            "description": "Read the complete Markdown contents of a specific walkthrough or mechanics reference section/doc ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section_id": {
                        "type": "string",
                        "description": "Section ID (from search results / TOC) or document doc_id.",
                    }
                },
                "required": ["section_id"],
            },
        },
    },
]

_HARNESS_TACTICAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": (
                "Queue deterministic A* overworld navigation on the pure-screen visual map. Pass EITHER screen-relative "
                "`(dx, dy)` directly read off the `(0,0)` grid overlay (recommended for any visible tile!) OR local "
                "`(target_x, target_y)` from the ASCII TOPOLOGICAL MAP. Auto-reroutes around walls and avoids known warps "
                "unless `allow_warp_at_goal=true`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {
                        "type": "integer",
                        "description": "Screen-relative X tile offset from player `(0,0)` on overlaid grid (right=+, left=-).",
                    },
                    "dy": {
                        "type": "integer",
                        "description": "Screen-relative Y tile offset from player `(0,0)` on overlaid grid (down=+, up=-).",
                    },
                    "target_x": {
                        "type": "integer",
                        "description": "Optional local visual-map X coordinate from ASCII TOPOLOGICAL MAP (if dx/dy omitted).",
                    },
                    "target_y": {
                        "type": "integer",
                        "description": "Optional local visual-map Y coordinate from ASCII TOPOLOGICAL MAP (if dx/dy omitted).",
                    },
                    "allow_warp_at_goal": {
                        "type": "boolean",
                        "description": "Set true ONLY when intentionally stepping onto a stairs/doorway warp tile.",
                        "default": False,
                    },
                    "interact_on_arrival": {
                        "type": "boolean",
                        "description": "Set true to automatically press A once after arriving at the target tile.",
                        "default": False,
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Maximum A* steps before yielding (1-40).",
                        "default": 24,
                    },
                    "reason": {"type": "string", "description": "Short rationale for this move."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explore_frontier",
            "description": (
                "Smoothly walk toward the nearest unexplored tile (`?`) on the current map without re-entering known "
                "doors. Ideal when the desired exit or NPC is off-screen / not yet mapped."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "preferred_direction": {
                        "type": "string",
                        "description": "Optional cardinal bias: NORTH, SOUTH, EAST, WEST, UP, DOWN, LEFT, RIGHT, or empty.",
                        "default": "",
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Maximum exploration steps before re-inspecting (1-20).",
                        "default": 10,
                    },
                    "reason": {"type": "string", "description": "Short rationale for exploring this direction."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enter_text",
            "description": (
                "Closed-loop pure-screen text entry for GBA naming keyboards (`你的名字？` / `YOUR NAME?`). "
                "Visually tracks the live cursor & page tint on every button press, clears stray letters with B, "
                "switches pages with SELECT, types the exact case-sensitive string (max 7 chars), and submits via START->A."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Exact case-sensitive name to type (1-7 ASCII letters/digits, e.g. 'jasl').",
                    },
                    "clear_existing": {
                        "type": "boolean",
                        "description": "Press B first to delete any stray characters already typed (default true).",
                        "default": True,
                    },
                    "submit": {
                        "type": "boolean",
                        "description": "Press START then A after typing to submit via OK (default true).",
                        "default": True,
                    },
                    "reason": {"type": "string", "description": "Short rationale."},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_buttons",
            "description": (
                "Execute an atomic sequence of 1-48 GBA buttons (e.g. ['DOWN', 'A'] for a Yes/No choice, ['B'] to decline, "
                "a full naming-keyboard typing sequence with ['SELECT', ..., 'START', 'A'], or ['UP', 'A'] to face and interact)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "buttons": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "WAIT"],
                        },
                        "description": "Ordered list of 1-48 GBA buttons to press atomically.",
                    },
                    "reason": {"type": "string", "description": "Short rationale for this button macro."},
                },
                "required": ["buttons"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "advance_dialog",
            "description": (
                "Smoothly advance plain narration dialog boxes by pressing A until the dialog closes or a choice prompt "
                "freezes the UI."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_steps": {
                        "type": "integer",
                        "description": "Maximum A presses (1-20).",
                        "default": 10,
                    },
                    "reason": {"type": "string", "description": "Short rationale."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_memory_note",
            "description": "Persist an episodic discovery in WorldMemory (local map note or cross-map campaign journal).",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Concise factual discovery worth remembering later."},
                    "scope": {
                        "type": "string",
                        "enum": ["map", "campaign"],
                        "description": "Use 'map' for local landmarks/dead-ends or 'campaign' for overarching clues.",
                        "default": "map",
                    },
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_director",
            "description": (
                "Request an asynchronous Strategic Director review when party levels, type coverage, catching, "
                "healing/shopping, or macro campaign priorities need revision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Why long-horizon strategy needs updating."}
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_quest_state",
            "description": "Persist the updated structured quest state and fallback navigation notes for System 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chapter_id": {
                        "type": "string",
                        "description": "Active walkthrough chapter doc_id (or empty string if walkthrough disabled).",
                    },
                    "main_objective": {
                        "type": "string",
                        "description": "Current overarching progression objective.",
                    },
                    "sub_goal": {
                        "type": "string",
                        "description": "Immediate actionable phase-invariant sub-goal over the next 15-50 steps.",
                    },
                    "done_when": {
                        "type": "string",
                        "description": "Observable completion condition when System 1 should wake System 2 next.",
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

_DIRECTOR_CORE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_memory_note",
            "description": "Save a durable campaign-level journal note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "scope": {"type": "string", "enum": ["map", "campaign"], "default": "campaign"},
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_campaign_plan",
            "description": "Persist the updated long-horizon CampaignPlan guiding the Tactical Agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "milestone_goal": {"type": "string", "description": "Next major campaign milestone."},
                    "lead_pokemon": {"type": "string", "description": "Recommended Slot-1 lead Pokémon."},
                    "target_level": {
                        "type": "integer",
                        "description": "Recommended minimum level before challenging the next major boss (0 if N/A).",
                    },
                    "catch_targets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Recommended species or type roles to catch.",
                    },
                    "resource_notes": {
                        "type": "string",
                        "description": "Healing, shopping, status item, or HM management guidance.",
                    },
                    "current_directive": {
                        "type": "string",
                        "description": "Concrete immediate strategic directive for the Tactical Agent.",
                    },
                },
                "required": ["milestone_goal", "current_directive"],
            },
        },
    },
]

PLANNER_TOOLS: list[dict[str, Any]] = [*_WALKTHROUGH_TOOLS, *_HARNESS_TACTICAL_TOOLS]
DIRECTOR_TOOLS: list[dict[str, Any]] = [*_WALKTHROUGH_TOOLS, *_DIRECTOR_CORE_TOOLS]


def get_planner_tools(enable_walkthrough: bool = True) -> list[dict[str, Any]]:
    """Return Tactical Agent tool definitions, omitting walkthrough search/read when disabled."""
    if enable_walkthrough:
        return list(PLANNER_TOOLS)
    return list(_HARNESS_TACTICAL_TOOLS)


def get_director_tools(enable_walkthrough: bool = True) -> list[dict[str, Any]]:
    """Return Strategic Director tool definitions, omitting walkthrough search/read when disabled."""
    if enable_walkthrough:
        return list(DIRECTOR_TOOLS)
    return list(_DIRECTOR_CORE_TOOLS)
