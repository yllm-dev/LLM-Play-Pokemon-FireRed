# AGENTS.md — Architectural Invariants & Engineering Rules

All coding agents and human contributors working on this repository **MUST** obey the following non-negotiable invariants.

---

## 1. Core Iron Law: Pure Screen-In + Controller-Out (Zero RAM Access)

This project is an AlphaGo-style autonomous GBA game player designed for natural, human-like fluency and broadcast watchability—**not** a memory-hacking bot or API stress test.

- **Allowed AI & Harness Input**: ONLY the native `240×160` RGB GBA screen frames (and pure-screen derived visual state such as 16px visual odometry, dHash/UI signatures, grid overlays, and episodic memory built during play).
- **Allowed AI & Harness Output**: ONLY standard GBA controller buttons (`UP`, `DOWN`, `LEFT`, `RIGHT`, `A`, `B`, `START`, `SELECT`, `WAIT`).
- **STRICTLY FORBIDDEN**:
  - NEVER read or write emulator WRAM/EWRAM/IWRAM/VRAM (`emulator.read_wram_snapshot()`, `adapter.read_state()`, raw memory pointers) inside any AI client, prompt builder, trigger evaluator, stuck detector, visual odometry, world memory, pathfinder, skill runner, save-state timing, or action frame-settle logic (`ai/`, `harness/`, `emulator/base.py`, `studio/realtime.py`).
  - NEVER pass WRAM coordinates, map IDs, party HP/levels, badge masks, or money into `DecisionsClient`, `PlannerClient`, `StrategicDirector`, or `MechanicalSkillRunner`.
- **Spectator HUD Exception (Physically Isolated)**:
  - `SPECTATOR_WRAM_HUD` (`emulator/wram_probe.py`) may ONLY be read passively inside `DualBrainLoop.build_studio_payload()` for the OBS broadcast viewer scoreboard (and optionally for host-only badge disk checkpointing when `autosave_on_badge=True`).
  - When `spectator_wram_hud=False` and `autosave_on_badge=False`, `emulator.read_wram_snapshot()` MUST be called **0 times** across the entire run. This invariant is enforced automatically by `tests/test_v2_harness.py::test_iron_law_ai_and_harness_never_read_wram`.

---

## 2. Game Neutrality & Cross-Game Portability

- **No Scene/Plot Hardcoding in Code**: NEVER hardcode game-specific plot triggers, quest steps, NPC coordinates `(x, y)`, map layouts, or scene-specific pixel templates in Python (`ai/`, `harness/`, `emulator/`, `adapters/`).
- **Transferability Test**: Every Harness module (`VisualOdometry`, `WorldMemory`, `DirectedGridPathfinder`, `MechanicalSkillRunner`, `StuckDetector`, `classify_scene`) must generalize cleanly to other tile-based GBA RPGs—such as Pokémon Ruby / Sapphire / Emerald or LeafGreen—without modifying core code.
- **Knowledge Belongs in Pluggable Markdown**:
  - Story walkthroughs live in `walkthrough/guides/` (human-level guidance only—no hardcoded `(x, y)` coordinate scripts).
  - Universal beginner manual basics & Gen 3 mechanics live in `walkthrough/mechanics/` (building exteriors, exit mats, stairs, 3-page naming keyboard rules, type chart / physical-special split, catching & HM discipline).
  - The system MUST remain playable with `--no-walkthrough` (omitting story guides & search/read tools while retaining universal GBA common sense + episodic `WorldMemory`).

---

## 3. Multi-Level Agent & Mechanical Harness Division of Labor

Build fluid, watchable gameplay by keeping clear separation of concerns across the four layers:

1. **Strategic Director (`PlannerClient.plan_campaign`)**: Long-horizon campaign strategy (`CampaignPlan`: milestone, lead Pokémon, target grind level, catch targets, resource strategy). Invoked asynchronously on escalations or periodic macro reviews—never per tile.
2. **Tactical Agent (`PlannerClient.plan`)**: Short-horizon visual planning & tool orchestration. Prefers dispatching deterministic mechanical skills over micro-managing individual steps in prose, persists discoveries via `record_memory_note`, and writes phase-invariant `QuestState` (`sub_goal` + `done_when`). Same-turn duplicate skill calls must be deduplicated (`PlannerClient._merge_skill`).
3. **System 1 Sentinel (`DecisionsClient.decide`)**: Fast single-pass `/v1/decisions` reactive intuition and wakeup escalation. Keep the static prompt prefix byte-for-byte invariant across steps for `>90%` KV Prefix Cache hits.
4. **Mechanical Harness (`harness/`)**: Deterministic, closed-loop execution on the 60Hz GBA clock (Option A smooth default, `15ms` inter-step cadence during active skills):
   - `VisualOdometry`: Pure-screen 16px/32px background shift tracking, fade warp detection, and bidirectional doorway restoration.
   - `WorldMemory` + `DirectedGridPathfinder`: Directed edges (preserving side-entry stairs), temporary wandering-NPC TTL (`~`) vs solid walls (`#`), and anti-door-bounce (`W` tiles blocked unless `allow_warp_at_goal=True`).
   - `MechanicalSkillRunner`: `navigate_to(dx, dy)` / `(target_x, target_y)`, `explore_frontier`, closed-loop visual `enter_text(text)` (blink-invariant cursor & page reader with `B` stray-char cleanup and `START -> A` submit), atomic `press_buttons` (eliminating Yes/No ping-pong), and `advance_dialog` (halting BEFORE pressing `A` whenever `detect_choice_box_with_dialog` detects a popup).
   - `StuckDetector`: Detects overworld wall collisions/oscillations, non-overworld visual stagnation, 3× repeated `START`/`SELECT`, and 3× repeated `WAIT`.

---

## 4. API & Protocol Invariants

- **Zero-Auth Local Inference**: When `DECISIONS_API_KEY` or `PLANNER_API_KEY` is empty, `ai/http_client.py` MUST strip the `Authorization` header (never send empty `Bearer `).
- **DeepSeek Reasoning Passback**: Preserve `reasoning_content` verbatim on assistant messages during DeepSeek multi-turn tool calls, and strip it automatically when targeting OpenAI models.
- **Unbounded Output Token Option**: `PLANNER_MAX_TOKENS` set to `0`, `-1`, `unlimited`, or `none` MUST omit `max_tokens` to restore unlimited output behavior.

---

## 5. Workspace Hygiene, Secrets & Verification

- **Never read, print, or commit** `.env`, `roms/`, `saves/`, `recordings/`, or `cores/`.
- **Protect Real Saves**: Never run `--mock` or tests against `./saves/`; mock mode must stay isolated in `./saves/mock` and tests must use `tmp_path` / temporary directories.
- **Required Pre-Done Verification**: Before completing any code change, always run:
  ```bash
  uv run ruff check .
  uv run pytest -v
  ```
  Both MUST pass with zero errors.
