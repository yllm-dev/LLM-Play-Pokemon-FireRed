from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field

EmulatorBackendKind = Literal["auto", "libretro", "pymgba", "mock"]
GameAdapterKind = Literal["auto", "firered", "hoenn", "pure_vision"]
HarnessNavModeKind = Literal["mechanical", "supervised"]
AiModeKind = Literal["auto", "live", "mock"]
ThinkingStyleKind = Literal["auto", "deepseek", "openai", "none"]
ReasoningPassbackKind = Literal["auto", "always", "strip"]
VisionDetailKind = Literal["low", "high", "auto", "original"]


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip()


def _env_max_tokens(key: str, default: int) -> int:
    """Parse optional max_tokens cap; `0`, `-1`, or `unlimited`/`none`/`off` disables capping."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"0", "-1", "none", "unlimited", "inf", "off", "false"}:
        return 0
    val = int(cleaned)
    return 0 if val <= 0 else val


class Settings(BaseModel):
    """Typed runtime settings loaded from `.env` and environment variables."""

    # System 1 (Decisions API)
    decisions_base_url: str = Field(default="https://api.openai.com/v1")
    decisions_api_key: str = Field(default="")
    decisions_model: str = Field(default="gpt-6-luna")
    decisions_explicit_cache_breakpoint: bool = Field(default=False)
    decisions_prompt_cache_key: str = Field(default="firered-sys1-v1")

    # System 2 (Planner Chat Completions API)
    planner_base_url: str = Field(default="https://api.deepseek.com")
    planner_api_key: str = Field(default="")
    planner_model: str = Field(default="deepseek-flash")
    planner_thinking_style: ThinkingStyleKind = Field(default="auto")
    planner_thinking_enabled: bool = Field(default=True)
    planner_reasoning_effort: str = Field(default="low")
    planner_reasoning_passback: ReasoningPassbackKind = Field(default="auto")
    planner_max_tool_rounds: int = Field(default=5, ge=1, le=12)
    planner_max_tokens: int = Field(default=3072, ge=-1)

    # Emulator & Paths
    rom_path: str = Field(default="./roms/pokemon_firered.gba")
    emulator_backend: EmulatorBackendKind = Field(default="auto")
    game_adapter: GameAdapterKind = Field(default="auto")
    harness_nav_mode: HarnessNavModeKind = Field(default="mechanical")
    player_name: str = Field(default="jasl")
    libretro_core_path: str = Field(default="")
    saves_dir: Path = Field(default=Path("./saves"))
    recordings_dir: Path = Field(default=Path("./recordings"))
    walkthrough_dir: Path = Field(default=Path("./walkthrough/guides"))
    mechanics_dir: Path = Field(default=Path("./walkthrough/mechanics"))
    enable_walkthrough: bool = Field(default=True)

    # Dual-Brain Loop & Vision
    ai_mode: AiModeKind = Field(default="auto")
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    needs_planner_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    stuck_steps_threshold: int = Field(default=4, ge=2, le=50)
    planner_cooldown_steps: int = Field(default=3, ge=0, le=20)
    step_delay_seconds: float = Field(default=0.15, ge=0.0, le=10.0)
    vision_scale: int = Field(default=2, ge=1, le=4)
    vision_detail: VisionDetailKind = Field(default="high")
    enable_grid_overlay: bool = Field(default=True)
    # AI Iron Law: AI/Harness strictly use Screen-Only pixels + Controller-Only output (NEVER WRAM).
    # `enable_wram_probe` defaults to False; `spectator_wram_hud` is strictly for passive OBS viewer scoreboard.
    enable_wram_probe: bool = Field(default=False)
    spectator_wram_hud: bool = Field(default=True)

    # Web Studio & Recorder
    studio_host: str = Field(default="127.0.0.1")
    studio_port: int = Field(default=8000, ge=1, le=65535)
    recording_fps: int = Field(default=60, ge=10, le=120)
    video_stream_fps: int = Field(default=60, ge=10, le=60)
    ffmpeg_bin: str = Field(default="ffmpeg")

    # Asynchronous Real-Time Dual-Brain Runtime
    async_dual_brain: bool = Field(default=True)
    async_continue_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    planner_stream: bool = Field(default=True)

    # Auto-Save & Auto-Resume
    autosave_enabled: bool = Field(default=True)
    autosave_interval_steps: int = Field(default=50, ge=1, le=10000)
    autosave_on_map_change: bool = Field(default=True)
    autosave_on_badge: bool = Field(default=True)
    auto_resume_on_start: bool = Field(default=True)

    # Real-Time Cost Estimation Rates (USD per 1M tokens; defaults = gpt-6-luna + deepseek-flash Peak)
    sys1_price_input_per_m: float = Field(default=0.10, ge=0.0)
    sys1_price_cached_per_m: float = Field(default=0.01, ge=0.0)
    sys1_price_cache_write_per_m: float = Field(default=0.125, ge=0.0)
    sys1_price_output_per_m: float = Field(default=0.50, ge=0.0)
    sys2_price_input_miss_per_m: float = Field(default=0.30, ge=0.0)
    sys2_price_input_hit_per_m: float = Field(default=0.006, ge=0.0)
    sys2_price_output_per_m: float = Field(default=1.20, ge=0.0)

    def resolved_thinking_style(self) -> Literal["deepseek", "openai", "none"]:
        if self.planner_thinking_style != "auto":
            return self.planner_thinking_style
        model_l = self.planner_model.lower()
        url_l = self.planner_base_url.lower()
        if "deepseek" in model_l or "deepseek" in url_l:
            return "deepseek"
        if self.planner_reasoning_effort or any(tok in model_l for tok in ("o1", "o3", "o4", "gpt-5", "gpt-6")):
            return "openai"
        return "none"

    def should_preserve_reasoning_content(self) -> bool:
        if self.planner_reasoning_passback == "always":
            return True
        if self.planner_reasoning_passback == "strip":
            return False
        # auto: preserve for DeepSeek & local engines; strip for api.openai.com
        host = (urlparse(self.planner_base_url).hostname or "").lower()
        if host.endswith("openai.com"):
            return False
        if "deepseek" in host or "deepseek" in self.planner_model.lower():
            return True
        if self.resolved_thinking_style() == "deepseek":
            return True
        return host in {"localhost", "127.0.0.1", "0.0.0.0"}

    def is_local_endpoint(self, base_url: str) -> bool:
        host = (urlparse(base_url).hostname or "").lower()
        return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local")

    def resolve_effective_ai_mode(self) -> Literal["live", "mock"]:
        if self.ai_mode == "live":
            return "live"
        if self.ai_mode == "mock":
            return "mock"
        decisions_ready = bool(self.decisions_api_key.strip()) or self.is_local_endpoint(
            self.decisions_base_url
        )
        planner_ready = bool(self.planner_api_key.strip()) or self.is_local_endpoint(
            self.planner_base_url
        )
        if decisions_ready or planner_ready:
            return "live"
        return "mock"

    def resolve_rom_path(self) -> Path | None:
        """Resolve configured ROM path, falling back to first `.gba` inside `./roms/`."""
        candidate = Path(self.rom_path)
        if candidate.is_file():
            return candidate
        roms_dir = candidate.parent if candidate.parent.exists() else Path("./roms")
        if roms_dir.is_dir():
            matches = sorted(roms_dir.glob("*.gba"))
            if matches:
                return matches[0]
        return None


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load settings from `.env` (if present) overlaid with process environment variables."""
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            load_dotenv(env_path, override=False)

    return Settings(
        decisions_base_url=_env_str("DECISIONS_BASE_URL", "https://api.openai.com/v1"),
        decisions_api_key=_env_str("DECISIONS_API_KEY", ""),
        decisions_model=_env_str("DECISIONS_MODEL", "gpt-6-luna"),
        decisions_explicit_cache_breakpoint=_env_bool("DECISIONS_EXPLICIT_CACHE_BREAKPOINT", False),
        decisions_prompt_cache_key=_env_str("DECISIONS_PROMPT_CACHE_KEY", "firered-sys1-v1"),
        planner_base_url=_env_str("PLANNER_BASE_URL", "https://api.deepseek.com"),
        planner_api_key=_env_str("PLANNER_API_KEY", ""),
        planner_model=_env_str("PLANNER_MODEL", "deepseek-flash"),
        planner_thinking_style=_env_str("PLANNER_THINKING_STYLE", "auto"),  # type: ignore[arg-type]
        planner_thinking_enabled=_env_bool("PLANNER_THINKING_ENABLED", True),
        planner_reasoning_effort=_env_str("PLANNER_REASONING_EFFORT", "low") or "low",
        planner_reasoning_passback=_env_str("PLANNER_REASONING_PASSBACK", "auto"),  # type: ignore[arg-type]
        planner_max_tool_rounds=_env_int("PLANNER_MAX_TOOL_ROUNDS", 5),
        planner_max_tokens=_env_max_tokens("PLANNER_MAX_TOKENS", 3072),
        rom_path=_env_str("ROM_PATH", "./roms/pokemon_firered.gba"),
        emulator_backend=_env_str("EMULATOR_BACKEND", "auto"),  # type: ignore[arg-type]
        game_adapter=_env_str("GAME_ADAPTER", "auto"),  # type: ignore[arg-type]
        harness_nav_mode=_env_str("HARNESS_NAV_MODE", "mechanical"),  # type: ignore[arg-type]
        player_name=(_env_str("PLAYER_NAME", "jasl") or "jasl")[:7],
        libretro_core_path=_env_str("LIBRETRO_CORE_PATH", ""),
        saves_dir=Path(_env_str("SAVES_DIR", "./saves")),
        recordings_dir=Path(_env_str("RECORDINGS_DIR", "./recordings")),
        walkthrough_dir=Path(_env_str("WALKTHROUGH_DIR", "./walkthrough/guides")),
        mechanics_dir=Path(_env_str("MECHANICS_DIR", "./walkthrough/mechanics")),
        enable_walkthrough=_env_bool("ENABLE_WALKTHROUGH", True),
        ai_mode=_env_str("AI_MODE", "auto"),  # type: ignore[arg-type]
        confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", 0.35),
        needs_planner_threshold=_env_float("NEEDS_PLANNER_THRESHOLD", 0.60),
        stuck_steps_threshold=_env_int("STUCK_STEPS_THRESHOLD", 4),
        planner_cooldown_steps=_env_int("PLANNER_COOLDOWN_STEPS", 3),
        step_delay_seconds=_env_float("STEP_DELAY_SECONDS", 0.15),
        vision_scale=_env_int("VISION_SCALE", 2),
        vision_detail=_env_str("VISION_DETAIL", "high"),  # type: ignore[arg-type]
        enable_grid_overlay=_env_bool("ENABLE_GRID_OVERLAY", True),
        enable_wram_probe=_env_bool("ENABLE_WRAM_PROBE", False),
        spectator_wram_hud=_env_bool("SPECTATOR_WRAM_HUD", True),
        studio_host=_env_str("STUDIO_HOST", "127.0.0.1"),
        studio_port=_env_int("STUDIO_PORT", 8000),
        recording_fps=_env_int("RECORDING_FPS", 60),
        video_stream_fps=_env_int("VIDEO_STREAM_FPS", 60),
        ffmpeg_bin=_env_str("FFMPEG_BIN", "ffmpeg"),
        async_dual_brain=_env_bool("ASYNC_DUAL_BRAIN", True),
        async_continue_confidence=_env_float("ASYNC_CONTINUE_CONFIDENCE", 0.45),
        planner_stream=_env_bool("PLANNER_STREAM", True),
        autosave_enabled=_env_bool("AUTOSAVE_ENABLED", True),
        autosave_interval_steps=_env_int("AUTOSAVE_INTERVAL_STEPS", 50),
        autosave_on_map_change=_env_bool("AUTOSAVE_ON_MAP_CHANGE", True),
        autosave_on_badge=_env_bool("AUTOSAVE_ON_BADGE", True),
        auto_resume_on_start=_env_bool("AUTO_RESUME_ON_START", True),
        sys1_price_input_per_m=_env_float("SYS1_PRICE_INPUT_PER_M", 0.10),
        sys1_price_cached_per_m=_env_float("SYS1_PRICE_CACHED_PER_M", 0.01),
        sys1_price_cache_write_per_m=_env_float("SYS1_PRICE_CACHE_WRITE_PER_M", 0.125),
        sys1_price_output_per_m=_env_float("SYS1_PRICE_OUTPUT_PER_M", 0.50),
        sys2_price_input_miss_per_m=_env_float("SYS2_PRICE_INPUT_MISS_PER_M", 0.30),
        sys2_price_input_hit_per_m=_env_float("SYS2_PRICE_INPUT_HIT_PER_M", 0.006),
        sys2_price_output_per_m=_env_float("SYS2_PRICE_OUTPUT_PER_M", 1.20),
    )
