from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import uvicorn

from ai.loop import DualBrainLoop
from config import load_settings
from emulator import create_emulator
from studio.server import create_app
from walkthrough.index import WalkthroughIndex


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pokémon FireRed Dual-Brain AI Autopilot & Live Broadcast Studio",
    )
    parser.add_argument("--env", default=".env", help="Path to .env config file (default: .env)")
    parser.add_argument("--rom", default="", help="Override GBA ROM path (e.g. ./roms/pokemon_firered.gba)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run zero-ROM MockGbaEmulator + zero-API-key preview mode (great for UI/OBS testing)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "libretro", "pymgba", "mock"],
        default="",
        help="Force specific emulator backend",
    )
    parser.add_argument(
        "--ai-mode",
        choices=["auto", "live", "mock"],
        default="",
        help="Override AI mode (`live` uses configured API endpoints, `mock` uses local simulator)",
    )
    parser.add_argument("--host", default="", help="Web Studio bind host (default from .env: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="Web Studio port (default from .env: 8000)")
    parser.add_argument("--paused", action="store_true", help="Start Web Studio in paused state")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing `autosave_latest` checkpoint and start from a clean boot",
    )
    parser.add_argument(
        "--pure-vision",
        action="store_true",
        help="Disable WRAM probe to benchmark pure-vision control",
    )
    parser.add_argument(
        "--no-walkthrough",
        action="store_true",
        help="Disable walkthrough guides so the agent plays purely from vision, mechanics intuition & WorldMemory",
    )
    parser.add_argument(
        "--adapter",
        choices=["auto", "firered", "hoenn", "pure_vision"],
        default="",
        help="Override game memory/telemetry adapter (auto detects from GBA ROM code)",
    )
    parser.add_argument(
        "--nav-mode",
        choices=["mechanical", "supervised"],
        default="",
        help="Harness navigation execution mode (`mechanical` default smooth A*, `supervised` per-tile Decisions)",
    )
    parser.add_argument(
        "--player-name",
        default="",
        help="Override player name entered at game start (1-7 chars; default from .env: jasl)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-step diagnostic log lines in terminal output",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="Run N steps headlessly without launching the Web Studio server",
    )
    return parser


async def _run_headless(args: argparse.Namespace) -> None:
    settings = load_settings(args.env)
    updates: dict[str, object] = {}
    if args.rom:
        updates["rom_path"] = args.rom
    if args.backend:
        updates["emulator_backend"] = args.backend
    if args.ai_mode:
        updates["ai_mode"] = args.ai_mode
    elif args.mock:
        updates["ai_mode"] = "mock"
    if args.mock and settings.saves_dir == Path("./saves"):
        updates["saves_dir"] = Path("./saves/mock")
    if args.pure_vision:
        updates["enable_wram_probe"] = False
        updates["spectator_wram_hud"] = False
    if args.no_walkthrough:
        updates["enable_walkthrough"] = False
    if args.adapter:
        updates["game_adapter"] = args.adapter
    if args.nav_mode:
        updates["harness_nav_mode"] = args.nav_mode
    if args.player_name.strip():
        updates["player_name"] = args.player_name.strip()[:7]
    if updates:
        settings = settings.model_copy(update=updates)

    emu = create_emulator(settings, force_mock=args.mock)
    extra_dirs = [settings.mechanics_dir] if settings.mechanics_dir.is_dir() else None
    kb = WalkthroughIndex(settings.walkthrough_dir, extra_dirs=extra_dirs)
    loop = DualBrainLoop(settings=settings, emulator=emu, walkthrough=kb)
    loop.verbose_diagnostics = not args.quiet
    if not args.fresh and not args.mock and settings.auto_resume_on_start:
        meta = emu.read_slot_meta("autosave_latest")
        if meta is not None and (not meta.backend or meta.backend == emu.backend_name):
            loop.load_checkpoint("autosave_latest")
            print(f"Resumed `autosave_latest` at Step #{loop.step_count} ({loop.odometry.pose.area_label})")
    try:
        for _ in range(args.headless_steps):
            rec = await loop.step_once()
            print(
                f"Step {rec.step:03d} | scene={rec.scene:<14} | act={rec.action:<6} | "
                f"conf={rec.confidence:.2f} | plan_p={rec.needs_planner_prob:.2f} | "
                f"cache={loop.telemetry.current_cache_hit_rate:5.1f}% | "
                f"cost=${loop.telemetry.total_cost_usd:.4f} | "
                f"plan={rec.planner_reason or '-'}"
            )
    finally:
        await loop.aclose()
        emu.close()


def cli() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_parser().parse_args()

    if args.headless_steps > 0:
        asyncio.run(_run_headless(args))
        return

    settings = load_settings(args.env)
    updates: dict[str, object] = {}
    if args.rom:
        updates["rom_path"] = args.rom
    if args.backend:
        updates["emulator_backend"] = args.backend
    if args.ai_mode:
        updates["ai_mode"] = args.ai_mode
    if args.mock and settings.saves_dir == Path("./saves"):
        updates["saves_dir"] = Path("./saves/mock")
    if args.pure_vision:
        updates["enable_wram_probe"] = False
        updates["spectator_wram_hud"] = False
    if args.no_walkthrough:
        updates["enable_walkthrough"] = False
    if args.adapter:
        updates["game_adapter"] = args.adapter
    if args.nav_mode:
        updates["harness_nav_mode"] = args.nav_mode
    if args.player_name.strip():
        updates["player_name"] = args.player_name.strip()[:7]
    if args.host:
        updates["studio_host"] = args.host
    if args.port:
        updates["studio_port"] = args.port
    if updates:
        settings = settings.model_copy(update=updates)

    app = create_app(
        settings=settings,
        force_mock=args.mock,
        start_paused=args.paused,
        auto_run_loop=True,
        fresh_start=args.fresh,
        verbose_diagnostics=not args.quiet,
    )
    host = settings.studio_host
    port = settings.studio_port
    print(f"\n  Interactive Console : http://{host}:{port}/")
    print(f"  OBS Broadcast (16:9): http://{host}:{port}/?mode=broadcast\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    cli()
