from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image


class TrajectoryLogger:
    """Persists per-session structured `trajectory.jsonl` and keyframe PNG screenshots."""

    def __init__(
        self,
        recordings_dir: str | Path = "./recordings",
        session_id: str | None = None,
    ) -> None:
        self.session_id = session_id or datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S")
        self.session_dir = Path(recordings_dir) / self.session_id
        self.keyframes_dir = self.session_dir / "keyframes"
        self.jsonl_path = self.session_dir / "trajectory.jsonl"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.logged_steps: int = 0
        self._last_scene: str = ""
        self._last_map: str = ""

    def log_step(
        self,
        record: dict[str, Any],
        frame_img: Image.Image | None = None,
        quest_state: dict[str, Any] | None = None,
    ) -> Path | None:
        """Append step JSON line and optionally save keyframe PNG on transitions/plan wakeups."""
        step = int(record.get("step", self.logged_steps + 1))
        scene = str(record.get("scene", ""))
        wram = record.get("wram") or {}
        map_key = f"{wram.get('map_group', 0)}:{wram.get('map_num', 0)}" if isinstance(wram, dict) else ""

        is_keyframe = (
            step == 1
            or step % 5 == 0
            or bool(record.get("planner_triggered"))
            or scene != self._last_scene
            or (map_key != "" and map_key != self._last_map)
        )
        keyframe_rel: str | None = None
        keyframe_path: Path | None = None

        if is_keyframe and frame_img is not None:
            keyframe_path = self.keyframes_dir / f"step_{step:05d}.png"
            frame_img.save(keyframe_path, format="PNG")
            keyframe_rel = f"keyframes/{keyframe_path.name}"

        entry: dict[str, Any] = {
            **record,
            "keyframe": keyframe_rel,
            "quest_sub_goal": (quest_state or {}).get("sub_goal", ""),
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        self.logged_steps += 1
        self._last_scene = scene
        self._last_map = map_key
        return keyframe_path
