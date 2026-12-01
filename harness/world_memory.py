from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DIR_DELTAS: dict[str, tuple[int, int]] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE_DIR: dict[str, str] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}

TEMP_ACTOR_TTL_STEPS = 12


@dataclass(slots=True)
class WarpTarget:
    dest_map_key: str
    dest_map_name: str
    dest_x: int
    dest_y: int
    via_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dest_map_key": self.dest_map_key,
            "dest_map_name": self.dest_map_name,
            "dest_x": self.dest_x,
            "dest_y": self.dest_y,
            "via_dir": self.via_dir,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WarpTarget:
        return cls(
            dest_map_key=str(data.get("dest_map_key", "")),
            dest_map_name=str(data.get("dest_map_name", "")),
            dest_x=int(data.get("dest_x", 0)),
            dest_y=int(data.get("dest_y", 0)),
            via_dir=str(data.get("via_dir", "")),
        )


@dataclass(slots=True)
class MapTopology:
    """Directed topological map learned strictly from agent experience (zero hardcoded map data)."""

    map_key: str
    map_name: str = ""
    visited_tiles: set[tuple[int, int]] = field(default_factory=set)
    # Permanent directed blocked edge: trying `dir` from `(x, y)` hit a static solid wall/furniture/ledge-back.
    solid_edges: set[tuple[int, int, str]] = field(default_factory=set)
    # Transient directed blocked edge (wandering NPC): `(x, y, dir) -> expires_at_step`.
    temp_actor_edges: dict[tuple[int, int, str], int] = field(default_factory=dict)
    # Observed one-way jump edges (e.g., 2-tile ledges): `(x, y, dir) -> (land_x, land_y)`.
    jump_edges: dict[tuple[int, int, str], tuple[int, int]] = field(default_factory=dict)
    # Directed warp transitions: pushing `dir` from `(x, y)` warped to another map.
    warp_edges: dict[tuple[int, int, str], WarpTarget] = field(default_factory=dict)
    # Known doorway/stairs tiles (including arrival tiles auto-tagged on warp entry to prevent accidental re-entry).
    warp_tiles: dict[tuple[int, int], WarpTarget] = field(default_factory=dict)
    # Episodic agent notes anchored to this map.
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_key": self.map_key,
            "map_name": self.map_name,
            "visited_tiles": sorted([list(t) for t in self.visited_tiles]),
            "solid_edges": sorted([[x, y, d] for (x, y, d) in self.solid_edges]),
            "temp_actor_edges": [
                {"x": x, "y": y, "dir": d, "expires_at": exp}
                for (x, y, d), exp in self.temp_actor_edges.items()
            ],
            "jump_edges": [
                {"x": x, "y": y, "dir": d, "nx": nx, "ny": ny}
                for (x, y, d), (nx, ny) in self.jump_edges.items()
            ],
            "warp_edges": [
                {"x": x, "y": y, "dir": d, "target": tgt.to_dict()}
                for (x, y, d), tgt in self.warp_edges.items()
            ],
            "warp_tiles": [
                {"x": x, "y": y, "target": tgt.to_dict()}
                for (x, y), tgt in self.warp_tiles.items()
            ],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapTopology:
        topo = cls(
            map_key=str(data.get("map_key", "")),
            map_name=str(data.get("map_name", "")),
        )
        for item in data.get("visited_tiles", []):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                topo.visited_tiles.add((int(item[0]), int(item[1])))
        for item in data.get("solid_edges", []):
            if isinstance(item, (list, tuple)) and len(item) == 3:
                topo.solid_edges.add((int(item[0]), int(item[1]), str(item[2]).upper()))
        for item in data.get("temp_actor_edges", []):
            if isinstance(item, dict):
                key = (int(item["x"]), int(item["y"]), str(item["dir"]).upper())
                topo.temp_actor_edges[key] = int(item.get("expires_at", 0))
        for item in data.get("jump_edges", []):
            if isinstance(item, dict):
                key = (int(item["x"]), int(item["y"]), str(item["dir"]).upper())
                topo.jump_edges[key] = (int(item["nx"]), int(item["ny"]))
        for item in data.get("warp_edges", []):
            if isinstance(item, dict) and isinstance(item.get("target"), dict):
                key = (int(item["x"]), int(item["y"]), str(item["dir"]).upper())
                topo.warp_edges[key] = WarpTarget.from_dict(item["target"])
        for item in data.get("warp_tiles", []):
            if isinstance(item, dict) and isinstance(item.get("target"), dict):
                topo.warp_tiles[(int(item["x"]), int(item["y"]))] = WarpTarget.from_dict(item["target"])
        topo.notes = [str(n) for n in data.get("notes", []) if str(n).strip()][-12:]
        return topo


class WorldMemory:
    """Persistent game-agnostic spatial topology & episodic memory learned online during play."""

    def __init__(self, temp_actor_ttl: int = TEMP_ACTOR_TTL_STEPS) -> None:
        self.temp_actor_ttl = max(1, int(temp_actor_ttl))
        self.maps: dict[str, MapTopology] = {}
        self.campaign_journal: list[str] = []

    def get_or_create_map(self, map_key: str, map_name: str = "") -> MapTopology:
        topo = self.maps.get(map_key)
        if topo is None:
            topo = MapTopology(map_key=map_key, map_name=map_name or map_key)
            self.maps[map_key] = topo
        elif map_name and (not topo.map_name or topo.map_name == map_key):
            topo.map_name = map_name
        return topo

    def record_visit(self, map_key: str, map_name: str, x: int, y: int) -> None:
        if not map_key:
            return
        topo = self.get_or_create_map(map_key, map_name)
        topo.visited_tiles.add((int(x), int(y)))

    def record_move(
        self,
        prev_map_key: str,
        prev_map_name: str,
        px: int,
        py: int,
        direction: str,
        cur_map_key: str,
        cur_map_name: str,
        cx: int,
        cy: int,
        step: int = 0,
    ) -> str:
        """Update directed graph from a single movement transition.

        Returns one of `"MOVED"`, `"JUMPED"`, or `"WARPED"`.
        """
        _ = step
        act = direction.upper().strip()
        prev_topo = self.get_or_create_map(prev_map_key, prev_map_name)
        prev_topo.visited_tiles.add((px, py))

        # Any successful transition clears stale block markers on that directed edge.
        if act in DIR_DELTAS:
            edge = (px, py, act)
            prev_topo.solid_edges.discard(edge)
            prev_topo.temp_actor_edges.pop(edge, None)

        if cur_map_key != prev_map_key:
            cur_topo = self.get_or_create_map(cur_map_key, cur_map_name)
            cur_topo.visited_tiles.add((cx, cy))

            if act in DIR_DELTAS:
                dx, dy = DIR_DELTAS[act]
                outbound = WarpTarget(
                    dest_map_key=cur_map_key,
                    dest_map_name=cur_map_name or cur_map_key,
                    dest_x=cx,
                    dest_y=cy,
                    via_dir=act,
                )
                prev_topo.warp_edges[(px, py, act)] = outbound
                tx, ty = px + dx, py + dy
                # Mark stepped-onto tile as a warp unless it was already visited as an ordinary interior tile.
                if (tx, ty) not in prev_topo.visited_tiles:
                    prev_topo.warp_tiles[(tx, ty)] = outbound
                else:
                    # Stepped off a mat/doorway tile `(px, py)` via `act`
                    prev_topo.warp_tiles[(px, py)] = outbound

            # Auto-tag the arrival tile on the destination map as a known doorway/stairs warp tile
            # so A* never bounces back through the entrance unintentionally!
            reverse_dir = OPPOSITE_DIR.get(act, "")
            cur_topo.warp_tiles[(cx, cy)] = WarpTarget(
                dest_map_key=prev_map_key,
                dest_map_name=prev_map_name or prev_map_key,
                dest_x=px,
                dest_y=py,
                via_dir=reverse_dir,
            )
            return "WARPED"

        # Same map transition
        prev_topo.visited_tiles.add((cx, cy))
        if act in DIR_DELTAS:
            dx, dy = DIR_DELTAS[act]
            expected = (px + dx, py + dy)
            if (cx, cy) != expected and abs(cx - px) + abs(cy - py) == 2:
                # Ledge jump (e.g. jumping 2 tiles DOWN over a one-way cliff)
                prev_topo.jump_edges[(px, py, act)] = (cx, cy)
                return "JUMPED"
        return "MOVED"

    def record_blocked(
        self,
        map_key: str,
        map_name: str,
        x: int,
        y: int,
        direction: str,
        step: int,
        is_dynamic_actor: bool = False,
    ) -> str:
        """Record a blocked directed edge, distinguishing static obstacles from transient wandering NPCs.

        Returns `"TEMP_ACTOR"` or `"SOLID_BLOCKED"`.
        """
        act = direction.upper().strip()
        if act not in DIR_DELTAS or not map_key:
            return "SOLID_BLOCKED"
        topo = self.get_or_create_map(map_key, map_name)
        topo.visited_tiles.add((x, y))
        dx, dy = DIR_DELTAS[act]
        tx, ty = x + dx, y + dy
        edge = (x, y, act)

        # If we have stood on `(tx, ty)` before, it cannot be a permanent wall — it's an NPC or movable actor!
        if is_dynamic_actor or (tx, ty) in topo.visited_tiles:
            topo.solid_edges.discard(edge)
            topo.temp_actor_edges[edge] = int(step) + self.temp_actor_ttl
            return "TEMP_ACTOR"

        topo.temp_actor_edges.pop(edge, None)
        topo.solid_edges.add(edge)
        return "SOLID_BLOCKED"

    def prune_expired_temp_edges(self, map_key: str, current_step: int) -> None:
        topo = self.maps.get(map_key)
        if topo is None or not topo.temp_actor_edges:
            return
        expired = [edge for edge, exp in topo.temp_actor_edges.items() if current_step >= exp]
        for edge in expired:
            topo.temp_actor_edges.pop(edge, None)

    def is_edge_blocked(
        self,
        map_key: str,
        x: int,
        y: int,
        direction: str,
        current_step: int = 0,
    ) -> bool:
        topo = self.maps.get(map_key)
        if topo is None:
            return False
        edge = (x, y, direction.upper())
        if edge in topo.solid_edges:
            return True
        exp = topo.temp_actor_edges.get(edge)
        if exp is not None:
            if current_step < exp:
                return True
            topo.temp_actor_edges.pop(edge, None)
        return False

    def is_temp_blocked(
        self,
        map_key: str,
        x: int,
        y: int,
        direction: str,
        current_step: int = 0,
    ) -> bool:
        topo = self.maps.get(map_key)
        if topo is None:
            return False
        edge = (x, y, direction.upper())
        exp = topo.temp_actor_edges.get(edge)
        return exp is not None and current_step < exp

    def is_warp_edge(self, map_key: str, x: int, y: int, direction: str) -> bool:
        topo = self.maps.get(map_key)
        if topo is None:
            return False
        return (x, y, direction.upper()) in topo.warp_edges

    def is_warp_tile(self, map_key: str, x: int, y: int) -> bool:
        topo = self.maps.get(map_key)
        if topo is None:
            return False
        return (x, y) in topo.warp_tiles

    def get_jump_landing(self, map_key: str, x: int, y: int, direction: str) -> tuple[int, int] | None:
        topo = self.maps.get(map_key)
        if topo is None:
            return None
        return topo.jump_edges.get((x, y, direction.upper()))

    def add_note(self, note: str, map_key: str | None = None, map_name: str = "") -> None:
        cleaned = " ".join(note.strip().split())
        if not cleaned:
            return
        if map_key:
            topo = self.get_or_create_map(map_key, map_name)
            if cleaned not in topo.notes:
                topo.notes.append(cleaned)
                topo.notes = topo.notes[-12:]
        else:
            if cleaned not in self.campaign_journal:
                self.campaign_journal.append(cleaned)
                self.campaign_journal = self.campaign_journal[-30:]

    def get_notes_for_prompt(self, map_key: str) -> list[str]:
        notes: list[str] = []
        topo = self.maps.get(map_key)
        if topo and topo.notes:
            notes.extend(f"[Local] {n}" for n in topo.notes[-6:])
        if self.campaign_journal:
            notes.extend(f"[Journal] {n}" for n in self.campaign_journal[-6:])
        return notes

    def get_blocked_tiles_view(self, map_key: str, current_step: int = 0) -> set[tuple[int, int]]:
        """Derive tile coordinates targeted by solid blocked edges (excluding tiles known to be visited)."""
        topo = self.maps.get(map_key)
        if topo is None:
            return set()
        self.prune_expired_temp_edges(map_key, current_step)
        blocked: set[tuple[int, int]] = set()
        for x, y, d in topo.solid_edges:
            if d in DIR_DELTAS:
                dx, dy = DIR_DELTAS[d]
                tx, ty = x + dx, y + dy
                if (tx, ty) not in topo.visited_tiles:
                    blocked.add((tx, ty))
        return blocked

    def render_ascii_map(
        self,
        map_key: str,
        px: int,
        py: int,
        current_step: int = 0,
        radius: int = 7,
    ) -> str:
        """Render a coordinate-indexed ASCII topology map centered around `(px, py)`.

        Legend: `@`=Player, `.`=Visited Floor, `#`=Solid Wall, `~`=Temp NPC Block, `W`=Known Warp/Door, `?`=Unknown.
        """
        topo = self.maps.get(map_key)
        if topo is None:
            return f"(No spatial memory yet for {map_key}; player at ({px},{py}))"

        self.prune_expired_temp_edges(map_key, current_step)
        blocked_tiles = self.get_blocked_tiles_view(map_key, current_step)
        temp_tiles: set[tuple[int, int]] = set()
        for x, y, d in topo.temp_actor_edges:
            if d in DIR_DELTAS:
                dx, dy = DIR_DELTAS[d]
                temp_tiles.add((x + dx, y + dy))

        min_x, max_x = px - radius, px + radius
        min_y, max_y = py - radius, py + radius

        # Header with x tens/ones alignment
        x_range = list(range(min_x, max_x + 1))
        col_hdr = "    " + " ".join(f"{x % 100:2d}" for x in x_range)
        lines: list[str] = [
            f"Map `{topo.map_name}` [{map_key}] | Player `@`=({px},{py}) | Legend: .=floor #=wall ~=NPC W=warp ?=unknown",
            col_hdr,
        ]
        for y in range(min_y, max_y + 1):
            row_cells: list[str] = []
            for x in x_range:
                pos = (x, y)
                if pos == (px, py):
                    ch = "@"
                elif pos in topo.warp_tiles:
                    ch = "W"
                elif pos in temp_tiles:
                    ch = "~"
                elif pos in topo.visited_tiles:
                    ch = "."
                elif pos in blocked_tiles:
                    ch = "#"
                else:
                    ch = "?"
                row_cells.append(f" {ch}")
            lines.append(f"{y:3d} " + " ".join(row_cells))

        # Summarize immediate directional edge status from player's exact tile (handles side-entry/one-way edges)
        edge_bits: list[str] = []
        for d in ("UP", "DOWN", "LEFT", "RIGHT"):
            dx, dy = DIR_DELTAS[d]
            tx, ty = px + dx, py + dy
            if (px, py, d) in topo.warp_edges:
                wt = topo.warp_edges[(px, py, d)]
                edge_bits.append(f"{d}({tx},{ty})=WARP->{wt.dest_map_name}")
            elif (px, py, d) in topo.solid_edges:
                edge_bits.append(f"{d}({tx},{ty})=SOLID")
            elif self.is_temp_blocked(map_key, px, py, d, current_step):
                edge_bits.append(f"{d}({tx},{ty})=NPC_TEMP")
            elif (tx, ty) in topo.warp_tiles:
                wt = topo.warp_tiles[(tx, ty)]
                edge_bits.append(f"{d}({tx},{ty})=WARP_TILE->{wt.dest_map_name}")
            elif (tx, ty) in topo.visited_tiles:
                edge_bits.append(f"{d}({tx},{ty})=OPEN")
            else:
                edge_bits.append(f"{d}({tx},{ty})=?")
        lines.append("Adjacent edges: " + " | ".join(edge_bits))

        if topo.warp_tiles:
            warp_items = [
                f"({wx},{wy})->{wt.dest_map_name}({wt.dest_x},{wt.dest_y})"
                for (wx, wy), wt in sorted(topo.warp_tiles.items())[:6]
            ]
            lines.append("Known warps: " + ", ".join(warp_items))
        if topo.notes:
            lines.append("Map notes: " + " ; ".join(topo.notes[-4:]))
        return "\n".join(lines)

    def get_visual_affordances(
        self,
        map_key: str,
        px: int,
        py: int,
        current_step: int = 0,
        planned_tiles: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Compute screen-relative `(dx, dy)` overlays for `emulator.vision.draw_overworld_grid`."""
        topo = self.maps.get(map_key)
        visited_rel: list[tuple[int, int]] = []
        blocked_rel: list[tuple[int, int]] = []
        warps_rel: list[tuple[int, int]] = []
        blocked_dirs: list[str] = []
        temp_blocked_dirs: list[str] = []

        if topo is not None:
            self.prune_expired_temp_edges(map_key, current_step)
            for vx, vy in topo.visited_tiles:
                dx, dy = vx - px, vy - py
                if -7 <= dx <= 7 and -5 <= dy <= 4 and (dx, dy) != (0, 0):
                    visited_rel.append((dx, dy))
            for bx, by in self.get_blocked_tiles_view(map_key, current_step):
                dx, dy = bx - px, by - py
                if -7 <= dx <= 7 and -5 <= dy <= 4:
                    blocked_rel.append((dx, dy))
            for wx, wy in topo.warp_tiles:
                dx, dy = wx - px, wy - py
                if -7 <= dx <= 7 and -5 <= dy <= 4:
                    warps_rel.append((dx, dy))
            for d in ("UP", "DOWN", "LEFT", "RIGHT"):
                if (px, py, d) in topo.solid_edges:
                    blocked_dirs.append(d)
                elif self.is_temp_blocked(map_key, px, py, d, current_step):
                    temp_blocked_dirs.append(d)

        planned_rel: list[tuple[int, int]] = []
        for tx, ty in planned_tiles or []:
            dx, dy = tx - px, ty - py
            if -7 <= dx <= 7 and -5 <= dy <= 4:
                planned_rel.append((dx, dy))

        return {
            "visited": visited_rel,
            "blocked_tiles": blocked_rel,
            "blocked_dirs": blocked_dirs,
            "temp_blocked_dirs": temp_blocked_dirs,
            "warps": warps_rel,
            "planned_path": planned_rel,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "temp_actor_ttl": self.temp_actor_ttl,
            "maps": {k: v.to_dict() for k, v in self.maps.items()},
            "campaign_journal": list(self.campaign_journal),
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        self.maps.clear()
        self.campaign_journal.clear()
        if not isinstance(data, dict):
            return
        self.temp_actor_ttl = max(1, int(data.get("temp_actor_ttl", TEMP_ACTOR_TTL_STEPS)))
        raw_maps = data.get("maps", {})
        if isinstance(raw_maps, dict):
            for key, mdata in raw_maps.items():
                if isinstance(mdata, dict):
                    topo = MapTopology.from_dict(mdata)
                    topo.map_key = topo.map_key or str(key)
                    self.maps[topo.map_key] = topo
        raw_journal = data.get("campaign_journal", [])
        if isinstance(raw_journal, list):
            self.campaign_journal = [str(item) for item in raw_journal if str(item).strip()][-30:]

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def load_json(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            self.load_dict(json.loads(p.read_text(encoding="utf-8")))
            return True
        except Exception:
            return False
