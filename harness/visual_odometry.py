from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from harness.world_memory import DIR_DELTAS, WorldMemory


@dataclass(slots=True)
class VisualPose:
    """Pure-screen local pose inferred exclusively from 240x160 RGB pixels (zero WRAM)."""

    in_overworld: bool = False
    area_id: str = ""
    area_label: str = "Title / Intro"
    x: int = 0
    y: int = 0

    @property
    def map_key(self) -> str:
        return self.area_id

    @property
    def pos_str(self) -> str:
        if not self.in_overworld or not self.area_id:
            return "Title/Intro"
        return f"{self.area_label}@({self.x},{self.y})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_overworld": self.in_overworld,
            "area_id": self.area_id,
            "area_label": self.area_label,
            "x": self.x,
            "y": self.y,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> VisualPose:
        if not isinstance(data, dict):
            return cls()
        return cls(
            in_overworld=bool(data.get("in_overworld", False)),
            area_id=str(data.get("area_id", "")),
            area_label=str(data.get("area_label", "Title / Intro")),
            x=int(data.get("x", 0)),
            y=int(data.get("y", 0)),
        )


def detect_choice_box_with_dialog(rgb: np.ndarray) -> bool:
    """Detect a bordered GBA choice popup (Yes/No or option list) above an open bottom dialog box.

    100% pure-screen pixel geometry (zero WRAM). Prevents `advance_dialog` from accidentally
    confirming a choice box by halting before pressing `A`.
    """
    if rgb.ndim != 3 or rgb.shape[0] < 156 or rgb.shape[1] < 236:
        return False
    bb = rgb[116:152, 16:224]
    if float(np.mean((bb[:, :, 0] >= 240) & (bb[:, :, 1] >= 240) & (bb[:, :, 2] >= 240))) <= 0.55:
        return False

    upper = rgb[6:112, 4:236]
    pw = (upper[:, :, 0] >= 246) & (upper[:, :, 1] >= 246) & (upper[:, :, 2] >= 246)
    dark = (upper[:, :, 0] < 105) & (upper[:, :, 1] < 105) & (upper[:, :, 2] < 115)
    bh, bw = upper.shape[0] // 8, upper.shape[1] // 8
    grid = pw[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).mean(axis=(1, 3))
    for r in range(bh - 2):
        for c in range(bw - 3):
            if float(grid[r : r + 3, c : c + 4].mean()) >= 0.68:
                y0 = max(0, r * 8 - 6)
                y1 = min(upper.shape[0], (r + 3) * 8 + 6)
                x0 = max(0, c * 8 - 6)
                x1 = min(upper.shape[1], (c + 4) * 8 + 6)
                if float(dark[y0:y1, x0:x1].mean()) >= 0.04:
                    return True
    return False


_GBA_KB_ROW_YS: tuple[float, ...] = (87.5, 103.5, 119.5, 135.5)
_GBA_KB_COL_XS_ALPHA: tuple[float, ...] = (37.5, 49.5, 61.5, 93.5, 105.5, 117.5, 129.5, 160.5)
_GBA_KB_COL_XS_DIGITS: tuple[float, ...] = (37.5, 59.5, 81.5, 103.5, 125.5, 147.5)

_GBA_KB_CHAR_MAP: dict[str, tuple[str, int, int]] = {
    # Page 0: Uppercase (4 rows x 8 cols; blank space at (0,6)/(1,6), '.' at (0,7), ',' at (1,7))
    "A": ("upper", 0, 0),
    "B": ("upper", 0, 1),
    "C": ("upper", 0, 2),
    "D": ("upper", 0, 3),
    "E": ("upper", 0, 4),
    "F": ("upper", 0, 5),
    " ": ("upper", 0, 6),
    ".": ("upper", 0, 7),
    "G": ("upper", 1, 0),
    "H": ("upper", 1, 1),
    "I": ("upper", 1, 2),
    "J": ("upper", 1, 3),
    "K": ("upper", 1, 4),
    "L": ("upper", 1, 5),
    ",": ("upper", 1, 7),
    "M": ("upper", 2, 0),
    "N": ("upper", 2, 1),
    "O": ("upper", 2, 2),
    "P": ("upper", 2, 3),
    "Q": ("upper", 2, 4),
    "R": ("upper", 2, 5),
    "S": ("upper", 2, 6),
    "T": ("upper", 3, 0),
    "U": ("upper", 3, 1),
    "V": ("upper", 3, 2),
    "W": ("upper", 3, 3),
    "X": ("upper", 3, 4),
    "Y": ("upper", 3, 5),
    "Z": ("upper", 3, 6),
    # Page 1: Lowercase (identical 4x8 layout)
    "a": ("lower", 0, 0),
    "b": ("lower", 0, 1),
    "c": ("lower", 0, 2),
    "d": ("lower", 0, 3),
    "e": ("lower", 0, 4),
    "f": ("lower", 0, 5),
    "g": ("lower", 1, 0),
    "h": ("lower", 1, 1),
    "i": ("lower", 1, 2),
    "j": ("lower", 1, 3),
    "k": ("lower", 1, 4),
    "l": ("lower", 1, 5),
    "m": ("lower", 2, 0),
    "n": ("lower", 2, 1),
    "o": ("lower", 2, 2),
    "p": ("lower", 2, 3),
    "q": ("lower", 2, 4),
    "r": ("lower", 2, 5),
    "s": ("lower", 2, 6),
    "t": ("lower", 3, 0),
    "u": ("lower", 3, 1),
    "v": ("lower", 3, 2),
    "w": ("lower", 3, 3),
    "x": ("lower", 3, 4),
    "y": ("lower", 3, 5),
    "z": ("lower", 3, 6),
    # Page 2: Digits & symbols (4 rows x 6 cols)
    "0": ("digits", 0, 0),
    "1": ("digits", 0, 1),
    "2": ("digits", 0, 2),
    "3": ("digits", 0, 3),
    "4": ("digits", 0, 4),
    "5": ("digits", 1, 0),
    "6": ("digits", 1, 1),
    "7": ("digits", 1, 2),
    "8": ("digits", 1, 3),
    "9": ("digits", 1, 4),
    "!": ("digits", 2, 0),
    "?": ("digits", 2, 1),
    "/": ("digits", 2, 4),
    "-": ("digits", 2, 5),
}


@dataclass(slots=True)
class GbaKeyboardObservation:
    """Pure-screen visual reading of a Gen 3 GBA text-entry naming keyboard (zero WRAM)."""

    page: str  # "upper" | "lower" | "digits"
    cursor: tuple[int, int] | str  # (row, col) on char grid, or "right_panel"
    has_typed_chars: bool


def lookup_gba_keyboard_char(ch: str) -> tuple[str, int, int] | None:
    """Return `(page, row, col)` for a supported Gen 3 GBA naming keyboard character."""
    return _GBA_KB_CHAR_MAP.get(ch)


def detect_text_entry_screen(rgb: np.ndarray) -> bool:
    """Detect a Gen 3 GBA full-screen text-entry / naming keyboard purely from 240x160 RGB pixels."""
    if rgb.ndim != 3 or rgb.shape[0] < 156 or rgb.shape[1] < 236:
        return False
    arr = rgb.astype(np.float32)
    top_bar = arr[0:14, 0:96, :]
    if float(np.max(top_bar.std(axis=(0, 1)))) >= 5.0 or float(top_bar.mean()) < 25.0:
        return False
    mid_card = arr[24:76, 40:200, :]
    mid_white = float(
        np.mean((mid_card[:, :, 0] >= 240) & (mid_card[:, :, 1] >= 240) & (mid_card[:, :, 2] >= 240))
    )
    if mid_white < 0.50:
        return False
    kb_panel = arr[86:150, 20:172, :]
    kb_white = float(
        np.mean((kb_panel[:, :, 0] >= 240) & (kb_panel[:, :, 1] >= 240) & (kb_panel[:, :, 2] >= 240))
    )
    return kb_white < 0.35


def inspect_text_entry_keyboard(rgb: np.ndarray) -> GbaKeyboardObservation | None:
    """Read active keyboard page, blink-invariant cursor `(row, col)` / `right_panel`, and typed-slot status."""
    if not detect_text_entry_screen(rgb):
        return None
    med = np.median(rgb[88:148, 24:168, :].reshape(-1, 3), axis=0)
    if float(med[2]) > float(med[0]) + 25.0:
        page = "upper"
    elif float(med[0]) > float(med[1]) + 25.0:
        page = "lower"
    else:
        page = "digits"

    cols = _GBA_KB_COL_XS_DIGITS if page == "digits" else _GBA_KB_COL_XS_ALPHA
    best_score = 0.0
    best_rc: tuple[int, int] | None = None
    for r, cy in enumerate(_GBA_KB_ROW_YS):
        y_top = int(cy - 7)
        y_bot = int(cy + 8)
        for c, cx in enumerate(cols):
            x0, x1 = int(cx - 4), int(cx + 5)
            strip = np.concatenate([rgb[y_top, x0:x1, 0], rgb[y_bot, x0:x1, 0]])
            score = float(np.mean(strip >= 230))
            if score > best_score:
                best_score = score
                best_rc = (r, c)

    cursor: tuple[int, int] | str = best_rc if (best_rc is not None and best_score >= 0.35) else "right_panel"
    has_typed_chars = bool(float(np.mean(rgb[50:62, 96:162, 0] < 150)) > 0.005)
    return GbaKeyboardObservation(page=page, cursor=cursor, has_typed_chars=has_typed_chars)


def _screen_wide_animation(pre_rgb: np.ndarray, post_rgb: np.ndarray) -> bool:
    """Detect cutscene camera scroll/fades affecting >=20 tiles outside player sprite."""
    a = pre_rgb.astype(np.int16)
    b = post_rgb.astype(np.int16)
    if a.shape != b.shape or a.shape[0] != 160 or a.shape[1] != 240:
        return False
    diff = np.abs(a - b)
    diff[64:96, 112:128, :] = 0
    if float(diff.mean() / 255.0) > 0.035:
        return True
    tile_diffs = diff.reshape(10, 16, 15, 16, diff.shape[2]).mean(axis=(1, 3, 4)) / 255.0
    return int(np.sum(tile_diffs > 0.025)) >= 20


class VisualOdometry:
    """100% Pure-Screen 16px tile-shift visual odometry & room-graph pose tracker (zero WRAM).

    Derives `MOVED`, `JUMPED`, `BLOCKED`, `ANIMATING`, and `WARPED` solely from consecutive
    240x160 RGB screen frames and controller inputs, maintaining exact local `(x, y)` coordinates
    per area and linking bidirectional doorways via `WorldMemory`.
    """

    def __init__(self) -> None:
        self.pose = VisualPose()
        self._next_area_seq: int = 1
        self._roi_mask = np.ones((160, 240), dtype=bool)
        # Exclude 16x32 center player sprite and optional top-left area-name popup banner
        self._roi_mask[64:96, 112:128] = False
        self._roi_mask[0:26, 0:136] = False

    def reset(self) -> None:
        self.pose = VisualPose()
        self._next_area_seq = 1

    def _allocate_area(self) -> tuple[str, str]:
        area_id = f"area_{self._next_area_seq}"
        area_label = f"Area #{self._next_area_seq}"
        self._next_area_seq += 1
        return area_id, area_label

    def ensure_initialized(self, scene: str, world: WorldMemory) -> VisualPose:
        """Initialize `area_1@(0,0)` on the first overworld frame seen after boot/intro."""
        if scene == "overworld" and not self.pose.in_overworld:
            area_id, area_label = self._allocate_area()
            self.pose = VisualPose(
                in_overworld=True,
                area_id=area_id,
                area_label=area_label,
                x=0,
                y=0,
            )
            world.record_visit(area_id, area_label, 0, 0)
        return self.pose

    def set_area_label(self, label: str, world: WorldMemory) -> None:
        cleaned = " ".join(label.strip().split())[:40]
        if cleaned and self.pose.in_overworld and self.pose.area_id:
            self.pose.area_label = cleaned
            topo = world.get_or_create_map(self.pose.area_id, cleaned)
            topo.map_name = cleaned

    def compute_shift_scores(
        self,
        pre_rgb: np.ndarray,
        post_rgb: np.ndarray,
        direction: str,
    ) -> tuple[float, float, float, float]:
        """Return `(s0, s1_16px, s2_32px, shalf_8px)` background match ratios in `[0.0, 1.0]`."""
        if pre_rgb.shape != (160, 240, 3) or post_rgb.shape != (160, 240, 3):
            return 0.0, 0.0, 0.0, 0.0
        a = pre_rgb.astype(np.int16)
        b = post_rgb.astype(np.int16)
        non_black_a = np.max(a, axis=2) >= 10
        non_black_b = np.max(b, axis=2) >= 10
        roi = self._roi_mask

        def _match(dx_px: int, dy_px: int) -> float:
            y0_a = max(0, dy_px)
            y1_a = min(160, 160 + dy_px)
            y0_b = max(0, -dy_px)
            y1_b = min(160, 160 - dy_px)
            x0_a = max(0, dx_px)
            x1_a = min(240, 240 + dx_px)
            x0_b = max(0, -dx_px)
            x1_b = min(240, 240 - dx_px)
            sub_a = a[y0_a:y1_a, x0_a:x1_a]
            sub_b = b[y0_b:y1_b, x0_b:x1_b]
            m = (
                roi[y0_a:y1_a, x0_a:x1_a]
                & roi[y0_b:y1_b, x0_b:x1_b]
                & (non_black_a[y0_a:y1_a, x0_a:x1_a] | non_black_b[y0_b:y1_b, x0_b:x1_b])
            )
            if int(np.sum(m)) < 200:
                return 0.0
            pix_ok = np.max(np.abs(sub_a - sub_b), axis=2) <= 12
            return float(np.mean(pix_ok[m]))

        ux, uy = DIR_DELTAS[direction]
        return (
            _match(0, 0),
            _match(ux * 16, uy * 16),
            _match(ux * 32, uy * 32),
            _match(ux * 8, uy * 8),
        )

    def observe_step(
        self,
        *,
        pre_rgb: np.ndarray,
        post_rgb: np.ndarray,
        pre_scene: str,
        post_scene: str,
        action: str,
        world: WorldMemory,
        step: int,
        saw_fade: bool = False,
    ) -> tuple[str, VisualPose]:
        """Update `VisualPose` and `WorldMemory` from a single pure-screen action transition."""
        act = action.upper().strip()

        if pre_scene != "overworld":
            if post_scene == "overworld":
                self.ensure_initialized("overworld", world)
            diff_mean = float(np.abs(pre_rgb.astype(np.int16) - post_rgb.astype(np.int16)).mean() / 255.0)
            return ("VISUAL_ADVANCE" if diff_mean > 0.002 else "VISUAL_STATIC"), self.pose

        self.ensure_initialized("overworld", world)

        # Non-movement action while in overworld (e.g. A to talk, START for menu, WAIT)
        if act not in DIR_DELTAS:
            diff_mean = float(np.abs(pre_rgb.astype(np.int16) - post_rgb.astype(np.int16)).mean() / 255.0)
            return ("VISUAL_ADVANCE" if diff_mean > 0.002 else "VISUAL_STATIC"), self.pose

        # Movement triggered a dialog, battle, or menu (e.g. trainer sightline or wild grass encounter)
        if post_scene != "overworld":
            return "VISUAL_ADVANCE", self.pose

        prev_area = self.pose.area_id
        prev_label = self.pose.area_label
        px, py = self.pose.x, self.pose.y
        dx, dy = DIR_DELTAS[act]

        s0, s1, s2, shalf = self.compute_shift_scores(pre_rgb, post_rgb, act)

        # 1. Door / Stairs / Cave WARP
        if saw_fade or max(s0, s1, s2, shalf) < 0.45:
            dest_area = ""
            dest_label = ""
            nx, ny = 0, 0
            topo = world.maps.get(prev_area)
            if topo is not None:
                # Re-use previously mapped outbound warp edge if known
                known_out = topo.warp_edges.get((px, py, act))
                if known_out is not None and known_out.dest_map_key:
                    dest_area = known_out.dest_map_key
                    dest_label = known_out.dest_map_name or dest_area
                    nx, ny = known_out.dest_x, known_out.dest_y
                else:
                    # Stepping back out an arrival doorway (e.g. standing on south exit mat and pushing DOWN)
                    known_entry = topo.warp_tiles.get((px, py))
                    if known_entry is not None and known_entry.dest_map_key and (
                        not known_entry.via_dir or known_entry.via_dir == act
                    ):
                        dest_area = known_entry.dest_map_key
                        dest_label = known_entry.dest_map_name or dest_area
                        nx, ny = known_entry.dest_x, known_entry.dest_y

            if not dest_area:
                dest_area, dest_label = self._allocate_area()
                nx, ny = 0, 0

            self.pose = VisualPose(
                in_overworld=True,
                area_id=dest_area,
                area_label=dest_label,
                x=nx,
                y=ny,
            )
            world.record_move(
                prev_map_key=prev_area,
                prev_map_name=prev_label,
                px=px,
                py=py,
                direction=act,
                cur_map_key=dest_area,
                cur_map_name=dest_label,
                cx=nx,
                cy=ny,
                step=step,
            )
            return "WARPED", self.pose

        # 2. One-way 2-tile ledge jump (32px shift)
        if s2 > s0 + 0.12 and s2 > s1 + 0.08 and s2 >= 0.55:
            nx, ny = px + 2 * dx, py + 2 * dy
            self.pose.x, self.pose.y = nx, ny
            world.record_move(
                prev_map_key=prev_area,
                prev_map_name=prev_label,
                px=px,
                py=py,
                direction=act,
                cur_map_key=prev_area,
                cur_map_name=prev_label,
                cx=nx,
                cy=ny,
                step=step,
            )
            return "JUMPED", self.pose

        # 3. Clean 1-tile walk (16px shift, or 8px door-walk step)
        if (s1 > s0 + 0.08 and s1 >= 0.55) or (shalf > s0 + 0.12 and shalf >= 0.65):
            nx, ny = px + dx, py + dy
            self.pose.x, self.pose.y = nx, ny
            world.record_move(
                prev_map_key=prev_area,
                prev_map_name=prev_label,
                px=px,
                py=py,
                direction=act,
                cur_map_key=prev_area,
                cur_map_name=prev_label,
                cx=nx,
                cy=ny,
                step=step,
            )
            return "MOVED", self.pose

        # 4. Scripted cutscene / camera pan vs genuine solid wall / NPC block
        if s0 < 0.80 and _screen_wide_animation(pre_rgb, post_rgb):
            return "ANIMATING", self.pose

        world.record_blocked(
            map_key=prev_area,
            map_name=prev_label,
            x=px,
            y=py,
            direction=act,
            step=step,
        )
        return "BLOCKED", self.pose

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": self.pose.to_dict(),
            "next_area_seq": self._next_area_seq,
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            self.reset()
            return
        self.pose = VisualPose.from_dict(data.get("pose"))
        self._next_area_seq = max(1, int(data.get("next_area_seq", 1)))
