from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emulator.base import (
    ACTION_TO_BUTTON,
    GBA_HEIGHT,
    GBA_WIDTH,
    GbaButton,
    GbaEmulator,
    PartyMember,
    WramSnapshot,
)


@dataclass(slots=True)
class _MockMapSpec:
    map_group: int
    map_num: int
    name: str
    width: int
    height: int
    walls: set[tuple[int, int]]
    grass: set[tuple[int, int]]
    warps: dict[tuple[int, int], tuple[str, int, int]]
    npcs: dict[tuple[int, int], tuple[str, str]]  # pos -> (name, dialog_or_boss)
    ground_color: tuple[int, int, int]
    alt_color: tuple[int, int, int]
    wall_color: tuple[int, int, int]


def _build_mock_maps() -> dict[str, _MockMapSpec]:
    def border_walls(w: int, h: int, exits: set[tuple[int, int]]) -> set[tuple[int, int]]:
        walls: set[tuple[int, int]] = set()
        for x in range(w):
            walls.add((x, 0))
            walls.add((x, h - 1))
        for y in range(h):
            walls.add((0, y))
            walls.add((w - 1, y))
        walls -= exits
        return walls

    pallet_exits = {(7, 0)}
    pallet_walls = border_walls(15, 10, pallet_exits) | {(3, 4), (4, 4), (10, 4), (11, 4)}
    pallet = _MockMapSpec(
        map_group=3,
        map_num=0,
        name="Pallet Town",
        width=15,
        height=10,
        walls=pallet_walls,
        grass={(6, 1), (7, 1), (8, 1)},
        warps={(7, 0): ("route_1", 7, 8)},
        npcs={(9, 5): ("Prof. Oak", "OAK: Take Bulbasaur north through Route 1 to Pewter Gym!")},
        ground_color=(122, 196, 102),
        alt_color=(110, 184, 92),
        wall_color=(46, 98, 56),
    )

    r1_exits = {(7, 0), (7, 9)}
    r1_walls = border_walls(15, 10, r1_exits) | {(5, 5), (6, 5), (9, 3), (10, 3)}
    route1 = _MockMapSpec(
        map_group=3,
        map_num=19,
        name="Route 1",
        width=15,
        height=10,
        walls=r1_walls,
        grass={(4, 6), (5, 6), (8, 5), (9, 5), (6, 2), (7, 2)},
        warps={
            (7, 9): ("pallet_town", 7, 1),
            (7, 0): ("viridian_forest", 7, 8),
        },
        npcs={(11, 6): ("Mart Clerk", "CLERK: Here is a free Potion for your journey to Viridian!")},
        ground_color=(168, 198, 112),
        alt_color=(154, 184, 102),
        wall_color=(62, 112, 54),
    )

    vf_exits = {(7, 0), (7, 9)}
    vf_walls = border_walls(15, 10, vf_exits) | {
        (4, 3), (5, 3), (6, 3), (8, 6), (9, 6), (10, 6), (5, 7), (9, 2),
    }
    viridian_forest = _MockMapSpec(
        map_group=1,
        map_num=0,
        name="Viridian Forest",
        width=15,
        height=10,
        walls=vf_walls,
        grass={(6, 5), (7, 5), (6, 4), (7, 4), (8, 4)},
        warps={
            (7, 9): ("route_1", 7, 1),
            (7, 0): ("pewter_gym", 7, 8),
        },
        npcs={(8, 3): ("Bug Catcher", "BUG CATCHER: Keep heading north to exit Viridian Forest!")},
        ground_color=(66, 128, 72),
        alt_color=(58, 116, 64),
        wall_color=(24, 64, 36),
    )

    gym_exits = {(7, 9)}
    gym_walls = border_walls(15, 10, gym_exits) | {
        (4, 4), (4, 5), (10, 4), (10, 5), (5, 2), (9, 2),
    }
    pewter_gym = _MockMapSpec(
        map_group=6,
        map_num=2,
        name="Pewter Gym",
        width=15,
        height=10,
        walls=gym_walls,
        grass=set(),
        warps={(7, 9): ("viridian_forest", 7, 1)},
        npcs={(7, 3): ("Gym Leader Brock", "BOSS:BROCK")},
        ground_color=(148, 142, 134),
        alt_color=(136, 130, 122),
        wall_color=(78, 70, 64),
    )

    return {
        "pallet_town": pallet,
        "route_1": route1,
        "viridian_forest": viridian_forest,
        "pewter_gym": pewter_gym,
    }


class MockGbaEmulator(GbaEmulator):
    """Zero-ROM deterministic GBA simulator rendering crisp 240x160 FireRed-inspired frames.

    Supports overworld checkerboard tilemaps, wall collisions (for StuckDetector verification),
    map warps, NPC dialogs, wild/Brock battles, SaveState/LoadState, and live WRAM telemetry.
    """

    def __init__(self, saves_dir: str | Path = "./saves") -> None:
        super().__init__(saves_dir=saves_dir)
        self._maps = _build_mock_maps()
        self.reset()

    @property
    def backend_name(self) -> str:
        return "mock"

    def reset(self) -> None:
        self.total_frames = 0
        self.last_action = "WAIT"
        self.map_id: str = "pallet_town"
        self.x: int = 7
        self.y: int = 6
        self.facing: str = "UP"
        self.mode: str = "overworld"  # overworld | dialog | wild_battle | trainer_battle | menu
        self.dialog_text: str = ""
        self.battle_enemy_name: str = ""
        self.battle_enemy_lv: int = 0
        self.battle_enemy_hp: int = 0
        self.battle_enemy_max_hp: int = 0
        self.battle_cursor: int = 0
        self.badge_mask: int = 0
        self.money: int = 3000
        self.party: list[PartyMember] = [
            PartyMember(
                slot=1,
                species_id=1,
                species_name="Bulbasaur",
                level=13,
                hp=38,
                max_hp=38,
            ),
            PartyMember(
                slot=2,
                species_id=16,
                species_name="Pidgey",
                level=9,
                hp=26,
                max_hp=26,
            ),
        ]
        self._step_counter: int = 0

    def step_frames(self, frames: int, held_buttons: set[GbaButton] | None = None) -> None:
        self.total_frames += max(1, frames)
        if not held_buttons:
            return
        # Process primary button press once per hold gesture
        if GbaButton.UP in held_buttons:
            self._handle_action("UP")
        elif GbaButton.DOWN in held_buttons:
            self._handle_action("DOWN")
        elif GbaButton.LEFT in held_buttons:
            self._handle_action("LEFT")
        elif GbaButton.RIGHT in held_buttons:
            self._handle_action("RIGHT")
        elif GbaButton.A in held_buttons:
            self._handle_action("A")
        elif GbaButton.B in held_buttons:
            self._handle_action("B")
        elif GbaButton.START in held_buttons:
            self._handle_action("START")

    def execute_action(
        self,
        action: str,
        scene_hint: str = "overworld",
        speed_multiplier: float = 1.0,
    ) -> int:
        act = action.upper().strip()
        self.last_action = act
        _ = (scene_hint, speed_multiplier)
        if act in ACTION_TO_BUTTON:
            self._handle_action(act)
            frames = 20 if act in {"UP", "DOWN", "LEFT", "RIGHT"} else 24
        else:
            frames = 24
        self.total_frames += frames
        return frames

    def _handle_action(self, act: str) -> None:
        self._step_counter += 1
        cur_map = self._maps[self.map_id]

        if self.mode == "dialog":
            if act in {"A", "B"}:
                self.mode = "overworld"
                self.dialog_text = ""
            return

        if self.mode == "menu":
            if act in {"B", "START"}:
                self.mode = "overworld"
            elif act == "A" and self.party:
                # Heal lead slightly in demo menu
                self.party[0].hp = self.party[0].max_hp
                self.mode = "overworld"
            return

        if self.mode in {"wild_battle", "trainer_battle"}:
            if act in {"UP", "DOWN", "LEFT", "RIGHT"}:
                self.battle_cursor = (self.battle_cursor + 1) % 4
                return
            if act == "B" and self.mode == "wild_battle":
                self.mode = "overworld"
                self.dialog_text = ""
                return
            if act == "A":
                # Vine Whip super-effective strike!
                dmg = 16 if self.mode == "trainer_battle" else 14
                self.battle_enemy_hp = max(0, self.battle_enemy_hp - dmg)
                if self.battle_enemy_hp == 0:
                    won_boss = self.mode == "trainer_battle"
                    self.mode = "dialog"
                    if won_boss:
                        self.badge_mask |= 0x01  # Boulder Badge!
                        self.money += 1400
                        self.dialog_text = "BROCK defeated! Received the BOULDER BADGE!"
                    else:
                        self.dialog_text = f"Wild {self.battle_enemy_name} fainted! Bulbasaur gained EXP!"
                else:
                    # Enemy counter-attack
                    if self.party:
                        self.party[0].hp = max(6, self.party[0].hp - 4)
            return

        # Overworld handling
        if act == "START":
            self.mode = "menu"
            return

        if act == "A":
            dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[self.facing]
            target = (self.x + dx, self.y + dy)
            if target in cur_map.npcs:
                npc_name, payload = cur_map.npcs[target]
                if payload == "BOSS:BROCK":
                    if self.badge_mask & 0x01:
                        self.mode = "dialog"
                        self.dialog_text = "BROCK: You already earned the Boulder Badge! Head east to Mt. Moon."
                    else:
                        self.mode = "trainer_battle"
                        self.battle_enemy_name = "ONIX"
                        self.battle_enemy_lv = 14
                        self.battle_enemy_hp = 32
                        self.battle_enemy_max_hp = 32
                        self.battle_cursor = 0
                else:
                    self.mode = "dialog"
                    self.dialog_text = payload
            return

        if act in {"UP", "DOWN", "LEFT", "RIGHT"}:
            self.facing = act
            dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[act]
            nx, ny = self.x + dx, self.y + dy

            if (nx, ny) in cur_map.warps:
                next_map, wx, wy = cur_map.warps[(nx, ny)]
                self.map_id = next_map
                self.x = wx
                self.y = wy
                return

            if (
                0 <= nx < cur_map.width
                and 0 <= ny < cur_map.height
                and (nx, ny) not in cur_map.walls
                and (nx, ny) not in cur_map.npcs
            ):
                self.x = nx
                self.y = ny
                # Deterministic wild battle trigger on specific grass tile every 5th grass step
                if (nx, ny) in cur_map.grass and self._step_counter % 7 == 0:
                    self.mode = "wild_battle"
                    self.battle_enemy_name = "PIDGEY" if self.map_id == "route_1" else "CATERPIE"
                    self.battle_enemy_lv = 4
                    self.battle_enemy_hp = 14
                    self.battle_enemy_max_hp = 14
                    self.battle_cursor = 0

    def read_wram_snapshot(self) -> WramSnapshot:
        cur_map = self._maps[self.map_id]
        badges = ["Boulder"] if (self.badge_mask & 0x01) else []
        return WramSnapshot(
            in_game=True,
            map_group=cur_map.map_group,
            map_num=cur_map.map_num,
            map_name=cur_map.name,
            x=self.x,
            y=self.y,
            party_count=len(self.party),
            party=[p.model_copy() for p in self.party],
            badge_mask=self.badge_mask,
            badges=badges,
            money=self.money,
            source="mock",
        )

    def get_frame_rgb(self) -> np.ndarray:
        img = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (18, 22, 32))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()

        if self.mode in {"wild_battle", "trainer_battle"}:
            self._render_battle(draw, font)
        else:
            self._render_overworld(draw, font)
            if self.mode == "dialog":
                self._render_dialog(draw, font)
            elif self.mode == "menu":
                self._render_menu(draw, font)

        return np.asarray(img, dtype=np.uint8)

    def _render_overworld(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> None:
        cur_map = self._maps[self.map_id]
        tile = 16
        # Camera keeps player centered at (7, 5) matching real GBA FireRed!
        cam_x = self.x - 7
        cam_y = self.y - 5

        for scr_y in range(10):
            for scr_x in range(15):
                wx = cam_x + scr_x
                wy = cam_y + scr_y
                x0, y0 = scr_x * tile, scr_y * tile
                x1, y1 = x0 + tile - 1, y0 + tile - 1

                if not (0 <= wx < cur_map.width and 0 <= wy < cur_map.height):
                    draw.rectangle([x0, y0, x1, y1], fill=(24, 34, 28))
                    continue

                if (wx, wy) in cur_map.walls:
                    draw.rectangle([x0, y0, x1, y1], fill=cur_map.wall_color)
                    draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], fill=(32, 68, 40))
                elif (wx, wy) in cur_map.warps:
                    draw.rectangle([x0, y0, x1, y1], fill=(235, 198, 92))
                    draw.rectangle([x0 + 3, y0 + 3, x1 - 3, y1 - 3], fill=(196, 146, 48))
                else:
                    c = cur_map.ground_color if (wx + wy) % 2 == 0 else cur_map.alt_color
                    draw.rectangle([x0, y0, x1, y1], fill=c)
                    if (wx, wy) in cur_map.grass:
                        draw.rectangle([x0 + 2, y0 + 4, x1 - 2, y1 - 2], fill=(34, 138, 62))
                        draw.line([(x0 + 4, y0 + 6), (x0 + 6, y0 + 12)], fill=(74, 194, 96))
                        draw.line([(x0 + 10, y0 + 6), (x0 + 12, y0 + 12)], fill=(74, 194, 96))

                if (wx, wy) in cur_map.npcs:
                    npc_name, _ = cur_map.npcs[(wx, wy)]
                    body = (196, 114, 52) if "Brock" in npc_name else (64, 128, 224)
                    draw.rectangle([x0 + 3, y0 + 2, x1 - 3, y1 - 2], fill=body, outline=(255, 255, 255))

        # Draw Player Sprite at center tile (7, 5)
        px0, py0 = 7 * tile, 5 * tile
        draw.rectangle([px0 + 3, py0 + 1, px0 + 12, py0 + 6], fill=(224, 48, 48))  # Red cap
        draw.rectangle([px0 + 4, py0 + 6, px0 + 11, py0 + 10], fill=(246, 206, 166))  # Face
        draw.rectangle([px0 + 3, py0 + 10, px0 + 12, py0 + 15], fill=(42, 92, 212))  # Jacket
        # Facing directional pip
        pip = {
            "UP": (px0 + 7, py0 + 0),
            "DOWN": (px0 + 7, py0 + 14),
            "LEFT": (px0 + 1, py0 + 7),
            "RIGHT": (px0 + 13, py0 + 7),
        }[self.facing]
        draw.rectangle([pip[0], pip[1], pip[0] + 2, pip[1] + 2], fill=(255, 240, 96))

        # Top-left map name badge
        draw.rectangle([2, 2, 132, 15], fill=(16, 24, 40), outline=(92, 225, 230))
        draw.text((6, 4), f"{cur_map.name} ({self.x},{self.y})", fill=(240, 248, 255), font=font)

    def _render_dialog(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> None:
        draw.rectangle([6, 114, 234, 156], fill=(248, 250, 252), outline=(36, 56, 120), width=2)
        text = self.dialog_text
        line1 = text[:34]
        line2 = text[34:68]
        draw.text((12, 122), line1, fill=(24, 28, 40), font=font)
        if line2:
            draw.text((12, 136), line2, fill=(24, 28, 40), font=font)
        draw.polygon([(222, 146), (228, 146), (225, 151)], fill=(220, 48, 48))

    def _render_menu(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> None:
        draw.rectangle([156, 8, 236, 112], fill=(248, 250, 252), outline=(44, 62, 120), width=2)
        items = ["> POKEMON", "  BAG", "  BADGES", "  SAVE", "  EXIT"]
        for i, item in enumerate(items):
            draw.text((164, 18 + i * 17), item, fill=(20, 24, 38), font=font)

    def _render_battle(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> None:
        # Sky + ground battle arena
        draw.rectangle([0, 0, GBA_WIDTH, 108], fill=(184, 228, 248))
        draw.rectangle([0, 74, GBA_WIDTH, 112], fill=(144, 206, 128))
        draw.ellipse([142, 46, 224, 78], fill=(116, 178, 102), outline=(88, 148, 76))
        draw.ellipse([18, 86, 112, 114], fill=(116, 178, 102), outline=(88, 148, 76))

        # Enemy info box
        draw.rectangle([8, 10, 126, 42], fill=(248, 248, 232), outline=(48, 56, 68), width=2)
        tag = "LEADER " if self.mode == "trainer_battle" else "WILD "
        draw.text((14, 14), f"{tag}{self.battle_enemy_name} Lv{self.battle_enemy_lv}", fill=(24, 28, 36), font=font)
        eratio = self.battle_enemy_hp / max(1, self.battle_enemy_max_hp)
        draw.rectangle([16, 29, 116, 36], fill=(56, 60, 68))
        draw.rectangle([17, 30, 17 + int(98 * eratio), 35], fill=(64, 212, 112) if eratio > 0.35 else (232, 74, 74))

        # Enemy sprite
        ecolor = (128, 128, 144) if self.battle_enemy_name == "ONIX" else (188, 144, 88)
        draw.rectangle([164, 20, 204, 62], fill=ecolor, outline=(36, 36, 44), width=2)

        # Player sprite & HP box
        draw.rectangle([42, 62, 82, 102], fill=(64, 184, 116), outline=(28, 84, 52), width=2)
        lead = self.party[0] if self.party else PartyMember(slot=1, species_id=1, species_name="Bulbasaur", level=10, hp=30, max_hp=30)
        draw.rectangle([114, 68, 232, 104], fill=(248, 248, 232), outline=(48, 56, 68), width=2)
        draw.text((120, 72), f"{lead.species_name.upper()} Lv{lead.level}", fill=(24, 28, 36), font=font)
        draw.rectangle([122, 86, 222, 92], fill=(56, 60, 68))
        draw.rectangle([123, 87, 123 + int(98 * lead.hp_ratio), 91], fill=(64, 212, 112))
        draw.text((168, 93), f"{lead.hp}/{lead.max_hp}", fill=(36, 40, 48), font=font)

        # Battle command box
        draw.rectangle([0, 108, GBA_WIDTH, GBA_HEIGHT], fill=(38, 54, 72), outline=(228, 206, 124), width=2)
        draw.text((10, 120), "What will BULBASAUR do?", fill=(248, 250, 252), font=font)
        draw.rectangle([126, 112, 236, 156], fill=(248, 250, 252), outline=(52, 68, 96), width=2)
        cmds = [("FIGHT", 134, 120), ("BAG", 188, 120), ("PKMN", 134, 138), ("RUN", 188, 138)]
        for idx, (label, cx, cy) in enumerate(cmds):
            prefix = ">" if idx == self.battle_cursor else " "
            draw.text((cx, cy), f"{prefix}{label}", fill=(24, 28, 40), font=font)

    def dump_state_bytes(self) -> bytes:
        payload: dict[str, Any] = {
            "total_frames": self.total_frames,
            "map_id": self.map_id,
            "x": self.x,
            "y": self.y,
            "facing": self.facing,
            "mode": self.mode,
            "dialog_text": self.dialog_text,
            "battle_enemy_name": self.battle_enemy_name,
            "battle_enemy_lv": self.battle_enemy_lv,
            "battle_enemy_hp": self.battle_enemy_hp,
            "battle_enemy_max_hp": self.battle_enemy_max_hp,
            "battle_cursor": self.battle_cursor,
            "badge_mask": self.badge_mask,
            "money": self.money,
            "party": [p.model_dump() for p in self.party],
            "step_counter": self._step_counter,
        }
        return json.dumps(payload).encode("utf-8")

    def load_state_bytes(self, data: bytes) -> None:
        payload = json.loads(data.decode("utf-8"))
        self.total_frames = int(payload["total_frames"])
        self.map_id = str(payload["map_id"])
        self.x = int(payload["x"])
        self.y = int(payload["y"])
        self.facing = str(payload["facing"])
        self.mode = str(payload["mode"])
        self.dialog_text = str(payload["dialog_text"])
        self.battle_enemy_name = str(payload["battle_enemy_name"])
        self.battle_enemy_lv = int(payload["battle_enemy_lv"])
        self.battle_enemy_hp = int(payload["battle_enemy_hp"])
        self.battle_enemy_max_hp = int(payload["battle_enemy_max_hp"])
        self.battle_cursor = int(payload["battle_cursor"])
        self.badge_mask = int(payload["badge_mask"])
        self.money = int(payload["money"])
        self.party = [PartyMember.model_validate(item) for item in payload["party"]]
        self._step_counter = int(payload.get("step_counter", 0))
