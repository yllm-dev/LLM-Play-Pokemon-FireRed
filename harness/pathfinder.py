from __future__ import annotations

import heapq

from harness.world_memory import DIR_DELTAS, WorldMemory

_DIRECTION_BIAS: dict[str, tuple[int, int]] = {
    "UP": (0, -1),
    "NORTH": (0, -1),
    "DOWN": (0, 1),
    "SOUTH": (0, 1),
    "LEFT": (-1, 0),
    "WEST": (-1, 0),
    "RIGHT": (1, 0),
    "EAST": (1, 0),
}


class DirectedGridPathfinder:
    """Deterministic A* pathfinder & frontier explorer over directed `WorldMemory` topology.

    Guarantees:
    - Respects directed solid walls and TTL-expiring wandering NPC blocks.
    - Supports observed one-way ledge jumps (`jump_edges`).
    - Forbids stepping onto known `warp_tiles` or traversing `warp_edges` unless explicitly
      allowed at the goal (`allow_warp_at_goal=True`), eliminating accidental door/stairs bounce.
    """

    def find_path(
        self,
        world: WorldMemory,
        map_key: str,
        start: tuple[int, int],
        goal: tuple[int, int],
        current_step: int = 0,
        allow_warp_at_goal: bool = False,
        max_expansions: int = 600,
        max_radius: int = 28,
    ) -> list[str] | None:
        if start == goal:
            return []

        world.prune_expired_temp_edges(map_key, current_step)
        topo = world.maps.get(map_key)
        visited_known = topo.visited_tiles if topo is not None else set()

        min_x = min(start[0], goal[0]) - max_radius
        max_x = max(start[0], goal[0]) + max_radius
        min_y = min(start[1], goal[1]) - max_radius
        max_y = max(start[1], goal[1]) + max_radius

        def _h(pos: tuple[int, int]) -> float:
            return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))

        # Priority queue entries: (f_score, g_score, x, y)
        open_heap: list[tuple[float, float, int, int]] = [(_h(start), 0.0, start[0], start[1])]
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
        closed: set[tuple[int, int]] = set()

        expansions = 0
        while open_heap and expansions < max_expansions:
            _, cur_g, cx, cy = heapq.heappop(open_heap)
            cur = (cx, cy)
            if cur in closed:
                continue
            if cur == goal:
                return self._reconstruct(came_from, start, goal)
            closed.add(cur)
            expansions += 1

            for direction, (dx, dy) in DIR_DELTAS.items():
                if world.is_edge_blocked(map_key, cx, cy, direction, current_step):
                    continue

                jump_land = world.get_jump_landing(map_key, cx, cy, direction)
                nxt = jump_land if jump_land is not None else (cx + dx, cy + dy)
                nx, ny = nxt

                if not (min_x <= nx <= max_x and min_y <= ny <= max_y):
                    continue

                is_goal = nxt == goal
                # Strict anti-warp-bounce rule: never step into known warps unless explicitly targeting that goal.
                if world.is_warp_edge(map_key, cx, cy, direction):
                    if not (allow_warp_at_goal and is_goal):
                        continue
                if world.is_warp_tile(map_key, nx, ny):
                    if not (allow_warp_at_goal and is_goal):
                        continue

                # Mild preference for verified walkable tiles over unvisited unknowns
                step_cost = 1.0 if nxt in visited_known else 1.35
                tentative_g = cur_g + step_cost
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = (cur, direction)
                    heapq.heappush(open_heap, (tentative_g + _h(nxt), tentative_g, nx, ny))

        return None

    def find_nearest_frontier(
        self,
        world: WorldMemory,
        map_key: str,
        start: tuple[int, int],
        current_step: int = 0,
        preferred_direction: str | None = None,
        max_expansions: int = 400,
    ) -> tuple[tuple[int, int], list[str]] | None:
        """Find a reachable unvisited tile adjacent to explored space, optionally biased by direction."""
        world.prune_expired_temp_edges(map_key, current_step)
        topo = world.maps.get(map_key)
        visited_known = topo.visited_tiles if topo is not None else set()

        pref_vec = _DIRECTION_BIAS.get((preferred_direction or "").strip().upper())

        def _frontier_priority(pos: tuple[int, int], dist: float) -> float:
            if pref_vec is None:
                return dist
            dx = pos[0] - start[0]
            dy = pos[1] - start[1]
            alignment = dx * pref_vec[0] + dy * pref_vec[1]
            # Reward tiles lying along preferred direction while keeping distance dominant
            return dist - 0.55 * alignment

        open_heap: list[tuple[float, float, int, int]] = [(0.0, 0.0, start[0], start[1])]
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
        closed: set[tuple[int, int]] = set()

        best_candidate: tuple[float, tuple[int, int]] | None = None
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, cur_g, cx, cy = heapq.heappop(open_heap)
            cur = (cx, cy)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1

            # Found an unvisited frontier tile (not start itself)
            if cur != start and cur not in visited_known:
                score = _frontier_priority(cur, cur_g)
                if best_candidate is None or score < best_candidate[0]:
                    best_candidate = (score, cur)
                # If no directional bias, first Dijkstra pop is strictly optimal
                if pref_vec is None:
                    break
                continue

            # Only expand further from visited tiles (or start) so frontiers sit directly on the explored boundary
            if cur != start and cur not in visited_known:
                continue

            for direction, (dx, dy) in DIR_DELTAS.items():
                if world.is_edge_blocked(map_key, cx, cy, direction, current_step):
                    continue
                if world.is_warp_edge(map_key, cx, cy, direction):
                    continue
                jump_land = world.get_jump_landing(map_key, cx, cy, direction)
                nxt = jump_land if jump_land is not None else (cx + dx, cy + dy)
                nx, ny = nxt
                if world.is_warp_tile(map_key, nx, ny):
                    continue
                if abs(nx - start[0]) > 20 or abs(ny - start[1]) > 20:
                    continue

                tentative_g = cur_g + 1.0
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = (cur, direction)
                    prio = _frontier_priority(nxt, tentative_g)
                    heapq.heappush(open_heap, (prio, tentative_g, nx, ny))

        if best_candidate is None:
            return None
        target = best_candidate[1]
        return target, self._reconstruct(came_from, start, target)

    def simulate_path_tiles(
        self,
        world: WorldMemory,
        map_key: str,
        start: tuple[int, int],
        actions: list[str],
    ) -> list[tuple[int, int]]:
        """Project a sequence of cardinal directions into tile coordinates for HUD/vision overlays."""
        tiles: list[tuple[int, int]] = []
        cx, cy = start
        for act in actions:
            d = act.upper()
            if d not in DIR_DELTAS:
                continue
            jump = world.get_jump_landing(map_key, cx, cy, d)
            if jump is not None:
                cx, cy = jump
            else:
                dx, dy = DIR_DELTAS[d]
                cx += dx
                cy += dy
            tiles.append((cx, cy))
        return tiles

    @staticmethod
    def _reconstruct(
        came_from: dict[tuple[int, int], tuple[tuple[int, int], str]],
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[str]:
        actions: list[str] = []
        cur = goal
        while cur != start:
            prev, direction = came_from[cur]
            actions.append(direction)
            cur = prev
        actions.reverse()
        return actions
