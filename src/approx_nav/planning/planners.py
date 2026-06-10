"""Ten grid-based path planning algorithms for occupancy grids.

All planners share the same interface:
    plan(occupancy, start, goal, cost_map=None) -> list[tuple[int,int]] | None

occupancy : (H, W) bool array, True = obstacle
start     : (row, col) tuple
goal      : (row, col) tuple
cost_map  : (H, W) float array, optional per-cell traversal cost (inf = blocked)

Returns a list of (row, col) waypoints from start to goal, or None if no path.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from typing import Protocol

import numpy as np


class Planner(Protocol):
    name: str

    def plan(
        self,
        occupancy: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
        cost_map: np.ndarray | None = None,
    ) -> list[tuple[int, int]] | None: ...


# ── helpers ──────────────────────────────────────────────────────────────

_NEIGHBORS_8 = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
]

_NEIGHBORS_4 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]


def _heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _in_bounds(r: int, c: int, H: int, W: int) -> bool:
    return 0 <= r < H and 0 <= c < W


def _reconstruct(came_from: dict, goal: tuple[int, int], start: tuple[int, int]) -> list[tuple[int, int]]:
    path = [goal]
    while path[-1] != start:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def _cell_cost(cost_map: np.ndarray | None, r: int, c: int) -> float:
    if cost_map is None:
        return 1.0
    v = float(cost_map[r, c])
    return v if math.isfinite(v) else float("inf")


# ── 1. A* Uniform ────────────────────────────────────────────────────────

class AStarUniform:
    """A* with uniform cell cost (ignores cost_map)."""
    name = "astar_uniform"

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        g = np.full((H, W), np.inf, dtype=np.float32)
        g[start] = 0.0
        came_from = {}
        heap = [(_heuristic(start, goal), 0.0, start[0], start[1])]
        closed = np.zeros_like(occupancy, dtype=bool)

        while heap:
            _, gc, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            closed[r, c] = True
            if (r, c) == goal:
                return _reconstruct(came_from, goal, start)
            for dr, dc, mc in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or closed[nr, nc]:
                    continue
                ng = gc + mc
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (ng + _heuristic((nr, nc), goal), ng, nr, nc))
        return None


# ── 2. A* Cost-Aware ─────────────────────────────────────────────────────

class AStarCostAware:
    """A* using distance-transform cost map."""
    name = "astar_cost"

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        g = np.full((H, W), np.inf, dtype=np.float32)
        g[start] = 0.0
        came_from = {}
        heap = [(_heuristic(start, goal), 0.0, start[0], start[1])]
        closed = np.zeros_like(occupancy, dtype=bool)

        while heap:
            _, gc, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            closed[r, c] = True
            if (r, c) == goal:
                return _reconstruct(came_from, goal, start)
            for dr, dc, mc in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or closed[nr, nc]:
                    continue
                cc = _cell_cost(cost_map, nr, nc)
                if not math.isfinite(cc):
                    continue
                ng = gc + mc * cc
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (ng + _heuristic((nr, nc), goal), ng, nr, nc))
        return None


# ── 3. Dijkstra ──────────────────────────────────────────────────────────

class Dijkstra:
    """Dijkstra's algorithm (uniform cost search, no heuristic)."""
    name = "dijkstra"

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        g = np.full((H, W), np.inf, dtype=np.float32)
        g[start] = 0.0
        came_from = {}
        heap = [(0.0, start[0], start[1])]
        closed = np.zeros_like(occupancy, dtype=bool)

        while heap:
            gc, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            closed[r, c] = True
            if (r, c) == goal:
                return _reconstruct(came_from, goal, start)
            for dr, dc, mc in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or closed[nr, nc]:
                    continue
                cc = _cell_cost(cost_map, nr, nc)
                if not math.isfinite(cc):
                    continue
                ng = gc + mc * cc
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (ng, nr, nc))
        return None


# ── 4. BFS Wavefront ─────────────────────────────────────────────────────

class BFSWavefront:
    """Breadth-first search on 4-connected grid (shortest hop-count path)."""
    name = "bfs_wavefront"

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        visited = np.zeros_like(occupancy, dtype=bool)
        visited[start] = True
        came_from = {}
        queue = deque([start])

        while queue:
            r, c = queue.popleft()
            if (r, c) == goal:
                return _reconstruct(came_from, goal, start)
            for dr, dc, _ in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or visited[nr, nc]:
                    continue
                visited[nr, nc] = True
                came_from[(nr, nc)] = (r, c)
                queue.append((nr, nc))
        return None


# ── 5. Theta* (any-angle planning) ───────────────────────────────────────

class ThetaStar:
    """Theta*: any-angle A* variant with line-of-sight checks."""
    name = "theta_star"

    @staticmethod
    def _line_of_sight(occupancy: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
        """Bresenham-style line-of-sight check."""
        r0, c0 = a
        r1, c1 = b
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r1 > r0 else -1
        sc = 1 if c1 > c0 else -1
        err = dr - dc
        while True:
            if occupancy[r0, c0]:
                return False
            if (r0, c0) == (r1, c1):
                return True
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r0 += sr
            if e2 < dr:
                err += dr
                c0 += sc

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        g = np.full((H, W), np.inf, dtype=np.float32)
        g[start] = 0.0
        parent: dict[tuple[int, int], tuple[int, int]] = {start: start}
        heap = [(_heuristic(start, goal), 0.0, start[0], start[1])]
        closed = np.zeros_like(occupancy, dtype=bool)

        while heap:
            _, gc, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            closed[r, c] = True
            if (r, c) == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            for dr, dc, mc in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or closed[nr, nc]:
                    continue
                # Try line-of-sight from grandparent
                p = parent[(r, c)]
                if self._line_of_sight(occupancy, p, (nr, nc)):
                    ng = g[p[0], p[1]] + _heuristic(p, (nr, nc))
                    if ng < g[nr, nc]:
                        g[nr, nc] = ng
                        parent[(nr, nc)] = p
                        heapq.heappush(heap, (ng + _heuristic((nr, nc), goal), ng, nr, nc))
                else:
                    ng = gc + mc
                    if ng < g[nr, nc]:
                        g[nr, nc] = ng
                        parent[(nr, nc)] = (r, c)
                        heapq.heappush(heap, (ng + _heuristic((nr, nc), goal), ng, nr, nc))
        return None


# ── 6. Potential Field ───────────────────────────────────────────────────

class PotentialField:
    """Artificial potential field with gradient descent + random perturbation."""
    name = "potential_field"

    def __init__(self, max_iters: int = 2000, att_gain: float = 1.0, rep_gain: float = 5.0, rep_range: int = 5) -> None:
        self.max_iters = max_iters
        self.att_gain = att_gain
        self.rep_gain = rep_gain
        self.rep_range = rep_range

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        import cv2
        H, W = occupancy.shape
        free_uint8 = (~occupancy).astype(np.uint8)
        dist = cv2.distanceTransform(free_uint8, cv2.DIST_L2, 3).astype(np.float32)
        dist = np.clip(dist, 0, self.rep_range)

        path = [start]
        cur = start
        visited = set()
        visited.add(cur)
        rng = random.Random(42)

        for _ in range(self.max_iters):
            if _heuristic(cur, goal) < 1.5:
                path.append(goal)
                return path
            best_next = None
            best_pot = float("inf")
            for dr, dc, _ in _NEIGHBORS_8:
                nr, nc = cur[0] + dr, cur[1] + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc]:
                    continue
                att = self.att_gain * _heuristic((nr, nc), goal)
                d = dist[nr, nc]
                rep = self.rep_gain * (1.0 / max(d, 0.5) - 1.0 / self.rep_range) if d < self.rep_range else 0.0
                pot = att + rep
                if (nr, nc) in visited:
                    pot += 0.5  # slight penalty to avoid loops
                if pot < best_pot:
                    best_pot = pot
                    best_next = (nr, nc)
            if best_next is None:
                return None
            # Random perturbation to escape local minima
            if best_next in visited:
                free_neighbors = [
                    (cur[0] + dr, cur[1] + dc)
                    for dr, dc, _ in _NEIGHBORS_8
                    if _in_bounds(cur[0] + dr, cur[1] + dc, H, W)
                    and not occupancy[cur[0] + dr, cur[1] + dc]
                    and (cur[0] + dr, cur[1] + dc) not in visited
                ]
                if free_neighbors:
                    best_next = rng.choice(free_neighbors)
                elif best_next in visited:
                    return None  # stuck
            cur = best_next
            visited.add(cur)
            path.append(cur)
        return None  # max iters reached


# ── 7. RRT ───────────────────────────────────────────────────────────────

class RRT:
    """Rapidly-exploring Random Tree."""
    name = "rrt"

    def __init__(self, max_iters: int = 5000, step_size: int = 3, goal_bias: float = 0.15, seed: int = 42) -> None:
        self.max_iters = max_iters
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.seed = seed

    def _steer(self, fr: tuple[int, int], to: tuple[int, int]) -> tuple[int, int]:
        d = _heuristic(fr, to)
        if d <= self.step_size:
            return to
        ratio = self.step_size / d
        nr = int(round(fr[0] + (to[0] - fr[0]) * ratio))
        nc = int(round(fr[1] + (to[1] - fr[1]) * ratio))
        return (nr, nc)

    @staticmethod
    def _collision_free(occupancy: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
        H, W = occupancy.shape
        r0, c0 = a; r1, c1 = b
        steps = max(abs(r1 - r0), abs(c1 - c0))
        if steps == 0:
            return not occupancy[r0, c0]
        for i in range(steps + 1):
            t = i / steps
            r = int(round(r0 + (r1 - r0) * t))
            c = int(round(c0 + (c1 - c0) * t))
            if not _in_bounds(r, c, H, W) or occupancy[r, c]:
                return False
        return True

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        rng = random.Random(self.seed)
        nodes = [start]
        parent = {0: -1}
        goal_threshold = self.step_size + 1

        for _ in range(self.max_iters):
            if rng.random() < self.goal_bias:
                sample = goal
            else:
                sample = (rng.randint(0, H - 1), rng.randint(0, W - 1))

            # Find nearest
            min_dist = float("inf")
            nearest_idx = 0
            for idx, node in enumerate(nodes):
                d = _heuristic(node, sample)
                if d < min_dist:
                    min_dist = d
                    nearest_idx = idx

            new_node = self._steer(nodes[nearest_idx], sample)
            if not _in_bounds(new_node[0], new_node[1], H, W):
                continue
            if not self._collision_free(occupancy, nodes[nearest_idx], new_node):
                continue

            new_idx = len(nodes)
            nodes.append(new_node)
            parent[new_idx] = nearest_idx

            if _heuristic(new_node, goal) <= goal_threshold:
                if self._collision_free(occupancy, new_node, goal):
                    nodes.append(goal)
                    parent[len(nodes) - 1] = new_idx
                    # Reconstruct
                    path = []
                    idx = len(nodes) - 1
                    while idx >= 0:
                        path.append(nodes[idx])
                        idx = parent[idx]
                    path.reverse()
                    return path
        return None


# ── 8. RRT* ──────────────────────────────────────────────────────────────

class RRTStar:
    """RRT* — optimal variant of RRT with rewiring."""
    name = "rrt_star"

    def __init__(self, max_iters: int = 5000, step_size: int = 3,
                 goal_bias: float = 0.15, rewire_radius: int = 6, seed: int = 42) -> None:
        self.max_iters = max_iters
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.rewire_radius = rewire_radius
        self.seed = seed

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        rng = random.Random(self.seed)
        nodes = [start]
        parent_map = {0: -1}
        cost = {0: 0.0}
        goal_threshold = self.step_size + 1

        for _ in range(self.max_iters):
            if rng.random() < self.goal_bias:
                sample = goal
            else:
                sample = (rng.randint(0, H - 1), rng.randint(0, W - 1))

            min_dist = float("inf")
            nearest_idx = 0
            for idx, node in enumerate(nodes):
                d = _heuristic(node, sample)
                if d < min_dist:
                    min_dist = d
                    nearest_idx = idx

            d = _heuristic(nodes[nearest_idx], sample)
            if d <= self.step_size:
                new_node = sample
            else:
                ratio = self.step_size / d
                new_node = (
                    int(round(nodes[nearest_idx][0] + (sample[0] - nodes[nearest_idx][0]) * ratio)),
                    int(round(nodes[nearest_idx][1] + (sample[1] - nodes[nearest_idx][1]) * ratio)),
                )
            if not _in_bounds(new_node[0], new_node[1], H, W) or occupancy[new_node[0], new_node[1]]:
                continue
            if not RRT._collision_free(occupancy, nodes[nearest_idx], new_node):
                continue

            # Find nearby nodes for rewiring
            nearby = []
            for idx, node in enumerate(nodes):
                if _heuristic(node, new_node) <= self.rewire_radius:
                    nearby.append(idx)

            # Choose best parent
            best_parent = nearest_idx
            best_cost = cost[nearest_idx] + _heuristic(nodes[nearest_idx], new_node)
            for idx in nearby:
                nc = cost[idx] + _heuristic(nodes[idx], new_node)
                if nc < best_cost and RRT._collision_free(occupancy, nodes[idx], new_node):
                    best_cost = nc
                    best_parent = idx

            new_idx = len(nodes)
            nodes.append(new_node)
            parent_map[new_idx] = best_parent
            cost[new_idx] = best_cost

            # Rewire
            for idx in nearby:
                nc = best_cost + _heuristic(new_node, nodes[idx])
                if nc < cost[idx] and RRT._collision_free(occupancy, new_node, nodes[idx]):
                    parent_map[idx] = new_idx
                    cost[idx] = nc

            if _heuristic(new_node, goal) <= goal_threshold:
                if RRT._collision_free(occupancy, new_node, goal):
                    nodes.append(goal)
                    parent_map[len(nodes) - 1] = new_idx
                    cost[len(nodes) - 1] = best_cost + _heuristic(new_node, goal)
                    path = []
                    idx = len(nodes) - 1
                    while idx >= 0:
                        path.append(nodes[idx])
                        idx = parent_map[idx]
                    path.reverse()
                    return path
        return None


# ── 9. PRM (Probabilistic Roadmap) ──────────────────────────────────────

class PRM:
    """Probabilistic Roadmap planner."""
    name = "prm"

    def __init__(self, num_samples: int = 500, k_neighbors: int = 8, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.k_neighbors = k_neighbors
        self.seed = seed

    def plan(self, occupancy, start, goal, cost_map=None):
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        rng = random.Random(self.seed)

        # Sample free nodes
        nodes = [start, goal]
        for _ in range(self.num_samples):
            r, c = rng.randint(0, H - 1), rng.randint(0, W - 1)
            if not occupancy[r, c]:
                nodes.append((r, c))

        # Build adjacency
        n = len(nodes)
        adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n)}
        for i in range(n):
            dists = [(j, _heuristic(nodes[i], nodes[j])) for j in range(n) if j != i]
            dists.sort(key=lambda x: x[1])
            for j, d in dists[:self.k_neighbors]:
                if RRT._collision_free(occupancy, nodes[i], nodes[j]):
                    adj[i].append((j, d))
                    adj[j].append((i, d))

        # Dijkstra from node 0 (start) to node 1 (goal)
        dist = [float("inf")] * n
        dist[0] = 0.0
        came_from = [-1] * n
        heap = [(0.0, 0)]
        visited = [False] * n

        while heap:
            dc, u = heapq.heappop(heap)
            if visited[u]:
                continue
            visited[u] = True
            if u == 1:
                path = []
                idx = 1
                while idx >= 0:
                    path.append(nodes[idx])
                    idx = came_from[idx]
                path.reverse()
                return path
            for v, w in adj[u]:
                if not visited[v]:
                    nd = dc + w
                    if nd < dist[v]:
                        dist[v] = nd
                        came_from[v] = u
                        heapq.heappush(heap, (nd, v))
        return None


# ── 10. D* Lite (simplified) ────────────────────────────────────────────

class DStarLite:
    """Simplified D* Lite for static grids (equivalent to backward A*)."""
    name = "dstar_lite"

    def plan(self, occupancy, start, goal, cost_map=None):
        """D* Lite runs A* from goal to start (backward search)."""
        if occupancy[start] or occupancy[goal]:
            return None
        H, W = occupancy.shape
        g = np.full((H, W), np.inf, dtype=np.float32)
        g[goal] = 0.0
        came_from = {}
        heap = [(_heuristic(goal, start), 0.0, goal[0], goal[1])]
        closed = np.zeros_like(occupancy, dtype=bool)

        while heap:
            _, gc, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            closed[r, c] = True
            if (r, c) == start:
                # Reconstruct forward path
                path = [start]
                while path[-1] != goal:
                    path.append(came_from[path[-1]])
                return path
            for dr, dc, mc in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not _in_bounds(nr, nc, H, W) or occupancy[nr, nc] or closed[nr, nc]:
                    continue
                cc = _cell_cost(cost_map, nr, nc)
                if not math.isfinite(cc):
                    continue
                ng = gc + mc * cc
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (ng + _heuristic((nr, nc), start), ng, nr, nc))
        return None


# ── Registry ─────────────────────────────────────────────────────────────

AVAILABLE_PLANNERS: dict[str, Planner] = {
    "astar_uniform": AStarUniform(),
    "astar_cost": AStarCostAware(),
    "dijkstra": Dijkstra(),
    "bfs_wavefront": BFSWavefront(),
    "theta_star": ThetaStar(),
    "potential_field": PotentialField(),
    "rrt": RRT(),
    "rrt_star": RRTStar(),
    "prm": PRM(),
    "dstar_lite": DStarLite(),
}

PLANNER_LABELS: dict[str, str] = {
    "astar_uniform": "A* Uniform",
    "astar_cost": "A* Cost-Aware",
    "dijkstra": "Dijkstra",
    "bfs_wavefront": "BFS Wavefront",
    "theta_star": "Theta*",
    "potential_field": "Potential Field",
    "rrt": "RRT",
    "rrt_star": "RRT*",
    "prm": "PRM",
    "dstar_lite": "D* Lite",
}
