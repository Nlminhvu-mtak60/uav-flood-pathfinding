"""Hai thuật toán tìm đường chính cho UAV cứu trợ vùng lũ Việt Nam:
  1. Greedy Best-First Search
  2. A*

Mỗi thuật toán có 2 trạng thái đối chiếu trực tiếp:
  * Trước cải tiến (improved=False):
      - Mọi bước trên lưới tính chi phí đồng nhất (= 1.0), chưa xét năng lượng leo/hạ bất đối xứng
        và chưa xét phạt vùng rủi ro dây điện hạ thế / ngọn tre ở tầng thấp (z=1).
      - Phá hòa theo thứ tự thêm FIFO; giữ nguyên quỹ đạo bậc thang nối tâm ô lưới.
  * Sau cải tiến (improved=True):
      1. Hàm chi phí vật lý bất đối xứng (vertical_up, vertical_down) + phạt rủi ro tầm thấp z=1
         (low_altitude_penalty), đi kèm heuristic bất đối xứng nhất quán 100%:
             h(n) = |dx| + |dy| + c_up * max(0, zG - z) + c_down * max(0, z - zG)
      2. Phá hòa hướng đích: ưu tiên h(n) nhỏ hơn và độ lệch tích có hướng khỏi trục S->G nhỏ nhất.
      3. Rút gọn & làm mượt theo tầm nhìn thẳng 3D (3D Line-of-Sight Pruning) an toàn,
         tránh cả vật cản cứng (mã 1), vùng cấm bay (mã 2) lẫn vùng dây điện hạ thế (mã 3).
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

from .world import Cell, Point3D, World

BASE_ALGORITHMS = ["Greedy", "A*"]

ALGO_LABELS = {
    "Greedy": "Greedy Best-First",
    "A*": "A*",
}


def variant_label(algorithm: str, improved: bool) -> str:
    base = ALGO_LABELS.get(algorithm, algorithm)
    return f"{base} (Sau cải tiến)" if improved else f"{base} (Trước cải tiến)"


@dataclass
class SearchResult:
    algorithm: str          # "Greedy" | "A*"
    improved: bool          # False = Trước cải tiến, True = Sau cải tiến
    found: bool
    grid_path: list[Cell]
    path: list[Point3D]
    grid_cost: float | None
    energy_cost: float | None
    euclidean_length: float | None
    meters_length: float | None
    risk_hits: int | None
    turns: int | None
    expanded: int
    events: list[tuple[Cell, float, float, float]] = field(default_factory=list)
    generated: int = 0

    @property
    def label(self) -> str:
        return variant_label(self.algorithm, self.improved)

    @property
    def steps(self) -> int | None:
        return len(self.grid_path) - 1 if self.found else None

    @property
    def waypoints(self) -> int | None:
        return len(self.path) if self.found else None


def heuristic(world: World, a: Cell, goal: Cell, use_weights: bool = True) -> float:
    """Heuristic Manhattan 3D bất đối xứng theo chiều leo lên / hạ xuống:
    bảo toàn tuyệt đối tính nhất quán (consistent) và chấp nhận được (admissible) khi vertical_down < 1."""
    dx = abs(a[0] - goal[0])
    dy = abs(a[1] - goal[1])
    dz = goal[2] - a[2]
    if not use_weights:
        return float(dx + dy + abs(dz))
    hz = (world.vertical_up * dz) if dz > 0 else (world.vertical_down * (-dz))
    return dx + dy + hz


def _line_deviation_sq(node: Cell, start: Cell, goal: Cell) -> float:
    ux, uy, uz = node[0] - start[0], node[1] - start[1], node[2] - start[2]
    vx, vy, vz = goal[0] - start[0], goal[1] - start[1], goal[2] - start[2]
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    return float(cx * cx + cy * cy + cz * cz)


def reconstruct(parent: dict[Cell, Cell | None], goal: Cell) -> list[Cell]:
    path: list[Cell] = []
    node: Cell | None = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def _finalize(world: World, algo: str, improved: bool, parent: dict[Cell, Cell | None],
              goal: Cell, expanded: int, events: list, generated: int) -> SearchResult:
    grid_path = reconstruct(parent, goal)
    traj: list[Point3D] = (
        world.smooth_path(grid_path) if improved else [tuple(float(v) for v in c) for c in grid_path]
    )
    return SearchResult(
        algorithm=algo,
        improved=improved,
        found=True,
        grid_path=grid_path,
        path=traj,
        grid_cost=round(world.path_cost(grid_path, use_weights=True), 4),
        energy_cost=round(world.trajectory_energy(traj), 4),
        euclidean_length=round(world.euclidean_length(traj), 4),
        meters_length=round(world.meters_length(traj), 1),
        risk_hits=world.count_risk_exposures(traj),
        turns=world.count_turns(traj),
        expanded=expanded,
        events=events,
        generated=generated,
    )


def _fail(algo: str, improved: bool, expanded: int, events: list, generated: int) -> SearchResult:
    return SearchResult(
        algo, improved, False, [], [], None, None, None, None, None, None, expanded, events, generated
    )


# ---------------------------------------------------------------------- 1. Greedy Best-First Search
def greedy(world: World, start: Cell, goal: Cell, improved: bool = False, record: bool = False) -> SearchResult:
    world.validate_endpoints(start, goal)
    counter = 0
    parent: dict[Cell, Cell | None] = {start: None}
    g = {start: 0.0}

    def h_fn(c: Cell) -> float:
        return heuristic(world, c, goal, use_weights=improved)

    def key_fn(c: Cell, cnt: int) -> tuple:
        h = h_fn(c)
        if improved:
            # Cộng phạt cục bộ nếu bước trực tiếp vào vùng dây điện rủi ro ở z=1
            local_risk = (world.low_altitude_penalty - 1.0) if c in world.risk else 0.0
            return (h + local_risk, _line_deviation_sq(c, start, goal), cnt)
        return (h, cnt)

    open_heap = [(*key_fn(start, counter), start)]
    expanded, generated, events = 0, 1, []
    while open_heap:
        entry = heapq.heappop(open_heap)
        node = entry[-1]
        h = entry[0]
        if node == goal:
            return _finalize(world, "Greedy", improved, parent, goal, expanded, events, generated)
        expanded += 1
        if record:
            events.append((node, g[node], h, h))
        for n in world.neighbors(node):
            if n not in parent:
                parent[n] = node
                g[n] = g[node] + world.step_cost(node, n, use_weights=improved)
                counter += 1
                heapq.heappush(open_heap, (*key_fn(n, counter), n))
                generated += 1
    return _fail("Greedy", improved, expanded, events, generated)


# ---------------------------------------------------------------------- 2. A*
def astar(world: World, start: Cell, goal: Cell, improved: bool = False, record: bool = False) -> SearchResult:
    world.validate_endpoints(start, goal)
    counter = 0
    g: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell | None] = {start: None}

    def h_fn(c: Cell) -> float:
        return heuristic(world, c, goal, use_weights=improved)

    def key_fn(c: Cell, g_val: float, cnt: int) -> tuple:
        h = h_fn(c)
        f = g_val + h
        if improved:
            return (round(f, 9), round(h, 9), _line_deviation_sq(c, start, goal), cnt)
        return (round(f, 9), cnt)

    open_heap = [(*key_fn(start, 0.0, counter), 0.0, start)]
    closed: set[Cell] = set()
    expanded, generated, events = 0, 1, []
    while open_heap:
        entry = heapq.heappop(open_heap)
        g_node, node = entry[-2], entry[-1]
        if node in closed or g_node > g[node] + 1e-12:
            continue
        if node == goal:
            return _finalize(world, "A*", improved, parent, goal, expanded, events, generated)
        closed.add(node)
        expanded += 1
        if record:
            h = h_fn(node)
            events.append((node, g_node, h, g_node + h))
        for n in world.neighbors(node):
            if n in closed:
                continue
            ng = g_node + world.step_cost(node, n, use_weights=improved)
            if ng + 1e-12 < g.get(n, float("inf")):
                g[n] = ng
                parent[n] = node
                counter += 1
                heapq.heappush(open_heap, (*key_fn(n, ng, counter), ng, n))
                generated += 1
    return _fail("A*", improved, expanded, events, generated)


def run_search(algo: str, world: World, start: Cell, goal: Cell,
               improved: bool = False, record: bool = False) -> SearchResult:
    if algo == "Greedy":
        return greedy(world, start, goal, improved=improved, record=record)
    if algo == "A*":
        return astar(world, start, goal, improved=improved, record=record)
    raise KeyError(f"Chỉ hỗ trợ 2 thuật toán chính {BASE_ALGORITHMS}, nhận được: {algo}")


# ---------------------------------------------------------------------- Đối chiếu nội bộ cho kiểm thử (tests/)
def bfs_reference(world: World, start: Cell, goal: Cell) -> list[Cell]:
    world.validate_endpoints(start, goal)
    parent: dict[Cell, Cell | None] = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == goal:
            return reconstruct(parent, goal)
        for v in world.neighbors(u):
            if v not in parent:
                parent[v] = u
                q.append(v)
    return []


def dijkstra_reference(world: World, start: Cell, goal: Cell, use_weights: bool = True) -> float | None:
    world.validate_endpoints(start, goal)
    g: dict[Cell, float] = {start: 0.0}
    pq = [(0.0, 0, start)]
    cnt = 0
    closed: set[Cell] = set()
    while pq:
        d, _, u = heapq.heappop(pq)
        if u in closed:
            continue
        if u == goal:
            return round(d, 4)
        closed.add(u)
        for v in world.neighbors(u):
            nd = d + world.step_cost(u, v, use_weights=use_weights)
            if nd + 1e-12 < g.get(v, float("inf")):
                g[v] = nd
                cnt += 1
                heapq.heappush(pq, (nd, cnt, v))
    return None
