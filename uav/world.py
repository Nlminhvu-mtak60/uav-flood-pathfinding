"""Mô hình lưới Voxel 3D chuẩn hóa cho vùng lũ Việt Nam (theo dac_ta_ban_do_uav_vung_lu_vn.md):
  - Kích thước chuẩn: 30 x 30 x 6 ô  <=>  300m x 300m x 18m ngoài thực địa
    (mỗi đơn vị ngang dx = dy = 10m; mỗi tầng cao dz = 3m, ký hiệu 1T..6T).
  - Bốn mã ô chuẩn trên `voxel_grid()`:
      0 : Không gian trống (Free space)
      1 : Vật cản cứng (nhà dân, trường/kho/cao ốc, đồi núi, lũy tre, cột BTS)
      2 : Vùng cấm bay NFZ (trực thăng cứu hộ, hành lang lưới điện cao thế 110–220kV)
      3 : Vùng rủi ro tầm thấp ở z=1 (dây điện hạ thế, cáp viễn thông, ngọn tre mấp mé mặt lũ)
  - Trọng số chi phí bất đối xứng (vertical_up, vertical_down) & phạt rủi ro tầm thấp (low_altitude_penalty).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

Cell = tuple[int, int, int]
Point3D = tuple[float, float, float]

XY_METERS = 10.0    # 1 ô ngang = 10m thực địa
Z_METERS = 3.0      # 1 tầng z  = 3m thực địa

DIRECTIONS: tuple[Cell, ...] = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)

BUILDING_KINDS = ("house", "building", "hill", "tree", "tower", "nofly")


@dataclass(frozen=True)
class Building:
    """Khối công trình hoặc địa hình trên lưới: dấu chân [x0..x1] x [y0..y1], cao H tầng (1..nz).

    kind:
      - "house"   : Nhà dân cấp 4 / nhà ống 1T–2T (mái tôn, mái ngói)
      - "building": Trường học tránh lũ, trạm y tế, nhà kho, chung cư kiên cố (xám bê tông)
      - "hill"    : Sườn đồi / vách núi dốc vùng ngầm tràn miền núi – trung du
      - "tree"    : Lũy tre làng / rặng cây ngập nước
      - "tower"   : Trạm viễn thông BTS / trụ điện
      - "nofly"   : Vùng cấm bay NFZ (trực thăng cứu hộ / hành lang điện cao thế)
    """
    x0: int
    x1: int
    y0: int
    y1: int
    height: int
    kind: str = "building"
    label: str = ""

    def footprint(self) -> Iterator[tuple[int, int]]:
        for x in range(self.x0, self.x1 + 1):
            for y in range(self.y0, self.y1 + 1):
                yield x, y

    def cells(self) -> Iterator[Cell]:
        for x, y in self.footprint():
            for z in range(1, self.height + 1):
                yield x, y, z


@dataclass
class World:
    nx: int = 30
    ny: int = 30
    nz: int = 6
    buildings: list[Building] = field(default_factory=list)
    extra_blocked: set[Cell] = field(default_factory=set)
    water: set[tuple[int, int]] = field(default_factory=set)        # mặt nước lũ ngập (UAV bay qua được)
    risk_cells: set[Cell] = field(default_factory=set)              # mã 3: vùng dây điện hạ thế / ngọn tre ở z=1
    vertical_up: float = 1.2                                        # chi phí leo lên 1 tầng (thắng trọng lực)
    vertical_down: float = 0.8                                      # chi phí hạ xuống 1 tầng (theo đặc tả Mục 4.4)
    low_altitude_penalty: float = 2.5                               # tổng trọng số khi bay qua 1 ô rủi ro tầm thấp
    xy_meters: float = XY_METERS
    z_meters: float = Z_METERS

    def __post_init__(self) -> None:
        if self.vertical_up < 0.5 or self.vertical_down <= 0.0:
            raise ValueError("Trọng số độ cao vertical_up / vertical_down phải dương")
        if self.low_altitude_penalty < 1.0:
            raise ValueError("low_altitude_penalty phải >= 1.0")

        blocked: set[Cell] = set(self.extra_blocked)
        nfz_cells: set[Cell] = set()
        for b in self.buildings:
            if b.height < 1 or b.height > self.nz:
                raise ValueError(f"Chiều cao công trình phải trong [1, {self.nz}]: {b}")
            if b.kind not in BUILDING_KINDS:
                raise ValueError(f"Loại công trình không hợp lệ: {b.kind}")
            for c in b.cells():
                if not self.in_bounds(c):
                    raise ValueError(f"Công trình vượt biên: {b}")
                blocked.add(c)
                if b.kind == "nofly":
                    nfz_cells.add(c)

        self.blocked: frozenset[Cell] = frozenset(blocked)
        self.nofly_cells: frozenset[Cell] = frozenset(nfz_cells)
        # Chỉ giữ các ô rủi ro nằm trong biên và không trùng vật cản cứng
        self.risk: frozenset[Cell] = frozenset(
            c for c in self.risk_cells if self.in_bounds(c) and c not in self.blocked
        )

    @property
    def vertical_cost(self) -> float:
        """Thuộc tính tương thích hiển thị nhanh hệ số leo cao chủ đạo."""
        return self.vertical_up

    # ------------------------------------------------------------------ ma trận Voxel chuẩn 0/1/2/3
    def voxel_grid(self) -> list[list[list[int]]]:
        """Ma trận 3D `grid[x][y][z_idx]` (z_idx = 0..nz-1 ứng với tầng 1..nz) theo đúng Mục 4.1 đặc tả:
        0 = Free space, 1 = Static Obstacle, 2 = No-Fly Zone, 3 = Low-altitude High-Cost Zone."""
        g = [[[0] * self.nz for _ in range(self.ny)] for _ in range(self.nx)]
        for x, y, z in self.risk:
            g[x][y][z - 1] = 3
        for x, y, z in self.blocked:
            g[x][y][z - 1] = 2 if (x, y, z) in self.nofly_cells else 1
        return g

    # ------------------------------------------------------------------ truy vấn lưới & chi phí
    def in_bounds(self, c: Cell) -> bool:
        x, y, z = c
        return 0 <= x < self.nx and 0 <= y < self.ny and 1 <= z <= self.nz

    def is_free(self, c: Cell) -> bool:
        return self.in_bounds(c) and c not in self.blocked

    def neighbors(self, c: Cell) -> Iterator[Cell]:
        x, y, z = c
        for dx, dy, dz in DIRECTIONS:
            n = (x + dx, y + dy, z + dz)
            if self.is_free(n):
                yield n

    def step_cost(self, a: Cell, b: Cell, use_weights: bool = True) -> float:
        """Chi phí di chuyển 1 bước từ tâm ô a sang tâm ô kề b.
        - Trước cải tiến (use_weights=False): đồng nhất = 1.0 (mù năng lượng leo & mù rủi ro dây điện).
        - Sau cải tiến   (use_weights=True) : tính bất đối xứng leo/hạ + phụ phí vùng rủi ro dây điện z=1."""
        if not use_weights:
            return 1.0
        if b[2] > a[2]:
            base = self.vertical_up
        elif b[2] < a[2]:
            base = self.vertical_down
        else:
            base = 1.0
        risk_extra = (self.low_altitude_penalty - 1.0) if b in self.risk else 0.0
        return base + risk_extra

    def path_cost(self, path: list[Cell], use_weights: bool = True) -> float:
        return sum(self.step_cost(a, b, use_weights) for a, b in zip(path, path[1:]))

    # ------------------------------------------------------------------ hình học thực tế (mét) & làm mượt 3D
    def point_is_safe(self, pt: Point3D, pad: float = 0.16, avoid_risk: bool = False) -> bool:
        """Kiểm tra điểm thực (x, y, z) cách mọi khối nhà/vùng cấm >= pad,
        và nếu `avoid_risk=True` thì không đi xuyên qua vùng dây điện hạ thế (mã 3)."""
        x, y, z = pt
        if not (0.0 <= x <= self.nx - 1 and 0.0 <= y <= self.ny - 1 and 1.0 <= z <= self.nz):
            return False
        for b in self.buildings:
            if (b.x0 - 0.5 - pad <= x <= b.x1 + 0.5 + pad
                    and b.y0 - 0.5 - pad <= y <= b.y1 + 0.5 + pad
                    and z <= b.height + 0.5 + pad):
                return False
        for bx, by, bz in self.extra_blocked:
            if (bx - 0.5 - pad <= x <= bx + 0.5 + pad
                    and by - 0.5 - pad <= y <= by + 0.5 + pad
                    and bz - 0.5 - pad <= z <= bz + 0.5 + pad):
                return False
        if avoid_risk and self.risk:
            rx, ry, rz = round(x), round(y), round(z)
            if (rx, ry, rz) in self.risk and z <= rz + 0.45:
                return False
        return True

    def line_of_sight(self, a: Point3D, b: Point3D, pad: float = 0.16,
                      sample_step: float = 0.08, avoid_risk: bool = True) -> bool:
        """Kiểm tra đoạn thẳng 3D nối a -> b thông thoáng và không cắt chìm vào vùng rủi ro dây điện."""
        dist = math.dist(a, b)
        if dist == 0:
            return self.point_is_safe(a, pad=0.0)
        steps = max(2, math.ceil(dist / sample_step))
        if not (self.point_is_safe(a, pad=0.0) and self.point_is_safe(b, pad=0.0)):
            return False
        # Nếu bản thân cả 2 đầu mút không nằm trong vùng risk thì cấm đoạn nối tắt cắt vào vùng risk
        end_in_risk = (round(a[0]), round(a[1]), round(a[2])) in self.risk or (
            round(b[0]), round(b[1]), round(b[2])
        ) in self.risk
        check_risk = avoid_risk and not end_in_risk
        for i in range(1, steps):
            t = i / steps
            pt = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
            if not self.point_is_safe(pt, pad=pad, avoid_risk=check_risk):
                return False
        return True

    def smooth_path(self, grid_path: list[Cell]) -> list[Point3D]:
        if len(grid_path) <= 2:
            return [tuple(float(v) for v in c) for c in grid_path]
        pts: list[Point3D] = [tuple(float(v) for v in c) for c in grid_path]
        smoothed: list[Point3D] = [pts[0]]
        i = 0
        n = len(pts)
        while i < n - 1:
            chosen = i + 1
            for j in range(n - 1, i + 1, -1):
                if self.line_of_sight(pts[i], pts[j], avoid_risk=True):
                    chosen = j
                    break
            smoothed.append(pts[chosen])
            i = chosen
        return smoothed

    def euclidean_length(self, path: list[Point3D] | list[Cell]) -> float:
        """Độ dài theo đơn vị ô lưới."""
        return sum(math.dist(a, b) for a, b in zip(path, path[1:]))

    def meters_length(self, path: list[Point3D] | list[Cell]) -> float:
        """Quãng đường bay thực địa tính bằng mét (dx=dy=10m, dz=3m)."""
        total = 0.0
        for a, b in zip(path, path[1:]):
            dx_m = (b[0] - a[0]) * self.xy_meters
            dy_m = (b[1] - a[1]) * self.xy_meters
            dz_m = (b[2] - a[2]) * self.z_meters
            total += math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)
        return total

    def count_risk_exposures(self, path: list[Point3D] | list[Cell]) -> int:
        """Đếm số đơn vị quãng đường đi xuyên qua vùng rủi ro dây điện hạ thế / ngọn tre ở tầng thấp."""
        if not path or not self.risk:
            return 0
        samples = self.resample_trajectory(path, step=0.5)
        hits = sum(1 for x, y, z in samples[1:] if (round(x), round(y), round(z)) in self.risk and z <= 1.45)
        return math.ceil(hits * 0.5)

    def trajectory_energy(self, path: list[Point3D] | list[Cell]) -> float:
        """Tổng chi phí năng lượng & an toàn của quỹ đạo thực tế:
        quãng đường ngang + vertical_up * dz_lên + vertical_down * dz_xuống + phụ phí đi qua vùng dây điện."""
        total = 0.0
        for a, b in zip(path, path[1:]):
            horiz = math.hypot(b[0] - a[0], b[1] - a[1])
            dz = b[2] - a[2]
            vert = (self.vertical_up * dz) if dz > 0 else (self.vertical_down * (-dz))
            total += horiz + vert
            # Tích phân phụ phí rủi ro dọc đoạn bay nếu đi chìm trong vùng dây điện hạ thế z=1
            if self.risk:
                seg_len = max(1, math.ceil(math.dist(a, b) / 0.25))
                sub_len = math.dist(a, b) / seg_len
                for k in range(1, seg_len + 1):
                    t = (k - 0.5) / seg_len
                    px = a[0] + (b[0] - a[0]) * t
                    py = a[1] + (b[1] - a[1]) * t
                    pz = a[2] + (b[2] - a[2]) * t
                    if (round(px), round(py), round(pz)) in self.risk and pz <= 1.45:
                        total += (self.low_altitude_penalty - 1.0) * sub_len
        return total

    @staticmethod
    def count_turns(path: list[Point3D] | list[Cell]) -> int:
        if len(path) < 3:
            return 0
        turns = 0
        for a, b, c in zip(path, path[1:], path[2:]):
            v1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
            v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
            n1, n2 = math.sqrt(sum(x * x for x in v1)), math.sqrt(sum(x * x for x in v2))
            if n1 > 1e-9 and n2 > 1e-9:
                cos_ang = sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)
                if cos_ang < 0.999:
                    turns += 1
        return turns

    @staticmethod
    def resample_trajectory(path: list[Point3D] | list[Cell], step: float = 1.0) -> list[Point3D]:
        if not path:
            return []
        pts = [tuple(float(v) for v in p) for p in path]
        out: list[Point3D] = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            d = math.dist(a, b)
            k = max(1, round(d / step))
            for i in range(1, k + 1):
                t = i / k
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t))
        return out

    # ------------------------------------------------------------------ bản đồ 2D & JSON chuẩn Mục 4.4
    def height_map(self) -> list[list[int]]:
        hm = [[0] * self.ny for _ in range(self.nx)]
        for x, y, z in self.blocked:
            hm[x][y] = max(hm[x][y], z)
        return hm

    def kind_map(self) -> list[list[str]]:
        km = [[""] * self.ny for _ in range(self.nx)]
        top = [[0] * self.ny for _ in range(self.nx)]
        for b in self.buildings:
            for x, y in b.footprint():
                if b.height >= top[x][y] or b.kind == "nofly":
                    top[x][y] = max(top[x][y], b.height)
                    km[x][y] = b.kind
        return km

    def validate_endpoints(self, start: Cell, goal: Cell) -> None:
        for name, c in (("S", start), ("G", goal)):
            if not self.in_bounds(c):
                raise ValueError(f"{name}={c} nằm ngoài lưới")
            if c in self.blocked:
                raise ValueError(f"{name}={c} nằm trong vật cản")

    def to_spec_dict(self, scenario_id: str, name: str, start: Cell, goal: Cell) -> dict:
        """Xuất đúng cấu trúc JSON chuẩn tại Mục 4.4 của dac_ta_ban_do_uav_vung_lu_vn.md."""
        buildings_out = []
        nfz_out = []
        for idx, b in enumerate(self.buildings, 1):
            if b.kind == "nofly":
                nfz_out.append({
                    "id": f"nfz_{idx:02d}",
                    "x_min": b.x0,
                    "x_max": b.x1,
                    "y_min": b.y0,
                    "y_max": b.y1,
                    "z_min": 1,
                    "z_max": b.height,
                    "reason": b.label or "no_fly_zone",
                })
            else:
                buildings_out.append({
                    "id": f"b_{idx:02d}",
                    "x": b.x0,
                    "y": b.y0,
                    "w": b.x1 - b.x0 + 1,
                    "d": b.y1 - b.y0 + 1,
                    "levels": b.height,
                    "type": b.kind,
                    "label": b.label,
                })
        return {
            "scenario_id": scenario_id,
            "name": name,
            "grid_size": {"nx": self.nx, "ny": self.ny, "nz": self.nz},
            "resolution_meters": {"xy": self.xy_meters, "z": self.z_meters},
            "water_level_z": 1,
            "cost_weights": {
                "horizontal": 1.0,
                "vertical_up": self.vertical_up,
                "vertical_down": self.vertical_down,
                "low_altitude_risk_penalty": self.low_altitude_penalty,
            },
            "start": list(start),
            "goal": list(goal),
            "buildings": buildings_out,
            "no_fly_zones": nfz_out,
            "low_altitude_risk_cells": [list(c) for c in sorted(self.risk)],
        }

    def save_spec_json(self, path: Path, scenario_id: str, name: str, start: Cell, goal: Cell) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_spec_dict(scenario_id, name, start, goal), f, ensure_ascii=False, indent=2)

    def to_dict(self) -> dict:
        return {
            "size": [self.nx, self.ny, self.nz],
            "resolution_meters": {"xy": self.xy_meters, "z": self.z_meters},
            "vertical_up": self.vertical_up,
            "vertical_down": self.vertical_down,
            "low_altitude_penalty": self.low_altitude_penalty,
            "buildings": [vars(b) for b in self.buildings],
            "risk_cells_count": len(self.risk),
            "neighbor_order": ["+x", "-x", "+y", "-y", "+z", "-z"],
        }
