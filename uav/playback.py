"""Trạng thái phát lại cho demo, hỗ trợ cả hai chế độ:
  1. Từng bước rời rạc (`step()`, dùng cho nút "Từng bước" và kiểm thử tự động).
  2. Chuyển động liên tục mượt theo thời gian thực (`advance_dt(dt, speed_mult)` ở 50–60 FPS)
     nội suy chính xác theo độ dài cung 3D `flight_dist` và góc hướng bay `uav_yaw`.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from .search import SearchResult
from .world import Cell, Point3D, World

BASE_SEARCH_RATE = 80.0     # số ô duyệt / giây ở tốc độ 1.0x
BASE_FLIGHT_SPEED = 9.5     # đơn vị quãng đường bay / giây ở tốc độ 1.0x


@dataclass
class Event:
    phase: str                  # "search" | "flight" | "done"
    index: int
    point: Point3D | None
    info: tuple | None          # (g, h, f) khi search


class Playback:
    def __init__(self, result: SearchResult):
        self.result = result
        self.waypoints: list[Point3D] = [tuple(float(v) for v in p) for p in result.path] if result.found else []
        self.cum_dist: list[float] = [0.0]
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            self.cum_dist.append(self.cum_dist[-1] + math.dist(a, b))
        self.total_length: float = self.cum_dist[-1] if self.waypoints else 0.0

        # Các mốc ~1 đơn vị phục vụ nút "Từng bước"
        self.flight_points: list[Point3D] = (
            World.resample_trajectory(self.waypoints, step=1.0) if result.found else []
        )
        self.reset()

    def reset(self) -> None:
        has_flight = self.result.found and self.total_length > 1e-9
        self.phase = "search" if self.result.events else ("flight" if has_flight else "done")
        self.search_i = 0
        self._search_accum = 0.0
        self.flight_i = 0
        self.flight_dist = 0.0
        self.uav_yaw = self._segment_yaw(0)
        self.paused = True

    def _segment_yaw(self, seg_idx: int) -> float:
        if len(self.waypoints) < 2:
            return 0.0
        k = min(max(0, seg_idx), len(self.waypoints) - 2)
        dx = self.waypoints[k + 1][0] - self.waypoints[k][0]
        dy = self.waypoints[k + 1][1] - self.waypoints[k][1]
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            return math.atan2(dy, dx)
        return getattr(self, "uav_yaw", 0.0)

    # ------------------------------------------------------------------ truy vấn liên tục
    @property
    def finished(self) -> bool:
        return self.phase == "done"

    @property
    def total_flight_steps(self) -> int:
        return max(0, len(self.flight_points) - 1)

    def _interp_at(self, s: float) -> tuple[Point3D, int]:
        """Nội suy chính xác tọa độ 3D và chỉ số đoạn tại quãng đường `s`."""
        if not self.waypoints:
            return (0.0, 0.0, 1.0), 0
        if s <= 0.0 or len(self.waypoints) == 1:
            return self.waypoints[0], 0
        if s >= self.total_length:
            return self.waypoints[-1], len(self.waypoints) - 2
        k = bisect.bisect_right(self.cum_dist, s) - 1
        k = min(max(0, k), len(self.waypoints) - 2)
        seg_len = self.cum_dist[k + 1] - self.cum_dist[k]
        t = (s - self.cum_dist[k]) / seg_len if seg_len > 1e-9 else 0.0
        a, b = self.waypoints[k], self.waypoints[k + 1]
        pt = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
        return pt, k

    @property
    def uav_point(self) -> Point3D | None:
        if not self.result.found or not self.waypoints:
            return None
        pt, _ = self._interp_at(self.flight_dist)
        return pt

    @property
    def shown_expanded(self) -> list[Cell]:
        return [c for c, *_ in self.result.events[:self.search_i]]

    @property
    def flown_path(self) -> list[Point3D]:
        """Đường đã bay nối mượt từ S đến đúng mũi UAV hiện tại (không đứt quãng)."""
        if not self.result.found or not self.waypoints:
            return []
        if self.flight_dist <= 0.0:
            return [self.waypoints[0]]
        pt, k = self._interp_at(self.flight_dist)
        out = list(self.waypoints[:k + 1])
        if math.dist(out[-1], pt) > 1e-5:
            out.append(pt)
        return out

    # ------------------------------------------------------------------ điều khiển rời rạc (Từng bước)
    def step(self) -> Event:
        r = self.result
        if self.phase == "search":
            c, g, h, f = r.events[self.search_i]
            ev = Event("search", self.search_i, (float(c[0]), float(c[1]), float(c[2])), (g, h, f))
            self.search_i += 1
            self._search_accum = float(self.search_i)
            if self.search_i >= len(r.events):
                self.phase = "flight" if (r.found and self.total_length > 1e-9) else "done"
            return ev
        if self.phase == "flight":
            self.flight_i = min(self.flight_i + 1, len(self.flight_points) - 1)
            if len(self.flight_points) > 1:
                self.flight_dist = self.total_length * (self.flight_i / (len(self.flight_points) - 1))
            pt, seg = self._interp_at(self.flight_dist)
            self.uav_yaw = self._segment_yaw(seg)
            ev = Event("flight", self.flight_i, pt, None)
            if self.flight_i >= len(self.flight_points) - 1:
                self.flight_dist = self.total_length
                self.phase = "done"
            return ev
        return Event("done", -1, self.uav_point, None)

    def advance(self, n_search: int = 1) -> list[Event]:
        if self.phase == "search":
            return [self.step() for _ in range(min(n_search, len(self.result.events) - self.search_i))]
        return [self.step()]

    # ------------------------------------------------------------------ điều khiển liên tục (60 FPS)
    def advance_dt(self, dt: float, speed_mult: float = 1.0, climb_slowdown: float = 1.0) -> Event | None:
        """Tiến mượt theo thời gian thực `dt` (giây) và hệ số tốc độ `speed_mult` (ví dụ 0.2x .. 5.0x)."""
        dt = max(0.0, min(dt, 0.08))
        speed_mult = max(0.05, speed_mult)
        r = self.result

        if self.phase == "search":
            # Khi bản đồ có rất nhiều ô mở rộng (như A* Trước cải tiến 2195 ô), tự động tăng nhẹ nhịp quét
            adaptive = max(1.0, len(r.events) / 220.0)
            self._search_accum += BASE_SEARCH_RATE * adaptive * speed_mult * dt
            target_i = min(len(r.events), int(self._search_accum))
            last_ev = None
            while self.search_i < target_i:
                c, g, h, f = r.events[self.search_i]
                last_ev = Event("search", self.search_i, (float(c[0]), float(c[1]), float(c[2])), (g, h, f))
                self.search_i += 1
            if self.search_i >= len(r.events):
                self.phase = "flight" if (r.found and self.total_length > 1e-9) else "done"
            return last_ev

        if self.phase == "flight":
            _, seg = self._interp_at(self.flight_dist)
            # Nếu đoạn đang bay là leo/hạ thẳng đứng với hàng nặng, vận tốc phản ánh tải trọng thực tế
            a, b = self.waypoints[seg], self.waypoints[min(seg + 1, len(self.waypoints) - 1)]
            seg_len = math.dist(a, b)
            dz_ratio = abs(b[2] - a[2]) / seg_len if seg_len > 1e-9 else 0.0
            eff_slow = 1.0 + (climb_slowdown - 1.0) * dz_ratio
            step_s = (BASE_FLIGHT_SPEED * speed_mult / max(1.0, eff_slow)) * dt

            self.flight_dist = min(self.total_length, self.flight_dist + step_s)
            if self.total_length > 1e-9 and len(self.flight_points) > 1:
                self.flight_i = round((self.flight_dist / self.total_length) * (len(self.flight_points) - 1))

            pt, new_seg = self._interp_at(self.flight_dist)
            target_yaw = self._segment_yaw(new_seg)
            # Làm mượt góc xoay thân UAV khi vào cua
            diff = (target_yaw - self.uav_yaw + math.pi) % (2 * math.pi) - math.pi
            self.uav_yaw += diff * min(1.0, 12.0 * dt * max(1.0, speed_mult * 0.6))

            if self.flight_dist >= self.total_length - 1e-6:
                self.flight_dist = self.total_length
                self.flight_i = max(0, len(self.flight_points) - 1)
                self.phase = "done"
            return Event("flight", self.flight_i, pt, None)

        return Event("done", -1, self.uav_point, None)

    def skip_search(self) -> None:
        self.search_i = len(self.result.events)
        self._search_accum = float(self.search_i)
        has_flight = self.result.found and self.total_length > 1e-9
        self.phase = "flight" if has_flight else "done"

    def jump_to_end(self) -> None:
        self.skip_search()
        if self.result.found and self.waypoints:
            self.flight_dist = self.total_length
            self.flight_i = max(0, len(self.flight_points) - 1)
        self.phase = "done"
