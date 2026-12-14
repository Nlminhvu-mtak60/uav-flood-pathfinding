"""Vẽ cảnh quan vùng lũ Việt Nam 3D (300m x 300m x 18m), hình chiếu bằng 2D, độ cao theo mét
và biểu đồ đối chiếu Trước & Sau cải tiến cho 2 thuật toán Greedy Best-First Search và A*.

Bảng màu tách bạch hoàn toàn (không trùng màu nước lũ):
  - Mặt nước lũ      : xanh da trời (#60a5fa) – chỉ duy nhất nước mang sắc xanh nền
  - Đê / Gò khô      : vàng cát nhạt (#efe9cc)
  - Dây điện z=1 (3) : dải vàng cảnh báo (#facc15)
  - Nhà dân 1–2T     : cam mái tôn/ngói (#ea580c)
  - Trường/Kho/Cao ốc: xám bê tông (#64748b)
  - Sườn đồi / Núi   : nâu đất (#8d6e63)
  - Lũy tre / Cây    : xanh lá rừng (#2d936c)
  - Trạm BTS / Trụ   : đỏ sẫm (#b91c1c)
  - Vùng cấm bay (2) : đỏ hồng viền đứt (#fb7185)
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .scenarios import Scenario
from .search import SearchResult
from .world import Point3D, World

COLORS = {
    "land": "#efe9cc",
    "water": "#60a5fa",
    "risk": "#facc15",
    "start": "#15803d",
    "goal": "#dc2626",
    "before": "#dc2626",        # Trước cải tiến: đỏ nét đứt
    "after": "#1d4ed8",         # Sau cải tiến: xanh chàm đậm viền trắng
    "Greedy": "#ea580c",
    "A*": "#1d4ed8",
    "uav": "#0f172a",
    "package": "#d97706",
    "expanded_2d": "#475569",
}

KIND_STYLE = {
    "house":    {"face": "#ea580c", "edge": "#7c2d12", "name": "Nhà dân (1–2T)"},
    "building": {"face": "#64748b", "edge": "#1e293b", "name": "Trường / Kho / Cao ốc"},
    "hill":     {"face": "#8d6e63", "edge": "#3e2723", "name": "Sườn đồi / Vách núi"},
    "tree":     {"face": "#2d936c", "edge": "#14532d", "name": "Lũy tre / Cây ngập"},
    "tower":    {"face": "#b91c1c", "edge": "#450a0a", "name": "Trạm BTS / Cột điện"},
    "nofly":    {"face": "#fb7185", "edge": "#9f1239", "name": "Vùng cấm bay (NFZ)"},
}

TOP_RGB = {
    "land":     (0.94, 0.91, 0.80),
    "water":    (0.42, 0.68, 0.98),
    "risk":     (0.96, 0.82, 0.25),
    "house":    (0.92, 0.36, 0.08),
    "building": (0.42, 0.48, 0.56),
    "hill":     (0.56, 0.44, 0.39),
    "tree":     (0.18, 0.58, 0.42),
    "tower":    (0.73, 0.11, 0.11),
    "nofly":    (0.97, 0.38, 0.48),
}

DEFAULT_VIEW = (35, -56)
_Z_ASPECT = 2.1     # khớp set_box_aspect((nx, ny, nz * 2.1)) trong setup_axes3d


def _occluded_fraction(pts: np.ndarray, boxes: np.ndarray, eye: np.ndarray) -> float:
    """Tỉ lệ điểm quỹ đạo bị khối công trình che khi nhìn từ hướng `eye` (chiếu trực giao gần đúng):
    tia từ điểm đi về phía camera cắt hộp nào thì điểm đó bị che."""
    if len(boxes) == 0 or len(pts) == 0:
        return 0.0
    p = pts[:, None, :]
    lo, hi = boxes[None, :, [0, 2, 4]], boxes[None, :, [1, 3, 5]]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - p) / eye
        t2 = (hi - p) / eye
    t_near = np.nanmax(np.minimum(t1, t2), axis=2)
    t_far = np.nanmin(np.maximum(t1, t2), axis=2)
    return float((t_far >= np.maximum(t_near, 1e-3)).any(axis=1).mean())


def best_view(world: World, start, goal, paths=()) -> tuple[int, int]:
    """Tự chọn góc camera (elev, azim) cho cảnh 3D sao cho các quỹ đạo ÍT bị khối nhà che khuất nhất.

    Ràng buộc để hình vẫn dễ đọc:
      - elev trong [35°, 60°]: đủ cao để nhìn qua mái nhà, đủ thấp để vẫn thấy UAV leo / hạ độ cao;
      - chỉ góc nhìn chéo (lệch >= 20° khỏi trục x/y) để giữ chiều sâu 3D, phân biệt được leo cao với bay ngang;
      - S nằm bên trái, G nằm bên phải màn hình (đọc hướng bay tự nhiên từ trái sang phải).
    Điểm = tỉ lệ che của đường bị che nhiều nhất + trung bình tỉ lệ che; hòa điểm thì ưu tiên góc thấp
    và gần góc mặc định. Nếu không có quỹ đạo, dùng đoạn thẳng S -> G làm đại diện."""
    tracks = [np.array(World.resample_trajectory(p, step=0.3)) for p in paths if p]
    if not tracks:
        tracks = [np.array(World.resample_trajectory([tuple(map(float, start)), tuple(map(float, goal))], 0.3))]
    boxes = []
    for b in world.buildings:
        if b.kind == "nofly":
            continue                                       # vùng cấm bay vẽ trong suốt, không che
        pad = 0.48 if b.kind == "hill" else 0.43
        boxes.append((b.x0 - pad, b.x1 + pad, b.y0 - pad, b.y1 + pad, 0.29, b.height + 0.5))
    boxes = np.array(boxes) if boxes else np.zeros((0, 6))
    sg = np.array(goal[:2], float) - np.array(start[:2], float)
    sg_norm = float(np.linalg.norm(sg)) or 1.0

    best, best_score = DEFAULT_VIEW, float("inf")
    for elev in range(35, 61, 5):
        for azim in range(-180, 180, 10):
            if abs(azim % 90 - 45) > 25:
                continue                                   # chỉ nhìn chéo: nhìn dọc trục x/y làm mất chiều sâu 3D
            a, e = math.radians(azim), math.radians(elev)
            if (sg @ np.array([-math.sin(a), math.cos(a)])) / sg_norm < 0.3:
                continue                                   # S phải nằm bên trái G trên màn hình
            eye = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e) / _Z_ASPECT])
            occ = [_occluded_fraction(t, boxes, eye / np.linalg.norm(eye)) for t in tracks]
            d_azim = abs((azim - DEFAULT_VIEW[1] + 180) % 360 - 180)
            score = max(occ) + sum(occ) / len(occ) + 0.004 * (elev - 35) / 5 + 0.0005 * d_azim / 10
            if score < best_score:
                best, best_score = (elev, azim), score
    return best


class _FloorPoly3D(Poly3DCollection):
    """Luôn vẽ lớp nền (mặt nước lũ & dải cảnh báo dây điện z=1) sát đáy trước mọi khối công trình."""
    def __init__(self, *args, sort_rank: float = 1e6, **kwargs):
        super().__init__(*args, **kwargs)
        self._sort_rank = sort_rank

    def do_3d_projection(self, renderer=None):
        super().do_3d_projection()
        return self._sort_rank


def _box_faces(x0, x1, y0, y1, z0, z1):
    p = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [p[i] for i in idx]


def _cell_runs(cells_2d: set[tuple[int, int]], nx: int, ny: int):
    rects = []
    for y in range(ny):
        x = 0
        while x < nx:
            if (x, y) in cells_2d:
                x0 = x
                while x < nx and (x, y) in cells_2d:
                    x += 1
                rects.append((x0 - 0.5, x - 0.5, y - 0.5, y + 0.5))
            else:
                x += 1
    return rects


def setup_axes3d(ax, world: World, view=DEFAULT_VIEW):
    ax.set_xlim(-0.5, world.nx - 0.5)
    ax.set_ylim(-0.5, world.ny - 0.5)
    ax.set_zlim(0.25, world.nz + 0.65)
    ax.set_box_aspect((world.nx, world.ny, world.nz * 2.1))
    ax.set_xlabel("x (×10m)", labelpad=3, fontsize=9.4)
    ax.set_ylabel("y (×10m)", labelpad=3, fontsize=9.4)
    ax.set_zlabel("tầng z (×3m)", labelpad=2, fontsize=9.4)
    ax.set_zticks(range(1, world.nz + 1))
    ax.tick_params(labelsize=8.4, pad=1)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = True
    ax.zaxis.pane.set_facecolor(COLORS["land"])
    ax.zaxis.pane.set_alpha(0.95)
    ax.grid(True, alpha=0.20)
    ax.view_init(*view)


def draw_world(ax, world: World, start, goal, view=DEFAULT_VIEW):
    setup_axes3d(ax, world, view)

    # 1. Mặt nước lũ
    water = [[(x0, y0, 0.26), (x1, y0, 0.26), (x1, y1, 0.26), (x0, y1, 0.26)]
             for x0, x1, y0, y1 in _cell_runs(world.water, world.nx, world.ny)]
    if water:
        ax.add_collection3d(_FloorPoly3D(water, sort_rank=1e6, facecolor=COLORS["water"],
                                         edgecolor="none", alpha=0.84))

    # 2. Vùng rủi ro dây điện hạ thế / ngọn tre sát mặt lũ ở z=1 (mã ô = 3)
    risk_2d = {(x, y) for (x, y, z) in world.risk if z == 1}
    if risk_2d:
        r_polys = [[(x0, y0, 0.28), (x1, y0, 0.28), (x1, y1, 0.28), (x0, y1, 0.28)]
                   for x0, x1, y0, y1 in _cell_runs(risk_2d, world.nx, world.ny)]
        ax.add_collection3d(_FloorPoly3D(r_polys, sort_rank=9e5, facecolor=COLORS["risk"],
                                         edgecolor="#ca8a04", linewidths=0.4, alpha=0.68))

    # 3. Các khối địa hình & công trình đặc có đổ bóng riêng từng khối
    for b in world.buildings:
        st = KIND_STYLE[b.kind]
        if b.kind == "nofly":
            faces = _box_faces(b.x0 - 0.45, b.x1 + 0.45, b.y0 - 0.45, b.y1 + 0.45, 0.30, b.height + 0.48)
            ax.add_collection3d(Poly3DCollection(
                faces, facecolor=st["face"], edgecolor=st["edge"],
                linewidths=0.9, linestyles="--", alpha=0.22,
            ))
        else:
            pad = 0.48 if b.kind == "hill" else 0.43
            ax.bar3d(
                b.x0 - pad, b.y0 - pad, 0.29,
                (b.x1 - b.x0) + 2 * pad, (b.y1 - b.y0) + 2 * pad, b.height + 0.21,
                color=st["face"], edgecolor=st["edge"],
                linewidth=0.38, alpha=0.96, shade=True,
            )

    # 4. Cọc tiêu S và G
    for c, key, tag in ((start, "start", "S"), (goal, "goal", "G")):
        ax.plot([c[0], c[0]], [c[1], c[1]], [0.32, c[2]], color=COLORS[key], ls=":", lw=1.3, zorder=18)
        ax.plot([c[0]], [c[1]], [c[2]], marker="o", ms=7.8, ls="none",
                color=COLORS[key], mec="white", mew=1.2, zorder=23)
        ax.text(c[0], c[1], c[2] + 0.48, tag, color=COLORS[key], fontsize=10.5,
                weight="bold", ha="center", zorder=25)


def legend_patches(include_paths: bool = False) -> list:
    items: list = [
        Patch(facecolor=COLORS["water"], label="Nước lũ"),
        Patch(facecolor=COLORS["land"], edgecolor="#b5b89a", label="Đê / Đất khô"),
        Patch(facecolor=COLORS["risk"], edgecolor="#ca8a04", label="Dây điện z=1 (mã 3)"),
        *[Patch(facecolor=st["face"], edgecolor=st["edge"], label=st["name"]) for st in KIND_STYLE.values()],
    ]
    if include_paths:
        # Dùng mẫu đường (không phải ô màu) để khớp đúng nét vẽ: Trước = đỏ nét đứt, Sau = xanh liền viền trắng
        items += [
            Line2D([], [], color=COLORS["before"], ls="--", lw=2.4, label="Trước cải tiến"),
            Line2D([], [], color=COLORS["after"], ls="-", lw=2.6, label="Sau cải tiến",
                   path_effects=[patheffects.Stroke(linewidth=4.6, foreground="white"), patheffects.Normal()]),
        ]
    return items


def draw_trajectory3d(ax, path: list[Point3D], color: str, ls: str = "-", lw: float = 3.0,
                      halo: bool = True, show_waypoints: bool = True, label: str | None = None):
    if not path:
        return []
    xs, ys, zs = zip(*path)
    arts = []
    if halo and ls == "-":
        arts += ax.plot(xs, ys, zs, color="white", lw=lw + 2.2, alpha=0.92, zorder=26)
    arts += ax.plot(xs, ys, zs, color=color, ls=ls, lw=lw, label=label, zorder=28)
    if show_waypoints and len(path) > 2:
        wx, wy, wz = zip(*path[1:-1])
        arts += ax.plot(wx, wy, wz, marker="o", ms=4.8, ls="none", color=color,
                        mec="white", mew=0.7, zorder=29)
    return arts


_ROTOR_ANGLES = np.linspace(0, 2 * math.pi, 9)
_ROTOR_COS = tuple(float(v) for v in np.cos(_ROTOR_ANGLES))
_ROTOR_SIN = tuple(float(v) for v in np.sin(_ROTOR_ANGLES))


def uav_fast_coords(pos, scale: float = 0.85, yaw: float = 0.0):
    x, y, z = pos
    c, s = math.cos(yaw), math.sin(yaw)
    a = scale
    r = a * 0.44
    rot = (
        (x + a * c - a * s, y + a * s + a * c),
        (x - a * c + a * s, y - a * s - a * c),
        (x + a * c + a * s, y + a * s - a * c),
        (x - a * c - a * s, y - a * s + a * c),
    )
    nan = float("nan")
    fx = [rot[0][0], rot[1][0], nan, rot[2][0], rot[3][0], nan, x, x]
    fy = [rot[0][1], rot[1][1], nan, rot[2][1], rot[3][1], nan, y, y]
    fz = [z, z, nan, z, z, nan, z, z - 0.38]
    for rx, ry in rot:
        fx.append(nan)
        fy.append(nan)
        fz.append(nan)
        for rc, rs in zip(_ROTOR_COS, _ROTOR_SIN):
            fx.append(rx + r * rc)
            fy.append(ry + r * rs)
            fz.append(z)
    return (fx, fy, fz), ([x, x], [y, y], [z, z - 0.40])


def draw_uav(ax, pos, scale: float = 0.85, yaw: float = 0.0,
             body_color: str | None = None, alpha: float = 1.0):
    col = body_color or COLORS["uav"]
    pkg_col = body_color or COLORS["package"]
    (fx, fy, fz), (bx, by, bz) = uav_fast_coords(pos, scale, yaw)
    frame, = ax.plot(fx, fy, fz, color=col, lw=1.7, alpha=alpha, zorder=35)
    cargo, = ax.plot(bx, by, bz, marker="s", ms=5.5, ls="none", color=pkg_col, alpha=alpha, zorder=36)
    return [frame, cargo]


def move_uav(arts, pos, scale: float = 0.85, yaw: float = 0.0):
    c_frame, c_cargo = uav_fast_coords(pos, scale, yaw)
    arts[0].set_data_3d(*c_frame)
    arts[1].set_data_3d(*c_cargo)


# ---------------------------------------------------------------------- 2D & độ cao (mét)
def draw_top_view(ax, world: World, start, goal, paths=(), expanded_cells=(),
                  title="Hình chiếu bằng (300m × 300m)", show_xlabel: bool = True):
    hm = world.height_map()
    km = world.kind_map()
    risk_2d = {(x, y) for (x, y, z) in world.risk if z == 1}
    rgb = np.zeros((world.ny, world.nx, 3), dtype=float)
    for x in range(world.nx):
        for y in range(world.ny):
            if hm[x][y] > 0:
                base = np.array(TOP_RGB.get(km[x][y] or "building", TOP_RGB["building"]))
                shade = 1.06 - 0.06 * hm[x][y]
                rgb[y, x] = np.clip(base * shade, 0, 1)
            elif (x, y) in risk_2d:
                rgb[y, x] = TOP_RGB["risk"]
            elif (x, y) in world.water:
                rgb[y, x] = TOP_RGB["water"]
            else:
                rgb[y, x] = TOP_RGB["land"]

    ax.imshow(rgb, origin="lower", extent=(-0.5, world.nx - 0.5, -0.5, world.ny - 0.5))

    if expanded_cells:
        xy = sorted({(c[0], c[1]) for c in expanded_cells})
        ex, ey = zip(*xy)
        ax.scatter(ex, ey, s=7, color=COLORS["expanded_2d"], alpha=0.22, marker="s", linewidths=0, zorder=2)

    for b in world.buildings:
        # Bỏ nhãn tầng của công trình chứa S/G: nhãn S(..T)/G(..T) đã ghi độ cao, tránh 2 nhãn đè nhau
        if any(b.x0 <= p[0] <= b.x1 and b.y0 <= p[1] <= b.y1 for p in (start, goal)):
            continue
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        txt = "✕" if b.kind == "nofly" else f"{b.height}T"
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=6.8, color="white", weight="bold", zorder=3)

    for item in paths:
        path, color, label = item[0], item[1], item[2]
        ls = item[3] if len(item) > 3 else "-"
        if path:
            xs, ys, _ = zip(*path)
            if ls == "-":
                ax.plot(xs, ys, color="white", lw=3.8, zorder=4)
            ax.plot(xs, ys, color=color, ls=ls, lw=2.1, label=label, zorder=5)

    ax.scatter(*start[:2], color=COLORS["start"], s=50, edgecolors="white", linewidths=0.9, zorder=6)
    ax.scatter(*goal[:2], color=COLORS["goal"], s=50, edgecolors="white", linewidths=0.9, zorder=6)
    # Nhãn S/G đặt về phía NGƯỢC hướng bay (S nằm phía xa G, G nằm phía xa S) để không đè lên đường bay,
    # kèm nền trắng mờ để luôn đọc được trên nền nước / công trình.
    label_box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82)

    def _place(p, other, text, color):
        below = other[1] >= p[1]                      # đối tượng kia ở phía trên -> đặt nhãn bên dưới
        y = p[1] - 1.1 if below else p[1] + 1.1
        y = min(max(y, 0.6), world.ny - 1.6)
        ha = "left" if p[0] < world.nx / 2 else "right"
        x = p[0] - 0.4 if ha == "left" else p[0] + 0.4
        ax.text(x, y, text, color=color, fontsize=8.2, weight="bold", ha=ha,
                va=("top" if below else "bottom"), bbox=label_box, zorder=7)

    _place(start, goal, f"S({start[2]}T)", "#0b5d1e")
    _place(goal, start, f"G({goal[2]}T)", "#9b111e")
    ax.set_xlim(-0.5, world.nx - 0.5)
    ax.set_ylim(-0.5, world.ny - 0.5)
    if show_xlabel:
        ax.set_xlabel("x (×10m)", fontsize=8.6, labelpad=1)
    ax.set_ylabel("y (×10m)", fontsize=8.6, labelpad=1)
    ax.tick_params(labelsize=8.0)
    ax.set_title(title, fontsize=9.8, weight="bold")
    if any(item[0] for item in paths):
        ax.legend(fontsize=7.6, loc="upper left", framealpha=0.9)


def _cum_meters(world: World, path: list[Point3D]) -> list[float]:
    d = [0.0]
    for a, b in zip(path, path[1:]):
        dx = (b[0] - a[0]) * world.xy_meters
        dy = (b[1] - a[1]) * world.xy_meters
        dz = (b[2] - a[2]) * world.z_meters
        d.append(d[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    return d


def draw_altitude(ax, world: World, paths=(), title="Độ cao bay (m / tầng)"):
    max_d = 0.0
    for item in paths:
        path, color, label = item[0], item[1], item[2]
        ls = item[3] if len(item) > 3 else "-"
        if path:
            ds = _cum_meters(world, path)
            zs = [p[2] for p in path]
            if ls == "-":
                ax.plot(ds, zs, color="white", lw=3.9, zorder=2)
            ax.plot(ds, zs, color=color, ls=ls, lw=2.1, label=label, zorder=3)
            max_d = max(max_d, ds[-1])
    # Trục x luôn có thang đo hợp lệ: khi chưa có đường bay (đang duyệt / vô nghiệm) dùng bề rộng bản đồ
    x_max = max_d * 1.04 if max_d > 0 else world.nx * world.xy_meters
    ax.set_xlim(0, x_max)
    # Dải trống phía trên trần bay dành cho chú thích (trái) và nhãn trần bay (phải) -> không che nhau
    ax.axhline(world.nz, color="#dc2626", ls=":", lw=1.0)
    ax.text(x_max * 0.985, world.nz + 0.1, f"trần bay {world.nz}T ({int(world.nz * world.z_meters)}m)",
            color="#dc2626", fontsize=7.8, ha="right", va="bottom")
    if world.risk:
        ax.axhspan(0.5, 1.35, color=COLORS["risk"], alpha=0.18)
    ax.set_ylim(0.5, world.nz + 1.45)
    ax.set_yticks(range(1, world.nz + 1), [f"{z}T" for z in range(1, world.nz + 1)])
    ax.set_xlabel("quãng đường thực tế (m)", fontsize=8.6, labelpad=1)
    ax.set_ylabel("độ cao", fontsize=8.6, labelpad=1)
    ax.tick_params(labelsize=8.0)
    ax.set_title(title, fontsize=9.8, weight="bold")
    ax.grid(alpha=0.28)
    if any(item[0] for item in paths):
        ax.legend(fontsize=7.4, loc="upper left", ncol=2, framealpha=0.9,
                  borderpad=0.3, handlelength=2.2, columnspacing=1.0)


def _summary_line(r: SearchResult) -> str:
    if not r.found:
        return f"{r.label}: KHÔNG CÓ ĐƯỜNG (duyệt {r.expanded} ô)"
    risk_txt = f" | vướng dây: {r.risk_hits}" if r.risk_hits else ""
    return (f"{r.label}: {r.expanded} ô | {r.meters_length:.0f}m | "
            f"chi phí {r.energy_cost:.1f} | rẽ {r.turns}{risk_txt}")


# ---------------------------------------------------------------------- hình cho báo cáo
def fig_scenario(sc: Scenario):
    fig = plt.figure(figsize=(13.2, 5.9))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    draw_world(ax, sc.world, sc.start, sc.goal, view=best_view(sc.world, sc.start, sc.goal))
    ax.set_title(f"{sc.code} – {sc.name}", fontsize=10.8, weight="bold")
    ax2 = fig.add_subplot(1, 2, 2)
    draw_top_view(ax2, sc.world, sc.start, sc.goal,
                  title="Hình chiếu bằng 300m × 300m (vàng = dây điện z=1, ✕ = cấm bay)")
    fig.legend(handles=legend_patches(), loc="lower center", ncol=5, fontsize=7.8, frameon=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def fig_before_after(sc: Scenario, r_before: SearchResult, r_after: SearchResult):
    fig = plt.figure(figsize=(15.4, 8.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.95], height_ratios=[1.15, 1])

    # Cùng 1 góc nhìn cho cả 2 khung để người đọc so sánh trực tiếp
    view = best_view(sc.world, sc.start, sc.goal, paths=[r_before.path, r_after.path])
    ax1 = fig.add_subplot(gs[:, 0], projection="3d")
    draw_world(ax1, sc.world, sc.start, sc.goal, view=view)
    if r_before.found:
        draw_trajectory3d(ax1, r_before.path, COLORS["before"], ls="--", lw=2.6, halo=True, show_waypoints=False)
        draw_uav(ax1, r_before.path[len(r_before.path) // 2], scale=0.8)
    ax1.set_title(f"TRƯỚC CẢI TIẾN\n{_summary_line(r_before)}", fontsize=9.2, color="#991b1b")

    ax2 = fig.add_subplot(gs[:, 1], projection="3d")
    draw_world(ax2, sc.world, sc.start, sc.goal, view=view)
    if r_after.found:
        draw_trajectory3d(ax2, r_after.path, COLORS["after"], ls="-", lw=3.2, halo=True, show_waypoints=True)
        pts = World.resample_trajectory(r_after.path, step=1.0)
        draw_uav(ax2, pts[len(pts) // 2], scale=0.8)
    ax2.set_title(f"SAU CẢI TIẾN\n{_summary_line(r_after)}", fontsize=9.2, color="#1e3a8a")

    paths = [
        (r_before.path, COLORS["before"], "Trước cải tiến", "--"),
        (r_after.path, COLORS["after"], "Sau cải tiến", "-"),
    ]
    draw_top_view(fig.add_subplot(gs[0, 2]), sc.world, sc.start, sc.goal, paths=paths,
                  expanded_cells=[c for c, *_ in r_after.events],
                  title="Đối chiếu mặt bằng 300m × 300m")
    draw_altitude(fig.add_subplot(gs[1, 2]), sc.world, paths=paths,
                  title="Độ cao Trước (đứt) vs Sau cải tiến (liền)")

    fig.suptitle(f"{sc.code} – {sc.name} ({r_after.algorithm}, c_up={sc.world.vertical_up:g})",
                 fontsize=12.2, weight="bold")
    fig.legend(handles=legend_patches(), loc="lower center", ncol=5, fontsize=7.6, frameon=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig


def fig_greedy_vs_astar(sc: Scenario, r_greedy: SearchResult, r_astar: SearchResult):
    fig = plt.figure(figsize=(15.4, 8.1))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.95], height_ratios=[1.15, 1])

    view = best_view(sc.world, sc.start, sc.goal, paths=[r_greedy.path, r_astar.path])
    for i, (r, col) in enumerate(((r_greedy, COLORS["Greedy"]), (r_astar, COLORS["A*"]))):
        ax = fig.add_subplot(gs[:, i], projection="3d")
        draw_world(ax, sc.world, sc.start, sc.goal, view=view)
        if r.found:
            draw_trajectory3d(ax, r.path, col, lw=3.1, halo=True)
            pts = World.resample_trajectory(r.path, step=1.0)
            draw_uav(ax, pts[len(pts) // 2], scale=0.8)
        ax.set_title(_summary_line(r), fontsize=9.2)

    paths = [
        (r_greedy.path, COLORS["Greedy"], r_greedy.label, "--"),
        (r_astar.path, COLORS["A*"], r_astar.label, "-"),
    ]
    draw_top_view(fig.add_subplot(gs[0, 2]), sc.world, sc.start, sc.goal, paths=paths,
                  title="So sánh Greedy và A* trên mặt bằng")
    draw_altitude(fig.add_subplot(gs[1, 2]), sc.world, paths=paths, title="Độ cao Greedy vs A*")
    fig.suptitle(f"{sc.code} – {sc.name}: Greedy Best-First Search so với A*", fontsize=12.2, weight="bold")
    fig.legend(handles=legend_patches(), loc="lower center", ncol=5, fontsize=7.6, frameon=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig


def fig_random_summary(summary: list[dict]):
    groups = sorted({r["nhom_kich_ban"] for r in summary})
    variants = [
        ("Greedy", 0, "#fdba74", "Greedy (Trước)"),
        ("Greedy", 1, "#ea580c", "Greedy (Sau)"),
        ("A*", 0, "#93c5fd", "A* (Trước)"),
        ("A*", 1, "#1d4ed8", "A* (Sau)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    w = 0.19
    x = np.arange(len(groups))
    for i, (algo, imp, color, label) in enumerate(variants):
        rows = {r["nhom_kich_ban"]: r for r in summary if r["thuat_toan"] == algo and r["cai_tien"] == imp}
        exp = [rows[g]["mo_rong_tb"] for g in groups]
        meters = [rows[g]["quang_duong_m_tb"] or np.nan for g in groups]
        energy = [rows[g]["nang_luong_tb"] or np.nan for g in groups]
        kw = dict(width=w, color=color, label=label, edgecolor="#333333", linewidth=0.4)
        axes[0].bar(x + (i - 1.5) * w, exp, **kw)
        axes[1].bar(x + (i - 1.5) * w, meters, **kw)
        axes[2].bar(x + (i - 1.5) * w, energy, **kw)

    for ax, ttl in zip(axes, [
        "Số ô mở rộng trung bình",
        "Quãng đường bay thực tế TB (m)",
        "Tổng chi phí năng lượng & rủi ro TB",
    ]):
        ax.set_xticks(x, groups)
        ax.set_xlabel("nhóm kịch bản vùng lũ Việt Nam (biến thể ngẫu nhiên)")
        ax.set_title(ttl, fontsize=10, weight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Tổng hợp biến thể ngẫu nhiên theo 5 địa hình vùng lũ Việt Nam (S1–S5): Trước vs Sau cải tiến",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    return fig
