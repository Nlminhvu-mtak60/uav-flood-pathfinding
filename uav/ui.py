"""Cửa sổ Demo 60 FPS (sử dụng Matplotlib Blitting + nội suy độ dài cung theo thời gian thực dt):
  - Chuyển động UAV mượt tuyệt đối (không giật cục bậc thang, tự xoay mũi theo hướng bay).
  - Thanh tốc độ 0.2x – 5.0x + 4 nút chọn nhanh (0.3x, 1x, 2.5x, 5x) phản hồi tức thì khi đang bay.
  - Ở chế độ "So sánh Trước & Sau": cho cả 2 UAV (Trước cải tiến màu đỏ & Sau cải tiến màu xanh-đen)
    cùng xuất phát bay thực tế để thấy trực quan sự chênh lệch đường bay, tốc độ leo và thời điểm về đích.

Phím tắt:
  Space : Chạy / Tạm dừng        →     : Từng bước
  r     : Đặt lại về điểm S      n / 0 : Ngẫu nhiên kịch bản này / Về bản đồ gốc
  - / + : Giảm / Tăng tốc độ bay  v     : Về góc nhìn tự động rõ đường bay nhất

Góc nhìn 3D được TỰ CHỌN theo từng bản đồ (plots.best_view): ít khối nhà che quỹ đạo nhất, S bên trái – G bên phải.
Khi người dùng tự kéo chuột xoay, góc đó được giữ nguyên tới khi đổi kịch bản / bản đồ hoặc bấm `v`.
"""
from __future__ import annotations

import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.widgets import Button, RadioButtons, Slider

from . import plots
from .playback import Playback
from .scenarios import build_scenario
from .search import ALGO_LABELS, BASE_ALGORITHMS, run_search

TIMER_MS = 18       # ~55 FPS
WAVE_TAIL = 45

UI_SCENARIOS = {
    "S1": "S1 – Làng ven sông (Lệ Thủy)",
    "S2": "S2 – Phố nhà ống (Quy Nhơn)",
    "S3": "S3 – Ngầm tràn & trực thăng",
    "S4": "S4 – Rốn lũ Tân Hóa → trường 3T",
    "S5": "S5 – Bãi ngoài đê (c_up=4)",
    "S6": "S6 – Vách núi & điện 220kV",
}

UI_MODES = {
    "both":   "So sánh Trước & Sau",
    "before": "Chỉ Trước cải tiến",
    "after":  "Chỉ Sau cải tiến",
}


def _pct_change(before_val: float | None, after_val: float | None) -> str:
    if before_val is None or after_val is None or before_val == 0:
        return "—"
    diff = (after_val - before_val) / before_val * 100.0
    return f"{diff:+.1f}%"


class DemoApp:
    def __init__(self, scenario: str = "S4", algorithm: str = "A*",
                 mode: str = "both", seed: int = 0):
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title(
                "Mô phỏng UAV cứu trợ vùng lũ 3D (60 FPS) – Greedy Best-First Search & A*"
            )

        # Mọi vùng động đều nằm trong x >= 0.183, y >= 0.055 để tách biệt hoàn toàn với cột nút bên trái
        self.ax3d = self.fig.add_axes([0.185, 0.09, 0.505, 0.84], projection="3d")
        self.ax_top = self.fig.add_axes([0.735, 0.69, 0.245, 0.26])
        self.ax_alt = self.fig.add_axes([0.735, 0.42, 0.245, 0.20])
        self.ax_info = self.fig.add_axes([0.710, 0.058, 0.280, 0.315])
        self.ax_info.axis("off")
        # Tách phần bảng thông tin TĨNH (in 1 lần vào nền Blit = 0 ms/khung) và 1 dòng tiến trình ĐỘNG gọn nhẹ!
        self.static_info_text = self.ax_info.text(0, 1.0, "", va="top", fontsize=9.0, linespacing=1.22)
        self.live_info_text = self.ax_info.text(0, 0.10, "", va="top", fontsize=9.4,
                                                weight="bold", color="#004085")

        self.fig.legend(
            handles=plots.legend_patches(include_paths=True),
            loc="lower center", bbox_to_anchor=(0.54, 0.002),
            ncol=7, fontsize=8.0, frameon=True, handlelength=2.4, columnspacing=1.2,
        )

        self.scenario_code = scenario if scenario in UI_SCENARIOS else "S4"
        self.algorithm = algorithm if algorithm in BASE_ALGORITHMS else "A*"
        self.mode = mode if mode in UI_MODES else "both"
        self.seeds_by_scenario: dict[str, int] = {c: 0 for c in UI_SCENARIOS}
        self.seeds_by_scenario[self.scenario_code] = max(0, seed)
        self.show_2d_expanded = True

        self.timer = self.fig.canvas.new_timer(interval=TIMER_MS)
        self.timer.add_callback(self._tick)
        self.running = False
        self._last_tick_t: float | None = None
        self._mouse_dragging_3d = False
        self._user_rotated = False      # True khi người dùng tự xoay 3D -> không tự đổi góc nữa
        self._auto_view = plots.DEFAULT_VIEW
        self._blit_bg = None
        self._panel_state = None
        self.last_event = None

        self.uav_artists = []
        self.uav_before_artists = []
        self._dynamic_3d = []
        self._dynamic_top = []
        self._dynamic_alt = []

        self._build_controls()
        c = self.fig.canvas
        c.mpl_connect("key_press_event", self._on_key)
        c.mpl_connect("button_press_event", self._on_mouse_press)
        c.mpl_connect("button_release_event", self._on_mouse_release)
        c.mpl_connect("resize_event", lambda e: self._disable_blit(redraw=False))
        c.mpl_connect("close_event", lambda e: self.timer.stop())
        self.load()

    @property
    def current_seed(self) -> int:
        return self.seeds_by_scenario[self.scenario_code]

    @property
    def speed_mult(self) -> float:
        return float(self.sl_speed.val)

    # ------------------------------------------------------------------ điều khiển
    def _build_controls(self):
        f = self.fig
        f.text(0.012, 0.968, "1. Kịch bản vùng lũ thực tế", weight="bold", fontsize=10)
        ax = f.add_axes([0.012, 0.735, 0.165, 0.225])
        sc_codes = list(UI_SCENARIOS.keys())
        self.rb_scen = RadioButtons(ax, [UI_SCENARIOS[c] for c in sc_codes],
                                    active=sc_codes.index(self.scenario_code))
        for t in self.rb_scen.labels:
            t.set_fontsize(8.6)
        self.rb_scen.on_clicked(lambda lab: self._set(scenario=lab.split()[0]))

        f.text(0.012, 0.705, "2. Thuật toán (2 thuật toán)", weight="bold", fontsize=10)
        ax = f.add_axes([0.012, 0.618, 0.165, 0.080])
        self.rb_algo = RadioButtons(ax, [ALGO_LABELS[a] for a in BASE_ALGORITHMS],
                                    active=BASE_ALGORITHMS.index(self.algorithm))
        for t in self.rb_algo.labels:
            t.set_fontsize(9.6)
        inv_algo = {ALGO_LABELS[a]: a for a in BASE_ALGORITHMS}
        self.rb_algo.on_clicked(lambda lab: self._set(algorithm=inv_algo[lab]))

        f.text(0.012, 0.588, "3. Chế độ cải tiến", weight="bold", fontsize=10)
        ax = f.add_axes([0.012, 0.478, 0.165, 0.103])
        mode_keys = list(UI_MODES.keys())
        self.rb_mode = RadioButtons(ax, [UI_MODES[k] for k in mode_keys],
                                    active=mode_keys.index(self.mode))
        for t in self.rb_mode.labels:
            t.set_fontsize(9.4)
        inv_mode = {v: k for k, v in UI_MODES.items()}
        self.rb_mode.on_clicked(lambda lab: self._set(mode=inv_mode[lab]))

        f.text(0.012, 0.448, "4. Tốc độ mô phỏng (0.2x–5x)", weight="bold", fontsize=10)
        self.sl_speed = Slider(
            f.add_axes([0.018, 0.418, 0.122, 0.022]), "", 0.2, 5.0,
            valinit=1.0, valstep=0.1, valfmt="%.1fx",
        )
        self.sl_speed.valtext.set_fontsize(9.4)
        self.sl_speed.valtext.set_weight("bold")

        # 4 nút mức tốc độ rõ ràng ngay dưới thanh trượt
        self._speed_btns = []
        presets = [(0.3, "0.3x"), (1.0, "1.0x"), (2.5, "2.5x"), (5.0, "5.0x")]
        for idx, (val, txt) in enumerate(presets):
            bx = 0.014 + idx * 0.041
            b = Button(f.add_axes([bx, 0.380, 0.038, 0.028]), txt)
            b.label.set_fontsize(8.6)
            b.on_clicked(lambda e, v=val: self.sl_speed.set_val(v))
            self._speed_btns.append(b)

        def btn(y, text, cb):
            b = Button(f.add_axes([0.014, y, 0.162, 0.038]), text)
            b.label.set_fontsize(9.4)
            b.on_clicked(lambda e: cb())
            return b

        self.b_run = btn(0.325, "Chạy / Tạm dừng (Space)", self.toggle)
        self.b_step = btn(0.281, "Từng bước (→)", self.step_once)
        self.b_skip = btn(0.237, "Hiện kết quả ngay", self.skip_to_done)
        self.b_reset = btn(0.193, "Đặt lại về điểm S (r)", self.reset)
        self.b_rand = btn(0.149, "Ngẫu nhiên kịch bản này", self.next_random_map)
        self.b_canon = btn(0.105, "Về bản đồ chuẩn gốc", self.restore_canonical_map)
        self.b_save = btn(0.061, "Lưu hình báo cáo", self.save)

    def _on_mouse_press(self, e):
        if e.inaxes == self.ax3d:
            self._mouse_dragging_3d = True
            self._press_view = (self.ax3d.elev, self.ax3d.azim)
            self._disable_blit(redraw=False)

    def _on_mouse_release(self, e):
        if self._mouse_dragging_3d:
            self._mouse_dragging_3d = False
            if (self.ax3d.elev, self.ax3d.azim) != getattr(self, "_press_view", None):
                self._user_rotated = True
            self._blit_bg = None  # tự chụp lại nền ở góc xoay mới ngay khung tiếp theo

    def reset_view(self):
        """Phím `v`: quay về góc nhìn tự động (ít bị che nhất) cho bản đồ hiện tại."""
        self._user_rotated = False
        self.ax3d.view_init(*self._auto_view)
        self._disable_blit(redraw=False)
        self._refresh(allow_blit=False)

    def _on_key(self, e):
        if e.key == " ":
            self.toggle()
        elif e.key == "right":
            self.step_once()
        elif e.key == "r":
            self.reset()
        elif e.key == "n":
            self.next_random_map()
        elif e.key == "0":
            self.restore_canonical_map()
        elif e.key == "v":
            self.reset_view()
        elif e.key in ("+", "=", "]"):
            self.sl_speed.set_val(min(5.0, round(self.speed_mult + 0.3, 1)))
        elif e.key in ("-", "_"):
            self.sl_speed.set_val(max(0.2, round(self.speed_mult - 0.3, 1)))

    def _set(self, scenario=None, algorithm=None, mode=None):
        if scenario:
            if scenario != self.scenario_code:
                self._user_rotated = False   # bản đồ mới -> tự chọn lại góc rõ nhất
            self.scenario_code = scenario
        if algorithm:
            self.algorithm = algorithm
        if mode:
            self.mode = mode
        self.load()

    def next_random_map(self):
        self.seeds_by_scenario[self.scenario_code] += 1
        self._user_rotated = False
        self.load()

    def restore_canonical_map(self):
        if self.seeds_by_scenario[self.scenario_code] != 0:
            self.seeds_by_scenario[self.scenario_code] = 0
            self._user_rotated = False
            self.load()

    # ------------------------------------------------------------------ nạp dữ liệu
    def load(self):
        self.timer.stop()
        self.running = False
        self._last_tick_t = None
        self._disable_blit(redraw=False)

        self.sc = build_scenario(self.scenario_code, seed=self.current_seed)

        # Đo thời gian tính toán (không ghi sự kiện): lấy trung vị 3 lần nếu lượt đầu nhanh (< 50 ms)
        # để số liệu ổn định; lượt chậm (vd. S6 vô nghiệm) chỉ đo 1 lần để đổi kịch bản không bị trễ.
        def _time_ms(improved: bool) -> float:
            samples = []
            for _ in range(3):
                t0 = time.perf_counter()
                run_search(self.algorithm, self.sc.world, self.sc.start, self.sc.goal, improved=improved)
                samples.append((time.perf_counter() - t0) * 1000)
                if samples[0] >= 50:
                    break
            return sorted(samples)[len(samples) // 2]

        self.ms_before = _time_ms(False)
        self.ms_after = _time_ms(True)

        self.res_before = run_search(self.algorithm, self.sc.world, self.sc.start, self.sc.goal,
                                     improved=False, record=True)
        self.res_after = run_search(self.algorithm, self.sc.world, self.sc.start, self.sc.goal,
                                    improved=True, record=True)

        self.pb_before = Playback(self.res_before)
        self.pb_after = Playback(self.res_after)
        self.result = self.res_before if self.mode == "before" else self.res_after
        self.pb = self.pb_before if self.mode == "before" else self.pb_after

        if self.mode == "both":
            self.pb_before.jump_to_end()
            self.pb_after.jump_to_end()
        # Góc nhìn tự động theo các đường bay ĐANG hiển thị (chế độ "both" xét cả Trước lẫn Sau)
        shown = [self.res_before, self.res_after] if self.mode == "both" else [self.result]
        self._auto_view = plots.best_view(self.sc.world, self.sc.start, self.sc.goal,
                                          paths=[r.path for r in shown if r.found])
        self._draw_scene()

    def _draw_scene(self):
        ax = self.ax3d
        elev, azim = (ax.elev, ax.azim) if self._user_rotated else self._auto_view
        ax.cla()
        plots.draw_world(ax, self.sc.world, self.sc.start, self.sc.goal, view=(elev, azim))
        self._scene_drawn = True

        main_color = plots.COLORS["before"] if self.mode == "before" else plots.COLORS["after"]

        # Đường dự kiến tĩnh (vẽ sẵn trên nền để không phải vẽ lại mỗi khung hình!).
        # Được ẩn trong pha "đang duyệt" để không lộ đáp án trước khi thuật toán tìm xong (xem _refresh).
        self._plan_artists = []
        if self.mode == "both":
            if self.res_before.found:
                bx, by, bz = zip(*self.res_before.path)
                self._plan_artists += ax.plot(bx, by, bz, color=plots.COLORS["before"], lw=1.3, ls=":",
                                              alpha=0.55, zorder=23)
            if self.res_after.found:
                ax_x, ax_y, ax_z = zip(*self.res_after.path)
                self._plan_artists += ax.plot(ax_x, ax_y, ax_z, color=plots.COLORS["after"], lw=1.4, ls=":",
                                              alpha=0.55, zorder=23)
                if len(self.res_after.path) > 2:
                    wx, wy, wz = zip(*self.res_after.path[1:-1])
                    self._plan_artists += ax.plot(wx, wy, wz, marker="o", ms=4.8, ls="none",
                                                  color=plots.COLORS["after"], mec="white", mew=0.6, zorder=24)
        else:
            if self.result.found:
                px, py, pz = zip(*self.result.path)
                self._plan_artists += ax.plot(px, py, pz, color=main_color, lw=1.4, ls=":", alpha=0.55, zorder=23)
                if self.result.improved and len(self.result.path) > 2:
                    wx, wy, wz = zip(*self.result.path[1:-1])
                    self._plan_artists += ax.plot(wx, wy, wz, marker="o", ms=4.8, ls="none", color=main_color,
                                                  mec="white", mew=0.6, zorder=24)

        # Các đối tượng ĐỘNG thuần Line3D (siêu nhanh cho Blitting 60 FPS)
        self.wave_line, = ax.plot([], [], [], marker="o", ms=4.2, ls="none",
                                  color=main_color, alpha=0.6, zorder=25)
        self.before_flown_line, = ax.plot([], [], [], color=plots.COLORS["before"],
                                          lw=2.5, ls="--", alpha=0.92, zorder=26)
        self.halo_line, = ax.plot([], [], [], color="white", lw=5.2, alpha=0.92, zorder=27)
        self.flown_line, = ax.plot([], [], [], color=main_color,
                                   lw=3.2, ls=("--" if self.mode == "before" else "-"), zorder=28)

        pos_s = tuple(float(v) for v in self.sc.start)
        self.uav_before_artists = plots.draw_uav(
            ax, self.pb_before.uav_point or pos_s, scale=0.76,
            yaw=self.pb_before.uav_yaw, body_color=plots.COLORS["before"], alpha=0.82,
        )
        self.uav_artists = plots.draw_uav(
            ax, self.pb.uav_point or pos_s, scale=0.86, yaw=self.pb.uav_yaw,
        )

        self._dynamic_3d = [
            self.wave_line,
            self.before_flown_line,
            self.halo_line,
            self.flown_line,
            *self.uav_before_artists,
            *self.uav_artists,
        ]

        seed_tag = "Bản đồ chuẩn" if self.current_seed == 0 else f"Ngẫu nhiên #{self.current_seed}"
        ax.set_title(
            f"{self.sc.code} – {self.sc.name}\n{ALGO_LABELS[self.algorithm]}  |  {UI_MODES[self.mode]}  |  {seed_tag}",
            fontsize=11.6, weight="bold", pad=8,
        )
        self.last_event = None
        self._panel_state = None
        self._blit_bg = None
        self._update_static_info_text()
        self._refresh(allow_blit=False)

    # ------------------------------------------------------------------ Blitting 60 FPS
    def _all_dynamic_artists(self):
        return [*self._dynamic_3d, *self._dynamic_top, *self._dynamic_alt, self.live_info_text]

    def _sim_bbox(self) -> Bbox:
        w, h = self.fig.canvas.get_width_height()
        return Bbox.from_bounds(w * 0.182, h * 0.052, w * 0.818, h * 0.946)

    def _disable_blit(self, redraw: bool = True):
        was_anim = any(a.get_animated() for a in self._all_dynamic_artists())
        for a in self._all_dynamic_artists():
            a.set_animated(False)
        self._blit_bg = None
        if redraw and was_anim:
            self.fig.canvas.draw_idle()

    def _ensure_blit_bg(self) -> bool:
        if not getattr(self.fig.canvas, "supports_blit", False) or self._mouse_dragging_3d:
            return False
        if self._blit_bg is None:
            for a in self._all_dynamic_artists():
                a.set_animated(True)
            self.fig.canvas.draw()
            self._blit_bg = self.fig.canvas.copy_from_bbox(self._sim_bbox())
        return True

    def _blit_frame(self):
        self.fig.canvas.restore_region(self._blit_bg)
        for a in self._dynamic_3d:
            if a.get_visible():
                self.ax3d.draw_artist(a)
        for a in self._dynamic_top:
            if a.get_visible():
                self.ax_top.draw_artist(a)
        for a in self._dynamic_alt:
            if a.get_visible():
                self.ax_alt.draw_artist(a)
        self.ax_info.draw_artist(self.live_info_text)
        self.fig.canvas.blit(self._sim_bbox())
        self.fig.canvas.flush_events()

    # ------------------------------------------------------------------ cập nhật dữ liệu khung hình
    def _refresh(self, allow_blit: bool = False):
        pb, r = self.pb, self.result
        searching = pb.phase == "search"

        # 1. Đảm bảo nền tĩnh của 2 khung bên phải khớp trạng thái pha hiện tại
        show_paths = r.found and not searching
        state = (id(r), self.mode, show_paths)
        if state != self._panel_state:
            self._panel_state = state
            self._blit_bg = None  # pha vừa đổi -> cần vẽ lại nền tĩnh 1 lần duy nhất
            was_anim = any(a.get_animated() for a in self._all_dynamic_artists())
            for a in self._all_dynamic_artists():
                a.set_animated(False)
            self._rebuild_side_axes(show_paths)
            if was_anim and allow_blit:
                for a in self._all_dynamic_artists():
                    a.set_animated(True)

        # 1b. Ẩn đường dự kiến khi đang duyệt (đổi pha đã kéo theo vẽ lại nền tĩnh ở bước 1)
        for a in self._plan_artists:
            a.set_visible(not searching)

        # 2. Vệt sóng tìm kiếm gọn nhẹ
        if searching and pb.search_i > 0:
            tail = pb.shown_expanded[-WAVE_TAIL:]
            xs, ys, zs = zip(*tail)
            self.wave_line.set_data_3d(list(xs), list(ys), list(zs))
            self.wave_line.set_visible(True)
        else:
            self.wave_line.set_data_3d([], [], [])
            self.wave_line.set_visible(False)

        # 3. Quỹ đạo & UAV đối chiếu Trước cải tiến (khi ở chế độ "both")
        show_ghost = (self.mode == "both" and not searching and self.res_before.found)
        if show_ghost:
            bf = self.pb_before.flown_path
            if bf:
                bx, by, bz = zip(*bf)
                self.before_flown_line.set_data_3d(bx, by, bz)
            bpos = self.pb_before.uav_point or tuple(float(v) for v in self.sc.start)
            plots.move_uav(self.uav_before_artists, bpos, scale=0.76, yaw=self.pb_before.uav_yaw)
            for a in self.uav_before_artists:
                a.set_visible(True)
            self.before_flown_line.set_visible(True)
        else:
            self.before_flown_line.set_data_3d([], [], [])
            self.before_flown_line.set_visible(False)
            for a in self.uav_before_artists:
                a.set_visible(False)

        # 4. Quỹ đạo & UAV chính
        if not searching and r.found:
            fp = pb.flown_path
            fx, fy, fz = zip(*fp) if fp else ([], [], [])
            self.flown_line.set_data_3d(fx, fy, fz)
            self.flown_line.set_visible(True)
            if self.mode != "before":
                self.halo_line.set_data_3d(fx, fy, fz)
                self.halo_line.set_visible(True)
            else:
                self.halo_line.set_visible(False)
        else:
            self.flown_line.set_data_3d([], [], [])
            self.flown_line.set_visible(False)
            self.halo_line.set_visible(False)

        pos = pb.uav_point or tuple(float(v) for v in self.sc.start)
        plots.move_uav(self.uav_artists, pos, scale=0.86, yaw=pb.uav_yaw)

        # 5. Chấm vị trí trên bản đồ 2D & đồ thị độ cao
        self.top_marker.set_data([pos[0]], [pos[1]])
        if show_ghost and self.pb_before.uav_point is not None:
            bp = self.pb_before.uav_point
            self.top_before_dot.set_data([bp[0]], [bp[1]])
            self.top_before_dot.set_visible(True)
            b_m = self.sc.world.meters_length(self.pb_before.flown_path)
            self.alt_before_dot.set_data([b_m], [bp[2]])
            self.alt_before_dot.set_visible(True)
        else:
            self.top_before_dot.set_visible(False)
            self.alt_before_dot.set_visible(False)

        if show_paths:
            cur_m = self.sc.world.meters_length(pb.flown_path)
            self.alt_marker.set_data([cur_m], [pos[2]])
            self.alt_marker.set_visible(True)
        else:
            self.alt_marker.set_visible(False)

        self._update_info_text(pos)

        if allow_blit and self.running and self._ensure_blit_bg():
            self._blit_frame()
        else:
            self._disable_blit(redraw=False)
            self.fig.canvas.draw_idle()

    def _active_paths_for_2d(self, show: bool):
        if not show:
            return []
        if self.mode == "both":
            out = []
            if self.res_before.found:
                out.append((self.res_before.path, plots.COLORS["before"], "Trước cải tiến", "--"))
            if self.res_after.found:
                out.append((self.res_after.path, plots.COLORS["after"], "Sau cải tiến", "-"))
            return out
        col = plots.COLORS["before"] if self.mode == "before" else plots.COLORS["after"]
        ls = "--" if self.mode == "before" else "-"
        lbl = "Trước cải tiến" if self.mode == "before" else "Sau cải tiến"
        return [(self.result.path, col, lbl, ls)] if self.result.found else []

    def _rebuild_side_axes(self, show_paths: bool):
        r = self.result
        paths = self._active_paths_for_2d(show_paths)
        exp_cells = [c for c, *_ in r.events] if (show_paths and self.show_2d_expanded) else ()

        self.ax_top.cla()
        plots.draw_top_view(self.ax_top, self.sc.world, self.sc.start, self.sc.goal,
                            paths=paths, expanded_cells=exp_cells,
                            title="Hình chiếu bằng 300m × 300m", show_xlabel=False)
        self.top_before_dot, = self.ax_top.plot([], [], marker="o", ms=5.8, ls="none",
                                                color=plots.COLORS["before"], mec="white", mew=0.8, zorder=9)
        self.top_marker, = self.ax_top.plot([], [], marker="o", ms=6.5, ls="none",
                                            color="black", mec="white", mew=0.9, zorder=10)
        self._dynamic_top = [self.top_before_dot, self.top_marker]

        self.ax_alt.cla()
        plots.draw_altitude(self.ax_alt, self.sc.world, paths=paths,
                            title="Độ cao theo quãng đường (m)")
        self.alt_before_dot, = self.ax_alt.plot([], [], marker="o", ms=5.8, ls="none",
                                                color=plots.COLORS["before"], mec="white", mew=0.7, zorder=7)
        self.alt_marker, = self.ax_alt.plot([], [], marker="o", ms=6.2, ls="none",
                                            color="black", mec="white", mew=0.8, zorder=8)
        self._dynamic_alt = [self.alt_before_dot, self.alt_marker]

    def _update_static_info_text(self):
        """Chỉ cập nhật 1 lần khi nạp bản đồ / đổi thuật toán -> tốn 0 ms trong lúc UAV đang bay!"""
        rb, ra, sc = self.res_before, self.res_after, self.sc
        w = sc.world
        lines = [
            f"Kịch bản: {sc.code} (300m×300m×{int(w.nz * w.z_meters)}m) | c_up={w.vertical_up:g}, c_down={w.vertical_down:g}",
            f"S={sc.start} -> G={sc.goal}",
        ]
        if rb.found and ra.found:
            lines += [
                "SO SÁNH TRƯỚC  ->  SAU CẢI TIẾN:",
                f" • Ô mở rộng  : {rb.expanded:>4d} -> {ra.expanded:>4d} ô   ({_pct_change(rb.expanded, ra.expanded)})",
                f" • Quãng đường : {rb.meters_length:>5.0f} -> {ra.meters_length:>5.0f} m   ({_pct_change(rb.meters_length, ra.meters_length)})",
                f" • Năng lượng : {rb.energy_cost:>5.1f} -> {ra.energy_cost:>5.1f}     ({_pct_change(rb.energy_cost, ra.energy_cost)})",
                f" • Số lần rẽ  : {rb.turns:>4d} -> {ra.turns:>4d}       | Dây z=1: {rb.risk_hits} -> {ra.risk_hits}",
                f" • Thời gian  : {self.ms_before:>5.1f} -> {self.ms_after:>5.1f} ms  ({_pct_change(self.ms_before, self.ms_after)})",
            ]
        else:
            lines += [
                f" • Cả Trước & Sau cải tiến đều duyệt {rb.expanded} ô và",
                "   xác nhận không có hành lang bay hợp lệ.",
                f" • Thời gian  : {self.ms_before:.1f} -> {self.ms_after:.1f} ms",
            ]
        if sc.note:
            lines.append(textwrap.fill(f"Nhận xét: {sc.note}", width=48))
        self.static_info_text.set_text("\n".join(lines))

    def _update_info_text(self, pos):
        pb, rb, ra = self.pb, self.res_before, self.res_after
        both_done = self._is_all_finished()
        if not self.result.found:
            msg = "Trạng thái: KHÔNG CÓ ĐƯỜNG – UAV giữ an toàn tại đê S"
        elif both_done:
            msg = f"Hoàn tất (Tốc độ {self.speed_mult:.1f}x) – Bấm Space để bay lại"
        elif pb.phase == "search":
            msg = f"[{self.speed_mult:.1f}x] Đang duyệt: {pb.search_i}/{self.result.expanded} ô"
        elif self.mode == "both" and rb.found and ra.found:
            sa_m = self.sc.world.meters_length(self.pb_after.flown_path)
            sb_m = self.sc.world.meters_length(self.pb_before.flown_path)
            msg = f"[{self.speed_mult:.1f}x] Sau: {sa_m:4.0f}/{ra.meters_length:.0f}m  |  Trước: {sb_m:4.0f}/{rb.meters_length:.0f}m"
        else:
            cur_m = self.sc.world.meters_length(pb.flown_path)
            msg = f"[{self.speed_mult:.1f}x] Cao {pos[2]*3:.1f}m ({pos[2]:.1f}T) | Đã bay {cur_m:4.0f}/{self.result.meters_length:.0f}m"
        if msg != self.live_info_text.get_text():
            self.live_info_text.set_text(msg)

    # ------------------------------------------------------------------ vòng lặp 60 FPS
    def _is_all_finished(self) -> bool:
        if self.mode == "both":
            return self.pb_before.finished and self.pb_after.finished
        return self.pb.finished

    def _start_race_or_replay(self):
        if self.mode == "both":
            # Ở chế độ So sánh Trước & Sau: cho cả 2 UAV xuất phát bay trực tiếp từ S để thấy chênh lệch tốc độ về đích!
            self.pb_before.reset()
            self.pb_after.reset()
            self.pb_before.skip_search()
            self.pb_after.skip_search()
        else:
            self.pb.reset()

    def _tick(self):
        if self._is_all_finished():
            self.timer.stop()
            self.running = False
            self._last_tick_t = None
            self._refresh(allow_blit=False)
            return

        now = time.perf_counter()
        dt = 0.018 if self._last_tick_t is None else (now - self._last_tick_t)
        self._last_tick_t = now
        climb_slow = self.sc.world.vertical_cost

        if self.mode == "both":
            if not self.pb_before.finished:
                self.pb_before.advance_dt(dt, self.speed_mult, climb_slowdown=climb_slow)
            if not self.pb_after.finished:
                self.last_event = self.pb_after.advance_dt(dt, self.speed_mult, climb_slowdown=climb_slow)
        else:
            self.last_event = self.pb.advance_dt(dt, self.speed_mult, climb_slowdown=climb_slow)

        self._refresh(allow_blit=True)

    def toggle(self):
        if self._is_all_finished():
            self._start_race_or_replay()
        self.running = not self.running
        if self.running:
            self._last_tick_t = time.perf_counter()
            self.timer.start()
            self._refresh(allow_blit=True)
        else:
            self.timer.stop()
            self._last_tick_t = None
            self._disable_blit(redraw=True)
            self._refresh(allow_blit=False)

    def step_once(self):
        self.timer.stop()
        self.running = False
        self._last_tick_t = None
        self._disable_blit(redraw=False)
        if self._is_all_finished():
            self._start_race_or_replay()
        if self.mode == "both":
            if not self.pb_before.finished:
                self.pb_before.step()
            if not self.pb_after.finished:
                self.last_event = self.pb_after.step()
        elif not self.pb.finished:
            self.last_event = self.pb.step()
        self._refresh(allow_blit=False)

    def skip_to_done(self):
        self.timer.stop()
        self.running = False
        self._last_tick_t = None
        self._disable_blit(redraw=False)
        self.pb_before.jump_to_end()
        self.pb_after.jump_to_end()
        self.last_event = None
        self._refresh(allow_blit=False)

    def reset(self):
        self.timer.stop()
        self.running = False
        self._last_tick_t = None
        self._disable_blit(redraw=False)
        if self.mode == "both":
            self._start_race_or_replay()
        else:
            self.pb.reset()
        self.last_event = None
        self._refresh(allow_blit=False)

    def save(self):
        self._disable_blit(redraw=False)
        out = Path("results") / "demo_screenshots"
        out.mkdir(parents=True, exist_ok=True)
        safe_code = self.sc.code.replace("#", "_seed")
        safe_algo = self.algorithm.replace("*", "star")
        path = out / f"{safe_code}_{safe_algo}_{self.mode}_{datetime.now():%Y%m%d_%H%M%S}.png"
        self.fig.savefig(path, dpi=140)
        print(f"Đã lưu {path}")
        return path


def main(scenario="S4", algorithm="A*", mode="both", seed=0):
    app = DemoApp(scenario, algorithm, mode, seed=seed)
    plt.show()
    return app
