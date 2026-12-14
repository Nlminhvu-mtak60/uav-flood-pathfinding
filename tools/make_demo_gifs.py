"""Xuất ảnh GIF khung 3D của demo (UAV bay thật như khi bấm Chạy) để đưa vào README.

    python tools/make_demo_gifs.py

Dùng lại đúng DemoApp của demo.py (chạy ẩn, backend Agg), chỉ giữ khung 3D rồi cho
Playback tiến theo thời gian từng khung hình. Ảnh lưu ở results/demo_gifs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uav.playback import BASE_FLIGHT_SPEED, BASE_SEARCH_RATE  # noqa: E402
from uav.ui import DemoApp  # noqa: E402

OUT = ROOT / "results" / "demo_gifs"
FPS = 15
DT = 1.0 / FPS
FLIGHT_FRAMES = 75      # số khung cho phần bay (UAV dài nhất)
SEARCH_FRAMES = 45      # số khung cho phần duyệt (chế độ một phiên bản)
HOLD_FRAMES = 20        # đứng yên ở cuối trước khi lặp lại
SIZE = (7.2, 6.3)
DPI = 90

# (tên file, kịch bản, thuật toán, chế độ)
JOBS = [
    ("S4_Astar_truoc_sau", "S4", "A*", "both"),
    ("S4_Astar_sau_duyet_va_bay", "S4", "A*", "after"),
    ("S5_Astar_truoc_sau", "S5", "A*", "both"),
    ("S2_Greedy_truoc_sau", "S2", "Greedy", "both"),
]


def only_3d(app: DemoApp) -> None:
    fig = app.fig
    fig.set_size_inches(*SIZE)
    for ax in list(fig.axes):         # bỏ cột nút, bản đồ 2D, đồ thị độ cao, bảng số liệu
        if ax is not app.ax3d:
            fig.delaxes(ax)
    for coll in (fig.legends, fig.texts, fig.artists, fig.patches, fig.lines):
        coll.clear()
    # Nút chọn (RadioButtons) tự vẽ lại qua sự kiện draw_event -> gỡ để không còn sót chấm tròn
    fig.canvas.callbacks.callbacks.pop("draw_event", None)
    app.ax3d.set_position([0.02, 0.01, 0.96, 0.86])


def grab(app: DemoApp) -> Image.Image:
    app.fig.canvas.draw()
    buf = np.asarray(app.fig.canvas.buffer_rgba())[..., :3]
    return Image.fromarray(buf.copy())


def render(app: DemoApp, pbs) -> Image.Image:
    app._refresh(allow_blit=False)
    return grab(app)


def make(name: str, scenario: str, algo: str, mode: str) -> Path:
    app = DemoApp(scenario, algo, mode)
    only_3d(app)
    pbs = [app.pb_before, app.pb_after] if mode == "both" else [app.pb]
    app._start_race_or_replay()
    if mode != "both":
        app.pb.reset()

    longest = max(p.total_length for p in pbs) or 1.0
    # độ chậm khi leo/hạ làm phần bay dài hơn chút, chấp nhận
    flight_speed = longest / (BASE_FLIGHT_SPEED * DT * FLIGHT_FRAMES)
    climb = app.sc.world.vertical_cost

    frames = [render(app, pbs)]
    while not all(p.finished for p in pbs):
        for p in pbs:
            if p.finished:
                continue
            if p.phase == "search":
                n = len(p.result.events)
                adaptive = max(1.0, n / 220.0)
                speed = n / (BASE_SEARCH_RATE * adaptive * DT * SEARCH_FRAMES)
                p.advance_dt(DT, speed)
            else:
                p.advance_dt(DT, flight_speed, climb_slowdown=climb)
        frames.append(render(app, pbs))
        if len(frames) > 400:
            break
    frames += [frames[-1]] * HOLD_FRAMES

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.gif"
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / FPS),
                loop=0, optimize=True, disposal=1)
    import matplotlib.pyplot as plt
    plt.close(app.fig)
    print(f"{path.relative_to(ROOT)}: {len(frames)} khung, {path.stat().st_size / 1e6:.1f} MB")
    return path


if __name__ == "__main__":
    for job in JOBS:
        make(*job)
