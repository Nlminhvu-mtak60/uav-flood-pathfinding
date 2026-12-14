import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from uav.ui import DemoApp  # noqa: E402


def test_demo_app_two_algorithms_and_before_after_modes():
    app = DemoApp("S4", "A*", mode="both")
    try:
        # Mặc định mở ở chế độ So sánh Trước & Sau, đã hoàn tất sẵn để nhìn thấy rõ 2 đường bay
        assert app.pb.finished
        assert app.res_after.expanded < app.res_before.expanded

        # Chuyển sang chế độ Chỉ Trước cải tiến và đi từng bước
        app._set(mode="before")
        assert app.pb.search_i == 0
        app.step_once()
        assert app.pb.search_i == 1

        # Đổi sang thuật toán thứ 2: Greedy + Sau cải tiến
        app._set(scenario="S2", algorithm="Greedy", mode="after")
        app.skip_to_done()
        assert app.pb.finished

        # Chuyển sang S6 (không có đường)
        app._set(scenario="S6", mode="both")
        assert app.pb.finished and not app.result.found

        # Chuyển sang S3, bấm sinh ngẫu nhiên ĐÚNG KỊCH BẢN S3 -> S3#1, rồi quay về gốc S3
        app._set(scenario="S3", mode="both")
        assert app.sc.code == "S3"
        app.next_random_map()
        assert app.scenario_code == "S3" and app.sc.code == "S3#1"

        # Kiểm tra chạy đua mượt Blitting 60 FPS và đổi tốc độ trực tiếp
        app.sl_speed.set_val(2.5)
        assert abs(app.speed_mult - 2.5) < 1e-6
        app.toggle()
        for _ in range(15):
            app._tick()
        assert app.pb_after.flight_dist > 0.0
        app.toggle()  # tạm dừng sạch sẽ

        saved = app.save()
        assert saved.exists()
        saved.unlink()
        app.restore_canonical_map()
        assert app.sc.code == "S3" and app.current_seed == 0
    finally:
        plt.close(app.fig)
