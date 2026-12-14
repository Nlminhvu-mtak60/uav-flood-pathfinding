# Tìm đường bay cho UAV tiếp tế vùng lũ trong không gian 3D (Greedy Best-First Search và A\*)

Bài giữa kỳ môn Trí tuệ nhân tạo. Báo cáo: [NguyenLeMinhVu-TTNT.docx](NguyenLeMinhVu-TTNT.docx). Số liệu trong báo cáo lấy từ `results/20261207_100245`; ảnh chụp demo và terminal trong `results/demo_screenshots`.

- Lưới Voxel chuẩn **`30 × 30 × 6` (`300m × 300m × 18m`: `10m/ô ngang`, `3m/tầng`)**, đủ 4 mã ô `0..3` (kể cả vùng rủi ro dây điện hạ thế ở tầng `z=1`), bộ kịch bản chuẩn được xuất ra `scenarios_json/S1.json .. S6.json` khi chạy `run_experiments.py`.

## Ảnh demo

Giao diện `demo.py` – kịch bản S4 (rốn lũ, sân thượng trường học), A\* chế độ **So sánh Trước & Sau**: đường đỏ nét đứt là Trước cải tiến, đường xanh là Sau cải tiến.

![S4 – A* so sánh Trước & Sau](results/demo_screenshots/BC_01_S4_Astar_so_sanh.png)

| A\* Trước cải tiến đang duyệt S4 (2.189 ô mở rộng) | S5 – chở hàng nặng: Sau cải tiến bay thấp tầng 1 |
|:---:|:---:|
| ![S4 Trước cải tiến đang duyệt](results/demo_screenshots/BC_03_S4_Astar_truoc_dang_duyet.png) | ![S5 A* so sánh](results/demo_screenshots/BC_06_S5_Astar_so_sanh.png) |
| **S2 – Greedy bị dụ vào hẻm cụt rồi vòng ra** | **S6 – không có đường, UAV giữ an toàn tại điểm xuất phát** |
| ![S2 Greedy](results/demo_screenshots/BC_09_S2_Greedy_sau.png) | ![S6 vô nghiệm](results/demo_screenshots/BC_11_S6_Astar_so_sanh.png) |

Kết quả `python run_experiments.py` trên 6 kịch bản chuẩn:

<p align="center"><img src="results/demo_screenshots/BC_13_terminal_kich_ban_chuan.png" width="650" alt="Kết quả run_experiments.py"></p>

## Cài đặt & Chạy

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
python run_experiments.py
```

- Chương trình tập trung **đúng 2 thuật toán chính**: **`Greedy Best-First Search`** và **`A*`**.
- Trên cửa sổ `demo.py`, chế độ mặc định **`So sánh Trước & Sau`** hiển thị đồng thời đường bay **Trước cải tiến** (đỏ cam nét đứt) và **Sau cải tiến** (xanh dương đậm viền trắng) cùng bảng định lượng phần trăm cải thiện về **số ô mở rộng, quãng đường 3D, năng lượng tiêu hao, số lần rẽ và thời gian tính toán**.
- Phím tắt trên Demo: `Space` (Chạy / Tạm dừng), `→` (Từng bước), `r` (Đặt lại), `n` (**Sinh biến thể ngẫu nhiên đúng theo kịch bản đang chọn**: `S1#1`, `S2#1`...), `0` (**Về bản đồ chuẩn gốc**), `v` (**Về góc nhìn tự động**).
- Góc nhìn 3D được **tự chọn theo từng bản đồ** sao cho đường bay ít bị khối nhà che khuất nhất (nhìn chéo, S bên trái – G bên phải). Kéo chuột để tự xoay; góc tự xoay được giữ nguyên cho tới khi đổi kịch bản/bản đồ hoặc bấm `v`.
