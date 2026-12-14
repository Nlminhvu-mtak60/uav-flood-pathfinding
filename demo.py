"""Mở cửa sổ Demo UAV tiếp tế vùng lũ 3D (2 thuật toán Greedy Best-First Search & A*,
đối chiếu Trước/Sau cải tiến và sinh ngẫu nhiên theo đúng từng kịch bản S1–S6).

    python demo.py                                    # mặc định S4 chuẩn, A*, So sánh Trước & Sau
    python demo.py --scenario S1 --seed 2             # biến thể ngẫu nhiên #2 của kịch bản S1
    python demo.py --scenario S2 --algorithm Greedy
"""
import argparse

from uav.search import BASE_ALGORITHMS
from uav.ui import UI_MODES, UI_SCENARIOS, main

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="S4", choices=list(UI_SCENARIOS.keys()))
    p.add_argument("--algorithm", default="A*", choices=BASE_ALGORITHMS)
    p.add_argument("--mode", default="both", choices=list(UI_MODES.keys()))
    p.add_argument("--seed", type=int, default=0, help="0 = bản đồ chuẩn, >=1 = biến thể ngẫu nhiên cùng kịch bản")
    a = p.parse_args()
    main(a.scenario, a.algorithm, a.mode, seed=a.seed)
