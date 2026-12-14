"""Chạy thực nghiệm cho đúng 2 thuật toán chính (Greedy Best-First Search và A*),
đối chiếu Trước và Sau cải tiến trên:
  1. 6 kịch bản chuẩn S1–S6 (seed = 0)
  2. Bộ biến thể ngẫu nhiên ĐÚNG THEO TỪNG KỊCH BẢN S1–S5 (mặc định 15 seed x 5 kịch bản = 75 bản đồ)
"""
from __future__ import annotations

import argparse
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uav import plots  # noqa: E402
from uav.experiments import (CSV_FIELDS, run_fixed, run_random_by_scenario,  # noqa: E402
                             summarize_random, write_csv, write_runs_json)
from uav.scenarios import build_scenario, export_all_scenarios_json  # noqa: E402


def save(fig, path: Path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  đã lưu {path}")


def make_figures(recorded: dict, random_summary: list[dict] | None, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc = {c: build_scenario(c, seed=0) for c in recorded}

    for code in ("S1", "S2", "S3", "S4", "S5", "S6"):
        save(plots.fig_scenario(sc[code]), fig_dir / f"01_ban_do_{code}.png")

    for code in ("S1", "S2", "S3", "S4", "S5"):
        save(
            plots.fig_before_after(sc[code], recorded[code]["A*"][False], recorded[code]["A*"][True]),
            fig_dir / f"02_Astar_truoc_sau_{code}.png",
        )

    for code in ("S1", "S2", "S4", "S5"):
        save(
            plots.fig_before_after(sc[code], recorded[code]["Greedy"][False], recorded[code]["Greedy"][True]),
            fig_dir / f"03_Greedy_truoc_sau_{code}.png",
        )

    for code in ("S2", "S1"):
        save(
            plots.fig_greedy_vs_astar(sc[code], recorded[code]["Greedy"][False], recorded[code]["A*"][False]),
            fig_dir / f"04_Greedy_vs_Astar_truoc_{code}.png",
        )
        save(
            plots.fig_greedy_vs_astar(sc[code], recorded[code]["Greedy"][True], recorded[code]["A*"][True]),
            fig_dir / f"04_Greedy_vs_Astar_sau_{code}.png",
        )

    if random_summary:
        save(plots.fig_random_summary(random_summary), fig_dir / "05_bo_ngau_nhien_theo_kich_ban.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--random-seeds", type=int, default=15, help="số seed ngẫu nhiên cho MỖI kịch bản S1–S5")
    p.add_argument("--random-repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--no-random", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)

    run_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    json_paths = export_all_scenarios_json("scenarios_json")
    print(f"Đã xuất {len(json_paths)} file kịch bản JSON chuẩn Mục 4.4 vào scenarios_json/")
    print(f"Thư mục kết quả: {run_dir}")
    print(f"Máy: {platform.platform()} | Python {sys.version.split()[0]} | {platform.processor()}")

    print(f"\n[1] 6 kịch bản chuẩn (seed=0) x 2 thuật toán x Trước/Sau ({args.repeats} lượt)")
    rows, recorded = run_fixed(args.repeats)
    write_csv(run_dir / "summary.csv", rows, CSV_FIELDS)
    write_runs_json(run_dir / "runs.json", recorded, args.repeats)

    summary = None
    if not args.no_random:
        print(f"\n[2] Biến thể ngẫu nhiên theo từng kịch bản S1–S5 ({args.random_seeds} seed mỗi kịch bản)")
        rrows = run_random_by_scenario(args.random_seeds, repeats=args.random_repeats)
        write_csv(run_dir / "random_maps.csv", rrows, CSV_FIELDS)
        summary = summarize_random(rrows)
        write_csv(run_dir / "random_summary.csv", summary)
        print("\n  Tổng hợp ngẫu nhiên theo từng kịch bản (Trước -> Sau cải tiến):")
        for s in summary:
            tag = "SAU  " if s["cai_tien"] else "TRƯỚC"
            print(f"   {s['nhom_kich_ban']} {s['thuat_toan']:6} [{tag}] "
                  f"mở_rộng_tb={s['mo_rong_tb']:>6} (Δ={s['thay_doi_mo_rong_so_voi_truoc_%']}%) | "
                  f"năng_lượng_tb={s['nang_luong_tb']} (Δ={s['thay_doi_nang_luong_so_voi_truoc_%']}%) | "
                  f"rẽ_tb={s['so_lan_re_tb']}")

    if not args.no_figures:
        print("\n[3] Xuất hình")
        make_figures(recorded, summary, run_dir / "figures")

    with open(run_dir / "may_chay.txt", "w", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()}\n{platform.platform()}\nPython {sys.version}\n"
                f"{platform.processor()}\nrepeats={args.repeats} random_seeds_per_scenario={args.random_seeds}\n")
    print(f"\nXong. Kết quả trong {run_dir}")


if __name__ == "__main__":
    main()
