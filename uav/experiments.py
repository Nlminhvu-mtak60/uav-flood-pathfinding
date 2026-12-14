"""Tổ chức lượt đo cho đúng 2 thuật toán chính (Greedy và A*), mỗi thuật toán ở hai trạng thái:
Trước cải tiến (cai_tien=0) và Sau cải tiến (cai_tien=1), trên cả 6 kịch bản chuẩn Việt Nam (seed=0)
lẫn bộ biến thể ngẫu nhiên theo đúng từng kịch bản (S1–S5, seed >= 1)."""
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from .scenarios import Scenario, all_scenarios, build_scenario
from .search import BASE_ALGORITHMS, SearchResult, run_search

CSV_FIELDS = [
    "kich_ban",
    "nhom_kich_ban",
    "seed",
    "thuat_toan",
    "cai_tien",
    "phien_ban",
    "c_up",
    "c_down",
    "tim_thay",
    "so_buoc_luoi",
    "quang_duong_m",
    "nang_luong",
    "so_o_day_dien_z1",
    "so_lan_re",
    "so_trang_thai_mo_rong",
    "thoi_gian_trung_vi_ms",
]


def measure(algo: str, improved: bool, sc: Scenario, repeats: int) -> tuple[SearchResult, float]:
    times, first = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = run_search(algo, sc.world, sc.start, sc.goal, improved=improved, record=False)
        times.append((time.perf_counter() - t0) * 1000)
        if first is None:
            first = r
        elif r.path != first.path or r.expanded != first.expanded:
            raise RuntimeError(f"Kết quả không ổn định: {sc.code}/{algo}/improved={improved}")
    return first, statistics.median(times)


def result_row(sc: Scenario, r: SearchResult, ms: float) -> dict:
    return {
        "kich_ban": sc.code,
        "nhom_kich_ban": sc.base_code,
        "seed": sc.seed,
        "thuat_toan": r.algorithm,
        "cai_tien": int(r.improved),
        "phien_ban": r.label,
        "c_up": sc.world.vertical_up,
        "c_down": sc.world.vertical_down,
        "tim_thay": int(r.found),
        "so_buoc_luoi": r.steps if r.found else "",
        "quang_duong_m": r.meters_length if r.found else "",
        "nang_luong": round(r.energy_cost, 3) if r.found else "",
        "so_o_day_dien_z1": r.risk_hits if r.found else "",
        "so_lan_re": r.turns if r.found else "",
        "so_trang_thai_mo_rong": r.expanded,
        "thoi_gian_trung_vi_ms": round(ms, 4),
    }


def run_fixed(repeats: int = 15, log=print) -> tuple[list[dict], dict]:
    rows, recorded = [], {}
    for sc in all_scenarios():
        recorded[sc.code] = {}
        for algo in BASE_ALGORITHMS:
            recorded[sc.code][algo] = {}
            for improved in (False, True):
                r, ms = measure(algo, improved, sc, repeats)
                rec = run_search(algo, sc.world, sc.start, sc.goal, improved=improved, record=True)
                if rec.path != r.path or rec.expanded != r.expanded:
                    raise RuntimeError(f"Lượt ghi diễn biến khác lượt đo: {sc.code}/{algo}/{improved}")
                rows.append(result_row(sc, r, ms))
                recorded[sc.code][algo][improved] = rec
                tag = "SAU  " if improved else "TRƯỚC"
                log(f"  {sc.code:3} {algo:6} [{tag}] mở_rộng={r.expanded:4d} "
                    f"dài={str(r.meters_length):>6}m chi_phí={str(r.energy_cost):>7} "
                    f"dây_z1={str(r.risk_hits):>4} rẽ={str(r.turns):>4} t={ms:.3f}ms")
    return rows, recorded


def run_random_by_scenario(seeds: int = 15, scenario_codes=("S1", "S2", "S3", "S4", "S5"),
                           repeats: int = 3, log=print) -> list[dict]:
    rows = []
    for code in scenario_codes:
        for seed in range(1, seeds + 1):
            sc = build_scenario(code, seed=seed)
            for algo in BASE_ALGORITHMS:
                for improved in (False, True):
                    r, ms = measure(algo, improved, sc, repeats)
                    rows.append(result_row(sc, r, ms))
        log(f"  nhóm kịch bản {code}: xong {seeds} biến thể ngẫu nhiên ({code}#1..{code}#{seeds})")
    return rows


def summarize_random(rows: list[dict]) -> list[dict]:
    out = []
    groups = sorted({r["nhom_kich_ban"] for r in rows})
    for gcode in groups:
        sub = [r for r in rows if r["nhom_kich_ban"] == gcode]
        for algo in BASE_ALGORITHMS:
            before_by_seed = {
                r["seed"]: r for r in sub if r["thuat_toan"] == algo and r["cai_tien"] == 0
            }
            for imp in (0, 1):
                rs = [r for r in sub if r["thuat_toan"] == algo and r["cai_tien"] == imp]
                found = [r for r in rs if r["tim_thay"]]
                exp = [r["so_trang_thai_mo_rong"] for r in rs]
                meters = [r["quang_duong_m"] for r in found]
                energies = [r["nang_luong"] for r in found]
                risks = [r["so_o_day_dien_z1"] for r in found]
                turns = [r["so_lan_re"] for r in found]
                exp_change = [
                    (r["so_trang_thai_mo_rong"] - before_by_seed[r["seed"]]["so_trang_thai_mo_rong"])
                    / before_by_seed[r["seed"]]["so_trang_thai_mo_rong"] * 100.0
                    for r in rs if before_by_seed[r["seed"]]["so_trang_thai_mo_rong"] > 0
                ]
                energy_change = [
                    (r["nang_luong"] - before_by_seed[r["seed"]]["nang_luong"])
                    / before_by_seed[r["seed"]]["nang_luong"] * 100.0
                    for r in found if before_by_seed[r["seed"]]["tim_thay"]
                ]
                out.append({
                    "nhom_kich_ban": gcode,
                    "thuat_toan": algo,
                    "cai_tien": imp,
                    "so_ban_do": len(rs),
                    "ty_le_tim_thay": round(len(found) / len(rs), 3) if rs else 0,
                    "mo_rong_tb": round(statistics.mean(exp), 1),
                    "quang_duong_m_tb": round(statistics.mean(meters), 1) if meters else "",
                    "nang_luong_tb": round(statistics.mean(energies), 2) if energies else "",
                    "day_dien_z1_tb": round(statistics.mean(risks), 2) if risks else 0,
                    "so_lan_re_tb": round(statistics.mean(turns), 2) if turns else "",
                    "thay_doi_mo_rong_so_voi_truoc_%": round(statistics.mean(exp_change), 2) if exp_change else "",
                    "thay_doi_nang_luong_so_voi_truoc_%": round(statistics.mean(energy_change), 2) if energy_change else "",
                    "thoi_gian_trung_vi_ms": round(statistics.median(r["thoi_gian_trung_vi_ms"] for r in rs), 4),
                })
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_runs_json(path: Path, recorded: dict, repeats: int) -> None:
    data = {"repeats": repeats, "scenarios": {}}
    for code, per_algo in recorded.items():
        sc = build_scenario(code, seed=0)
        data["scenarios"][code] = {
            "name": sc.name,
            "start": sc.start,
            "goal": sc.goal,
            "world": sc.world.to_dict(),
            "runs": {
                f"{algo}_{'after' if imp else 'before'}": {
                    "algorithm": algo,
                    "improved": imp,
                    "found": r.found,
                    "steps": r.steps,
                    "meters_length": r.meters_length,
                    "energy_cost": r.energy_cost,
                    "risk_hits": r.risk_hits,
                    "turns": r.turns,
                    "expanded": r.expanded,
                    "path": [list(p) for p in r.path],
                }
                for algo, d in per_algo.items()
                for imp, r in d.items()
            },
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
