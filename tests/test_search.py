import pytest

from uav.scenarios import SCENARIO_CODES, build_scenario
from uav.search import BASE_ALGORITHMS, astar, dijkstra_reference, greedy, heuristic, run_search
from uav.world import World


def assert_valid_grid_path(world: World, grid_path, start, goal):
    assert grid_path[0] == start and grid_path[-1] == goal
    for c in grid_path:
        assert world.is_free(c), f"{c} va chạm hoặc ngoài lưới"
    for a, b in zip(grid_path, grid_path[1:]):
        assert sum(abs(i - j) for i, j in zip(a, b)) == 1, f"{a}->{b} không kề nhau"


def assert_safe_continuous_trajectory(world: World, path, start, goal, avoid_risk: bool = False):
    assert tuple(round(v) for v in path[0]) == start
    assert tuple(round(v) for v in path[-1]) == goal
    for a, b in zip(path, path[1:]):
        assert world.line_of_sight(a, b, pad=0.15, avoid_risk=avoid_risk), f"Đoạn {a}->{b} không an toàn!"


def test_asymmetric_heuristic_consistency_on_all_edges():
    """Chứng minh bằng kiểm thử: h(a) <= c(a, b) + h(b) trên mọi cạnh khi vertical_down = 0.8 < 1.0."""
    s = build_scenario("S1")
    w = s.world
    g = s.goal
    for x in range(0, w.nx, 4):
        for y in range(0, w.ny, 4):
            for z in range(1, w.nz + 1):
                a = (x, y, z)
                if not w.is_free(a):
                    continue
                ha = heuristic(w, a, g, use_weights=True)
                for b in w.neighbors(a):
                    hb = heuristic(w, b, g, use_weights=True)
                    assert ha <= w.step_cost(a, b, use_weights=True) + hb + 1e-9


@pytest.mark.parametrize("code", SCENARIO_CODES)
@pytest.mark.parametrize("algo", BASE_ALGORITHMS)
@pytest.mark.parametrize("improved", [False, True])
def test_scenarios_before_and_after(code, algo, improved):
    s = build_scenario(code)
    ref_cost = dijkstra_reference(s.world, s.start, s.goal, use_weights=True)
    r = run_search(algo, s.world, s.start, s.goal, improved=improved)
    if code == "S6":
        assert ref_cost is None and not r.found and r.path == []
        return
    assert r.found
    assert_valid_grid_path(s.world, r.grid_path, s.start, s.goal)
    assert_safe_continuous_trajectory(s.world, r.path, s.start, s.goal, avoid_risk=improved)
    if algo == "A*" and improved:
        assert r.grid_cost == pytest.approx(ref_cost)


def test_vietnam_scenarios_show_concrete_improvements():
    # S1 (Làng ven sông Lệ Thủy): Trước cải tiến bay xuyên dây điện hạ thế z=1; Sau cải tiến vượt trên dây điện (0 ô rủi ro)
    s1 = build_scenario("S1")
    b1 = astar(s1.world, s1.start, s1.goal, improved=False)
    a1 = astar(s1.world, s1.start, s1.goal, improved=True)
    assert b1.risk_hits > 0 and a1.risk_hits == 0
    assert a1.energy_cost < b1.energy_cost - 10.0

    # S2 (Phố nhà ống Quy Nhơn): Greedy sập bẫy hẻm nhà ống dài hơn A* trên 70m
    s2 = build_scenario("S2")
    for imp in (False, True):
        rg = greedy(s2.world, s2.start, s2.goal, improved=imp)
        ra = astar(s2.world, s2.start, s2.goal, improved=imp)
        assert rg.meters_length > ra.meters_length + 70.0

    # S4 (Rốn lũ Tân Hóa): A* Sau cải tiến giảm >95% ô mở rộng và rút ngắn >100m quãng đường bay
    s4 = build_scenario("S4")
    b4 = astar(s4.world, s4.start, s4.goal, improved=False)
    a4 = astar(s4.world, s4.start, s4.goal, improved=True)
    assert a4.expanded < b4.expanded * 0.05
    assert a4.meters_length < b4.meters_length - 100.0

    # S5 (Bãi ngoài đê c_up=4): Trước cải tiến leo mái kho tốn nhiều năng lượng; Sau cải tiến bay vòng tầng 1 tiết kiệm pin
    s5 = build_scenario("S5")
    b5 = astar(s5.world, s5.start, s5.goal, improved=False)
    a5 = astar(s5.world, s5.start, s5.goal, improved=True)
    assert a5.energy_cost < b5.energy_cost - 5.0


@pytest.mark.parametrize("code", SCENARIO_CODES)
@pytest.mark.parametrize("seed", [1, 2])
def test_random_scenarios_preserve_phenomenon_and_safety(code, seed):
    s = build_scenario(code, seed=seed)
    ref_cost = dijkstra_reference(s.world, s.start, s.goal, use_weights=True)
    for algo in BASE_ALGORITHMS:
        rb = run_search(algo, s.world, s.start, s.goal, improved=False)
        ra = run_search(algo, s.world, s.start, s.goal, improved=True)
        if code == "S6":
            assert ref_cost is None and not rb.found and not ra.found
        else:
            assert rb.found and ra.found
            assert_safe_continuous_trajectory(s.world, ra.path, s.start, s.goal, avoid_risk=True)
            if algo == "A*":
                assert ra.grid_cost == pytest.approx(ref_cost)
