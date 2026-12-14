from uav.playback import Playback
from uav.scenarios import build_scenario
from uav.search import astar, run_search
from uav.world import World


def make(code="S1", algo="A*", improved=True):
    s = build_scenario(code)
    return Playback(run_search(algo, s.world, s.start, s.goal, improved=improved, record=True))


def test_full_run_order_and_bounds():
    pb = make("S1", "A*", improved=True)
    r = pb.result
    phases = []
    while not pb.finished:
        ev = pb.step()
        phases.append(ev.phase)
        assert pb.flight_i <= len(pb.flight_points) - 1
    assert phases == ["search"] * r.expanded + ["flight"] * (len(pb.flight_points) - 1)
    assert tuple(round(v) for v in pb.uav_point) == (26, 15, 2)


def test_uav_stays_at_start_during_search():
    pb = make("S1", "A*", improved=False)
    for _ in range(5):
        pb.step()
        assert tuple(round(v) for v in pb.uav_point) == (2, 15, 1)


def test_no_path_has_no_flight():
    pb = make("S6", "A*", improved=True)
    phases = set()
    while not pb.finished:
        phases.add(pb.step().phase)
    assert phases == {"search"}
    assert pb.uav_point is None and pb.flown_path == []
    assert pb.step().phase == "done"


def test_reset_and_replay_identical():
    pb = make("S2", "Greedy", improved=True)
    first = []
    while not pb.finished:
        first.append(pb.step().point)
    pb.reset()
    second = []
    while not pb.finished:
        second.append(pb.step().point)
    assert first == second and pb.search_i == pb.result.expanded


def test_start_equals_goal():
    r = astar(World(), (2, 2, 1), (2, 2, 1), improved=True, record=True)
    pb = Playback(r)
    assert pb.finished and tuple(round(v) for v in pb.uav_point) == (2, 2, 1)


def test_continuous_advance_dt_scales_linearly_with_speed():
    pb_slow = make("S4", "A*", improved=True)
    pb_fast = make("S4", "A*", improved=True)
    pb_slow.skip_search()
    pb_fast.skip_search()

    pb_slow.advance_dt(0.2, speed_mult=0.5)
    pb_fast.advance_dt(0.2, speed_mult=2.5)
    # Tốc độ 2.5x phải đi được quãng đường gấp đúng 5 lần tốc độ 0.5x trong cùng khoảng thời gian!
    assert abs(pb_fast.flight_dist - 5.0 * pb_slow.flight_dist) < 1e-6
