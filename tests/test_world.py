import json

import pytest

from uav.scenarios import SCENARIO_CODES, build_scenario, export_all_scenarios_json
from uav.world import BUILDING_KINDS, Building, World


def test_bounds_and_6_floor_ceiling():
    w = World()
    assert (w.nx, w.ny, w.nz) == (30, 30, 6)
    assert w.in_bounds((0, 0, 1)) and w.in_bounds((29, 29, 6))
    assert not w.in_bounds((0, 0, 0))   # không có tầng 0
    assert not w.in_bounds((0, 0, 7))   # vượt trần bay 6T (18m)
    assert not w.in_bounds((30, 0, 1)) and not w.in_bounds((-1, 0, 1))


def test_neighbor_order_and_no_ground():
    w = World()
    assert list(w.neighbors((5, 5, 2))) == [(6, 5, 2), (4, 5, 2), (5, 6, 2), (5, 4, 2), (5, 5, 3), (5, 5, 1)]
    assert (5, 5, 0) not in list(w.neighbors((5, 5, 1)))
    assert (5, 5, 7) not in list(w.neighbors((5, 5, 6)))


def test_voxel_grid_codes_0_1_2_3_and_json_spec(tmp_path):
    w = World(
        buildings=[
            Building(2, 3, 2, 3, 2, "house"),
            Building(10, 11, 10, 11, 6, "nofly", "helicopter_zone"),
        ],
        risk_cells={(5, 5, 1), (2, 2, 1)},  # (2,2,1) trùng nhà cứng nên phải ưu tiên mã 1
    )
    vg = w.voxel_grid()
    assert vg[0][0][0] == 0   # trống
    assert vg[2][2][0] == 1   # nhà cứng
    assert vg[10][10][5] == 2  # vùng cấm bay NFZ
    assert vg[5][5][0] == 3   # vùng rủi ro dây điện hạ thế ở z=1

    files = export_all_scenarios_json(tmp_path)
    assert len(files) == 6
    data = json.loads((tmp_path / "S4.json").read_text(encoding="utf-8"))
    assert data["grid_size"] == {"nx": 30, "ny": 30, "nz": 6}
    assert data["resolution_meters"] == {"xy": 10.0, "z": 3.0}
    assert "low_altitude_risk_penalty" in data["cost_weights"]


def test_building_kinds_including_hill():
    assert "hill" in BUILDING_KINDS
    for k in BUILDING_KINDS:
        w = World(buildings=[Building(1, 2, 1, 2, 2, kind=k)])
        assert w.kind_map()[1][1] == k
    with pytest.raises(ValueError):
        World(buildings=[Building(1, 2, 1, 2, 2, kind="unknown")])


def test_asymmetric_up_down_and_risk_step_cost():
    w = World(vertical_up=4.0, vertical_down=0.8, low_altitude_penalty=2.5, risk_cells={(1, 0, 1)})
    assert w.step_cost((0, 0, 1), (0, 0, 2), use_weights=True) == pytest.approx(4.0)
    assert w.step_cost((0, 0, 2), (0, 0, 1), use_weights=True) == pytest.approx(0.8)
    assert w.step_cost((0, 0, 1), (1, 0, 1), use_weights=True) == pytest.approx(2.5)
    assert w.step_cost((0, 0, 1), (1, 0, 1), use_weights=False) == pytest.approx(1.0)


@pytest.mark.parametrize("code", SCENARIO_CODES)
def test_scenario_specific_random_generation_preserves_vietnam_terrain(code):
    s0 = build_scenario(code, seed=0)
    s1 = build_scenario(code, seed=1)
    s1_dup = build_scenario(code, seed=1)
    s2 = build_scenario(code, seed=2)

    assert s1.base_code == code and s1.seed == 1
    assert s1.world.blocked == s1_dup.world.blocked
    assert s1.world.blocked != s0.world.blocked
    assert s1.world.blocked != s2.world.blocked
    # Nước lũ ngập diện rộng đặc trưng Việt Nam (>60% bản đồ)
    assert len(s0.world.water) > 0.60 * s0.world.nx * s0.world.ny

    if code == "S1":
        assert s1.world.risk  # có dải dây điện hạ thế z=1
    elif code == "S3":
        assert any(b.kind == "hill" for b in s1.world.buildings)
        assert any(b.kind == "nofly" for b in s1.world.buildings)
    elif code == "S4":
        assert s1.goal[2] == 4
    elif code == "S5":
        assert s1.world.vertical_up == 4.0
    elif code == "S6":
        assert any(b.kind == "hill" for b in s1.world.buildings)
        assert any(b.kind == "nofly" for b in s1.world.buildings)
