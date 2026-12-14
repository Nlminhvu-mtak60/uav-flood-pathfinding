"""Bộ 6 kịch bản vùng lũ đặc trưng của Việt Nam trên lưới chuẩn 30x30x6 (300m x 300m x 18m),
hỗ trợ cả bản đồ chuẩn (seed=0), sinh biến thể ngẫu nhiên đúng từng loại địa hình (seed >= 1),
và xuất ra định dạng JSON chuẩn theo dac_ta_ban_do_uav_vung_lu_vn.md:

  * S1 – Làng ven sông miền Trung (kiểu Lệ Thủy - Quảng Bình): đê hẹp, nhà ngói san sát, lũy tre & dây điện hạ thế z=1.
  * S2 – Khu phố nhà ống ngập úng đô thị (kiểu Quy Nhơn / Huế): mạng ngõ hẻm nhà ống 3T–6T tạo bẫy chữ U.
  * S3 – Thung lũng ngầm tràn miền núi & trực thăng cứu hộ: hai triền đồi dốc bậc thang 2T–6T kẹp suối lũ + NFZ trực thăng.
  * S4 – Rốn lũ lòng chảo ngập sâu -> Trường học 3T (kiểu Tân Hóa): biển nước 90%, nóc nhà nhô 1T, đích sân thượng 12m.
  * S5 – Vùng bãi ngoài đê chở kiện hàng nặng (kiểu Chương Mỹ, c_up=4.0): dãy kho vật tư dài 2T chắn ngang.
  * S6 – Bản vùng trũng bị phong tỏa bởi vách núi 6T & điện 220kV: kiểm chứng vô nghiệm an toàn.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from .world import Building, Cell, World

NX, NY, NZ = 30, 30, 6


@dataclass
class Scenario:
    code: str
    name: str
    world: World
    start: Cell
    goal: Cell
    expected_cost: float | None = None
    note: str = ""
    base_code: str = ""
    seed: int = 0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.base_code:
            self.base_code = self.code.split("#")[0]
        self.world.validate_endpoints(self.start, self.goal)


# ====================================================================== MẶT NƯỚC LŨ ĐẶC TRƯNG VIỆT NAM
def _vn_flood_water(style: str, rng: random.Random | None = None) -> set[tuple[int, int]]:
    """Tạo vùng ngập thực tế Việt Nam: 80–92% bản đồ chìm trong nước lũ,
    chỉ còn tuyến đê/quốc lộ hẹp ở rìa và vài gò ốc đảo nhỏ."""
    ph = rng.uniform(0, 2 * math.pi) if rng else 0.0
    dy_shift = rng.uniform(-1.5, 1.5) if rng else 0.0
    water: set[tuple[int, int]] = set()

    for x in range(NX):
        for y in range(NY):
            if style == "le_thuy":
                # Đê hẹp phía tây (x <= 3 + uốn nhẹ), toàn bộ làng xã phía đông ngập trắng băng
                dike_edge = 3.2 + 0.8 * math.sin(y / 5.0 + ph)
                if x > dike_edge:
                    water.add((x, y))
            elif style == "urban":
                # Tuyến đường vành đai cao ở x <= 2, bên trong đô thị ngập 85% trừ vài gò nền cao
                if x > 2 and not (24 <= x <= 28 and 2 <= y <= 4):
                    water.add((x, y))
            elif style == "valley":
                # Thung lũng ngầm tràn: lòng thung lũng giữa hai sườn đồi ngập thành dòng lũ cuồn cuộn
                center = 14.5 + dy_shift + 2.2 * math.sin(x / 5.5 + ph)
                if abs(y - center) <= 9.5 and not (x <= 3 and y <= 8):
                    water.add((x, y))
            elif style == "tan_hoa":
                # Rốn lũ lòng chảo Tân Hóa: >90% là biển nước, chỉ còn mỏm quốc lộ góc tây nam & gò trường học
                c1 = 6 + (rng.randint(-1, 1) if rng else 0)
                if not (x + y <= c1 or (x >= 25 and y >= 23)):
                    water.add((x, y))
            elif style == "ngoai_de":
                # Tuyến đê sông Hồng ở x <= 3, toàn bộ bãi sông ngoài đê ngập sâu, chỉ có gò xóm nhỏ quanh G
                dike_x = 3.4 + 0.6 * math.cos(y / 6.0 + ph)
                if x > dike_x and not (25 <= x <= 27 and 14 <= y <= 16):
                    water.add((x, y))
    return water


def _wire_corridor(x0: int, x1: int, y0: int, y1: int, z: int = 1) -> set[Cell]:
    """Tạo dải ô rủi ro dây điện hạ thế / ngọn tre mấp mé mặt lũ (mã ô = 3)."""
    return {(x, y, z) for x in range(max(0, x0), min(NX - 1, x1) + 1)
            for y in range(max(0, y0), min(NY - 1, y1) + 1)}


def _can_place(b: Building, occupied: set[tuple[int, int]], keep_clear: list[tuple[int, int, int]]) -> bool:
    if b.x0 < 0 or b.x1 >= NX or b.y0 < 0 or b.y1 >= NY:
        return False
    for x, y in b.footprint():
        if (x, y) in occupied:
            return False
        for px, py, rad in keep_clear:
            if abs(x - px) <= rad and abs(y - py) <= rad:
                return False
    return True


def _add_if_clear(buildings: list[Building], occupied: set[tuple[int, int]],
                  b: Building, keep_clear: list[tuple[int, int, int]]) -> bool:
    if not _can_place(b, occupied, keep_clear):
        return False
    buildings.append(b)
    occupied.update(b.footprint())
    return True


# ====================================================================== 6 BẢN ĐỒ CHUẨN VIỆT NAM (seed = 0)
def _s1_le_thuy_village() -> Scenario:
    """S1 – Làng ven sông miền Trung (kiểu Lệ Thủy – Quảng Bình):
    Đê hẹp phía tây, xóm nhà ngói 1T–2T san sát dọc đường làng ngập, lũy tre làng, trạm BTS
    và mạng dây điện hạ thế giăng dọc ngõ ở z=1 (grid=3)."""
    b = [
        # Trạm trực ban trên mặt đê phía tây
        Building(1, 2, 11, 13, 1, "house", "Chốt đê"),
        Building(1, 2, 18, 20, 2, "building"),
        # Lũy tre làng chắn sóng đầu xóm
        Building(6, 7, 4, 9, 3, "tree", "Lũy tre làng"),
        Building(6, 7, 11, 13, 2, "tree"),
        Building(6, 7, 17, 19, 2, "tree"),
        Building(6, 7, 21, 26, 3, "tree"),
        # Dải nhà dân 1T–2T bám san sát hai bên trục đường làng ngập nước (y=14..16 là ngõ làng ngập!)
        Building(9, 12, 11, 13, 2, "house", "Xóm trên"),
        Building(14, 17, 11, 13, 1, "house"),
        Building(19, 22, 11, 13, 2, "house"),
        Building(9, 12, 17, 19, 1, "house", "Xóm dưới"),
        Building(14, 17, 17, 19, 2, "house"),
        Building(19, 22, 17, 19, 1, "house"),
        # Trạm BTS xã cao kịch trần 6T (18m) & nhà văn hóa cũ
        Building(15, 16, 14, 15, 6, "tower", "Trạm BTS"),
        Building(11, 13, 6, 8, 2, "building"),
        Building(17, 20, 22, 24, 2, "house"),
        # Cụm hộ dân cuối làng bị ngập sâu: G=(26, 15, 2) trên mái nhà 1T (cao 6m)
        Building(25, 27, 14, 16, 1, "house", "Mái hộ dân (G)"),
        Building(24, 26, 10, 12, 2, "house"),
        Building(24, 26, 18, 20, 2, "house"),
        Building(28, 29, 12, 18, 3, "tree"),
    ]
    # Mạng dây điện hạ thế & cáp viễn thông giăng dọc ngõ làng ngập ở tầng 1 (z=1)
    wires = (
        _wire_corridor(7, 23, 14, 16, z=1)
        | _wire_corridor(8, 23, 10, 10, z=1)
        | _wire_corridor(8, 23, 20, 20, z=1)
    )
    w = World(NX, NY, NZ, b, water=_vn_flood_water("le_thuy"), risk_cells=wires)
    return Scenario(
        "S1", "Làng ven sông Lệ Thủy (lũy tre & dây điện z=1)",
        w, (2, 15, 1), (26, 15, 2),
        note="Trước cải tiến bay thấp xuyên qua ngõ ngập đầy dây điện hạ thế (z=1); Sau cải tiến tự nâng lên tầng 2–3 vượt dây điện & mái nhà.",
    )


def _s2_urban_tube_alleys() -> Scenario:
    """S2 – Khu phố nhà ống ngập úng đô thị (kiểu Quy Nhơn / Huế):
    Các dãy nhà ống cao 4T–6T san sát tạo ngõ hẹp dài, khóa đáy chữ U đánh lừa Greedy."""
    b = [
        Building(4, 5, 16, 19, 3, "house"),
        # Hai dãy nhà ống liền kề cao 6T tạo ngõ phố hẹp hướng thẳng về phía Trạm y tế G
        Building(7, 22, 9, 10, 6, "building", "Nhà ống mặt phố"),
        Building(7, 16, 18, 19, 6, "building"),
        # Khối chung cư / bệnh viện 6T khóa cuối ngõ, ép lối trong ngõ phải vòng xa lên tận y=25
        Building(18, 22, 11, 24, 6, "building", "Cao ốc cuối ngõ"),
        Building(23, 23, 16, 23, 6, "tower", "Trụ điện trung thế"),
        # Các dãy nhà ống thấp trong ngõ & khu dân cư ven kênh thoát lũ phía nam
        Building(10, 15, 13, 15, 2, "house", "Nhà ngập trong hẻm"),
        Building(8, 13, 2, 5, 4, "building"),
        Building(15, 21, 2, 5, 3, "house"),
        Building(9, 15, 22, 25, 2, "house"),
        Building(16, 17, 26, 28, 3, "tree"),
        # Trạm y tế phường 2T làm điểm tiếp nhận thuốc cấp cứu: G=(26, 14, 3) trên sân thượng 9m
        Building(25, 27, 13, 15, 2, "building", "Trạm y tế 2T (G)"),
        Building(26, 28, 18, 22, 4, "building"),
    ]
    wires = _wire_corridor(8, 17, 11, 12, z=1) | _wire_corridor(8, 17, 16, 17, z=1)
    w = World(NX, NY, NZ, b, water=_vn_flood_water("urban"), risk_cells=wires)
    return Scenario(
        "S2", "Phố nhà ống ngập sâu & bẫy hẻm cụt (Quy Nhơn)",
        w, (2, 14, 1), (26, 14, 3),
        note="Greedy lao sâu vào hẻm nhà ống giữa phố rồi bị ép vòng xa phía bắc; A* rẽ sớm qua tuyến kênh thoát lũ phía nam.",
    )


def _s3_mountain_spillway_valley() -> Scenario:
    """S3 – Thung lũng ngầm tràn miền núi & trực thăng cứu hộ:
    Hai triền đồi dốc bậc thang (2T->4T->6T) kẹp suối lũ cắt ngầm tràn, giữa thung lũng có vùng trực thăng NFZ."""
    b = [
        # Triền núi phía bắc (dốc bậc thang từ lòng suối lên đỉnh 6T)
        Building(4, 27, 27, 29, 6, "hill", "Vách núi bắc"),
        Building(5, 26, 25, 26, 4, "hill"),
        Building(6, 14, 23, 24, 2, "hill"),
        # Triền núi phía nam (dốc bậc thang 2T -> 4T -> 6T)
        Building(5, 28, 0, 2, 6, "hill", "Vách núi nam"),
        Building(6, 27, 3, 4, 4, "hill"),
        Building(18, 25, 5, 7, 3, "hill"),
        # Vùng cấm bay trực thăng cứu hộ treo thả phao ngay trung tâm ngầm tràn (chạm trần 6T)
        Building(11, 18, 11, 18, 6, "nofly", "NFZ Trực thăng"),
        # Cụm nhà kho lâm trường 2T, rừng keo & đường dây vượt suối
        Building(8, 14, 19, 22, 6, "building"),
        Building(15, 17, 19, 23, 6, "tower", "Cột điện vượt suối"),
        Building(19, 23, 9, 13, 2, "house", "Kho trạm kiểm lâm 2T"),
        Building(6, 9, 11, 14, 3, "tree", "Rừng keo"),
        Building(22, 24, 15, 18, 3, "tree"),
        # Điểm trường bản vùng cao bị cô lập bên kia ngầm tràn: G=(26, 20, 2) trên mái nhà 1T
        Building(25, 27, 19, 21, 1, "house", "Điểm trường bản (G)"),
    ]
    wires = _wire_corridor(8, 18, 8, 9, z=1)
    w = World(NX, NY, NZ, b, water=_vn_flood_water("valley"), risk_cells=wires)
    return Scenario(
        "S3", "Thung lũng ngầm tràn miền núi & vùng trực thăng",
        w, (2, 7, 1), (26, 20, 2),
        note="Kẹp giữa hai triền núi dốc và vùng cấm bay trực thăng 6T: UAV lách hẻm thung lũng rồi nâng lên tầng 3 vượt mái trạm kiểm lâm.",
    )


def _s4_tan_hoa_flood_basin() -> Scenario:
    """S4 – Rốn lũ lòng chảo Tân Hóa (Quảng Bình) -> Sân thượng Trường học tránh lũ 3T (z=4):
    Biển nước ngập >90%, lác đác mái nhà cấp 4 ngập sát nóc (1T) & bụi tre, đích trên sân thượng 12m."""
    b = [
        Building(6, 8, 7, 9, 1, "house"),
        Building(10, 12, 14, 16, 1, "house"),
        Building(14, 16, 6, 8, 2, "tree"),
        Building(15, 17, 18, 20, 1, "house"),
        Building(19, 21, 11, 13, 1, "house"),
        Building(8, 10, 20, 22, 2, "tree"),
        Building(21, 22, 5, 7, 4, "tower"),
        # Trường học 3 tầng làm nhà tránh lũ cộng đồng: G=(26, 25, 4) ở độ cao 12m!
        Building(25, 28, 24, 27, 3, "building", "Trường tránh lũ 3T (G)"),
        Building(23, 24, 25, 27, 1, "house"),
    ]
    wires = _wire_corridor(5, 13, 10, 11, z=1) | _wire_corridor(14, 21, 15, 16, z=1)
    w = World(NX, NY, NZ, b, water=_vn_flood_water("tan_hoa"), risk_cells=wires)
    return Scenario(
        "S4", "Rốn lũ Tân Hóa → Sân thượng trường học 3T",
        w, (2, 3, 1), (26, 25, 4),
        note="Biển nước rốn lũ mênh mông: A* Sau cải tiến giảm >95% ô mở rộng và bay chéo thẳng một mạch lên sân thượng trường học 12m.",
    )


def _s5_heavy_relief_cargo() -> Scenario:
    """S5 – Bãi sông ngoài đê Chương Mỹ chở thùng nước & lương khô nặng (vertical_up = 4.0):
    Dãy kho vật tư 2T dài chắn ngang ngoài bãi lũ -> leo vượt mái tốn nhiều pin hơn bay vòng qua lạch nước."""
    b = [
        Building(1, 2, 11, 13, 1, "house", "Trạm đê"),
        Building(12, 15, 11, 19, 3, "building", "Kho vật tư 3T"),
        Building(6, 9, 7, 10, 2, "house"),
        Building(6, 9, 20, 23, 2, "house"),
        Building(12, 15, 2, 6, 4, "building"),
        Building(12, 15, 24, 27, 3, "tree", "Lũy tre bãi sông"),
        Building(18, 20, 12, 13, 1, "house"),
        Building(18, 20, 17, 18, 1, "house"),
        Building(21, 22, 8, 9, 6, "tower"),
        Building(22, 24, 21, 24, 2, "house"),
    ]
    w = World(NX, NY, NZ, b, water=_vn_flood_water("ngoai_de"),
              vertical_up=4.0, vertical_down=0.8)
    return Scenario(
        "S5", "Bãi ngoài đê chở hàng nặng (c_up = 4.0)",
        w, (2, 15, 1), (26, 15, 1),
        note="Chở thùng nước & lương khô nặng (c_up=4): Trước cải tiến leo vọt qua mái kho tốn nhiều pin; Sau cải tiến giữ tầng 1 lách qua lạch nước.",
    )


def _s6_blocked_mountain_powerline() -> Scenario:
    """S6 – Xóm vùng trũng bị cô lập kín bởi vách núi 6T, cao tầng & tuyến điện cao thế 220kV."""
    b = [
        # Sườn núi đá dốc 6T khóa chặt phía bắc & phía đông của bản
        Building(21, 29, 18, 22, 6, "hill", "Vách núi sạt lở 6T"),
        Building(28, 29, 11, 17, 6, "hill"),
        # Cụm nhà kiên cố 6T & hành lang lưới điện cao thế 220kV (NFZ 6T) khóa kín lối nam & tây
        Building(21, 28, 11, 11, 6, "building"),
        Building(21, 21, 12, 17, 6, "nofly", "Điện cao thế 220kV"),
        # Xóm làng & lũy tre phía ngoài
        Building(6, 9, 11, 14, 2, "house"),
        Building(7, 10, 17, 20, 3, "tree"),
        Building(13, 16, 8, 12, 3, "building"),
        Building(13, 16, 18, 21, 2, "house"),
        Building(17, 18, 14, 15, 6, "tower"),
        # Hộ dân bị kẹt bên trong vùng phong tỏa: G=(25, 15, 2)
        Building(24, 26, 14, 16, 1, "house", "Hộ dân bị kẹt (G)"),
    ]
    w = World(NX, NY, NZ, b, water=_vn_flood_water("le_thuy"))
    return Scenario(
        "S6", "Xóm kẹt giữa vách núi & điện 220kV (vô nghiệm)",
        w, (2, 15, 1), (25, 15, 2),
        expected_cost=None,
        note="Bị vách núi 6T và hành lang điện 220kV khép kín tới trần bay 18m; cả 2 thuật toán phát hiện vô nghiệm và giữ UAV an toàn ở đê.",
    )


# ====================================================================== SINH NGẪU NHIÊN ĐÚNG ĐỊA HÌNH VIỆT NAM (seed >= 1)
def _scatter_vn(rng: random.Random, buildings: list[Building], occ: set[tuple[int, int]],
                keep: list[tuple[int, int, int]], count: int,
                palette=(("house", 1, 2), ("house", 1, 2), ("tree", 2, 3), ("building", 2, 4)),
                x_range=(5, 24), y_range=(2, 27)) -> None:
    added, tries = 0, 0
    while added < count and tries < count * 60:
        tries += 1
        kind, h_lo, h_hi = rng.choice(palette)
        w = rng.randint(2, 4) if kind in ("house", "building") else 2
        d = rng.randint(2, 3)
        if x_range[1] - w + 1 < x_range[0] or y_range[1] - d + 1 < y_range[0]:
            break
        x0 = rng.randint(x_range[0], x_range[1] - w + 1)
        y0 = rng.randint(y_range[0], y_range[1] - d + 1)
        if _add_if_clear(buildings, occ, Building(x0, x0 + w - 1, y0, y0 + d - 1, rng.randint(h_lo, h_hi), kind), keep):
            added += 1


def _rand_s1(seed: int) -> Scenario:
    from .search import astar, dijkstra_reference
    for attempt in range(35):
        rng = random.Random(seed * 97 + attempt)
        sy = rng.randint(8, 21)
        gy = rng.randint(max(6, sy - 4), min(23, sy + 4))
        start: Cell = (2, sy, 1)
        gh = rng.choice((1, 2))
        goal: Cell = (rng.randint(25, 27), gy, gh + 1)

        buildings: list[Building] = []
        occ: set[tuple[int, int]] = set()
        keep = [(start[0], start[1], 1)]

        _add_if_clear(buildings, occ, Building(goal[0] - 1, goal[0] + 1, gy - 1, gy + 1, gh, "house"), keep)
        # Lũy tre đầu làng
        bx = rng.randint(5, 7)
        for seg_y in range(3, 25, 6):
            _add_if_clear(buildings, occ, Building(bx, bx + 1, seg_y, min(27, seg_y + 3), rng.randint(2, 3), "tree"), keep)
        # Dải nhà dân hai bên ngõ làng ngập + trạm BTS 6T
        lane_y = (sy + gy) // 2
        for x0 in range(9, 22, 5):
            _add_if_clear(buildings, occ, Building(x0, x0 + 3, max(2, lane_y - 4), max(3, lane_y - 2), rng.randint(1, 2), "house"), keep)
            _add_if_clear(buildings, occ, Building(x0, x0 + 3, min(25, lane_y + 2), min(27, lane_y + 4), rng.randint(1, 2), "house"), keep)
        _add_if_clear(buildings, occ, Building(rng.randint(14, 17), rng.randint(17, 18), lane_y, lane_y + 1, 6, "tower"), keep)
        _scatter_vn(rng, buildings, occ, keep, count=rng.randint(4, 7))

        wires = _wire_corridor(bx + 1, 23, lane_y - 1, lane_y + 1, z=1)
        w = World(NX, NY, NZ, buildings, water=_vn_flood_water("le_thuy", rng), risk_cells=wires)
        rb = astar(w, start, goal, improved=False)
        ra = astar(w, start, goal, improved=True)
        if rb.found and ra.found and dijkstra_reference(w, start, goal) is not None and rb.risk_hits > ra.risk_hits:
            return Scenario(
                f"S1#{seed}", f"Làng ven sông Lệ Thủy (biến thể #{seed})",
                w, start, goal, base_code="S1", seed=seed,
                note=f"Biến thể S1 #{seed}: Trước cải tiến dính {rb.risk_hits} ô dây điện z=1; Sau cải tiến vượt trên dây điện ({ra.risk_hits} ô rủi ro).",
            )
    return _s1_le_thuy_village()


def _rand_s2(seed: int) -> Scenario:
    from .search import astar, greedy
    for attempt in range(40):
        rng = random.Random(seed * 131 + attempt)
        flip = rng.choice((False, True))
        cy = rng.randint(12, 17)
        start: Cell = (2, cy, 1)
        gx, gy = rng.randint(25, 27), cy + rng.randint(-1, 1)
        goal: Cell = (gx, gy, 3)

        buildings: list[Building] = []
        occ: set[tuple[int, int]] = set()
        keep = [(2, cy, 1)]
        _add_if_clear(buildings, occ, Building(gx - 1, gx + 1, gy - 1, gy + 1, 2, "building"), keep)

        x_open, x_end, hw = rng.randint(6, 8), rng.randint(17, 20), rng.randint(3, 4)
        if not flip:
            ys, yn = max(4, cy - hw - 1), min(23, cy + hw + 1)
            ytop = min(26, yn + rng.randint(4, 6))
            _add_if_clear(buildings, occ, Building(x_open, x_end + 3, ys - 1, ys, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_open, x_end - 2, yn, yn + 1, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_end, x_end + 3, ys + 1, ytop, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_end + 4, x_end + 4, yn - 2, ytop - 1, 6, "tower"), keep)
        else:
            yn, ys = min(25, cy + hw + 1), max(6, cy - hw - 1)
            ybot = max(3, ys - rng.randint(4, 6))
            _add_if_clear(buildings, occ, Building(x_open, x_end + 3, yn, yn + 1, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_open, x_end - 2, ys - 1, ys, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_end, x_end + 3, ybot, yn - 1, 6, "building"), keep)
            _add_if_clear(buildings, occ, Building(x_end + 4, x_end + 4, ybot + 1, ys + 2, 6, "tower"), keep)

        _add_if_clear(buildings, occ, Building(x_open + 3, x_open + 6, cy - 1, cy + 1, 2, "house"), keep)
        _scatter_vn(rng, buildings, occ, keep, count=rng.randint(5, 8))
        wires = _wire_corridor(x_open + 1, x_end - 2, cy - 2, cy - 2, z=1)
        w = World(NX, NY, NZ, buildings, water=_vn_flood_water("urban", rng), risk_cells=wires)
        rg = greedy(w, start, goal, improved=False)
        ra = astar(w, start, goal, improved=False)
        if ra.found and rg.found and rg.meters_length >= ra.meters_length + 60.0:
            return Scenario(
                f"S2#{seed}", f"Phố nhà ống ngập sâu (biến thể #{seed})",
                w, start, goal, base_code="S2", seed=seed,
                note=f"Biến thể S2 #{seed}: Greedy sập bẫy hẻm nhà ống ({rg.meters_length:.0f}m) so với A* ({ra.meters_length:.0f}m).",
            )
    return _s2_urban_tube_alleys()


def _rand_s3(seed: int) -> Scenario:
    from .search import dijkstra_reference
    for attempt in range(35):
        rng = random.Random(seed * 157 + attempt)
        sy = rng.randint(6, 10)
        gy = rng.randint(18, 22)
        start: Cell = (2, sy, 1)
        goal: Cell = (26, gy, 2)

        buildings: list[Building] = []
        occ: set[tuple[int, int]] = set()
        keep = [(2, sy, 1)]
        # Hai sườn đồi bậc thang kẹp thung lũng
        _add_if_clear(buildings, occ, Building(4, 27, 27, 29, 6, "hill"), keep)
        _add_if_clear(buildings, occ, Building(5, 26, 25, 26, 4, "hill"), keep)
        _add_if_clear(buildings, occ, Building(5, 28, 0, 2, 6, "hill"), keep)
        _add_if_clear(buildings, occ, Building(6, 27, 3, 4, 4, "hill"), keep)

        _add_if_clear(buildings, occ, Building(25, 27, gy - 1, gy + 1, 1, "house"), keep)
        nx0, ny0 = rng.randint(10, 13), rng.randint(10, 13)
        nw, nd = rng.randint(6, 7), rng.randint(6, 7)
        _add_if_clear(buildings, occ, Building(nx0, nx0 + nw, ny0, ny0 + nd, 6, "nofly"), keep)
        _add_if_clear(buildings, occ, Building(nx0 - 2, nx0 + 4, ny0 + nd + 1, min(24, ny0 + nd + 3), 6, "building"), keep)
        _add_if_clear(buildings, occ, Building(nx0 + nw + 1, nx0 + nw + 4, max(5, ny0 - 2), ny0 + 3, 2, "house"), keep)
        _scatter_vn(rng, buildings, occ, keep, count=rng.randint(4, 6),
                    palette=(("tree", 2, 3), ("house", 1, 2), ("hill", 2, 3)), x_range=(5, 24), y_range=(5, 24))

        w = World(NX, NY, NZ, buildings, water=_vn_flood_water("valley", rng))
        if dijkstra_reference(w, start, goal) is not None:
            return Scenario(
                f"S3#{seed}", f"Thung lũng ngầm tràn & trực thăng (biến thể #{seed})",
                w, start, goal, base_code="S3", seed=seed,
                note=f"Biến thể S3 #{seed}: thung lũng kẹp giữa hai sườn núi dốc và vùng cấm bay trực thăng 18m.",
            )
    return _s3_mountain_spillway_valley()


def _rand_s4(seed: int) -> Scenario:
    from .search import astar
    for attempt in range(30):
        rng = random.Random(seed * 179 + attempt)
        sx, sy = rng.randint(1, 4), rng.randint(1, 5)
        gx, gy = rng.randint(24, 27), rng.randint(23, 26)
        start: Cell = (sx, sy, 1)
        goal: Cell = (gx, gy, 4)

        buildings: list[Building] = []
        occ: set[tuple[int, int]] = set()
        keep = [(sx, sy, 2)]
        _add_if_clear(buildings, occ, Building(gx - 1, min(28, gx + 2), gy - 1, min(28, gy + 2), 3, "building"), keep)
        _scatter_vn(rng, buildings, occ, keep, count=rng.randint(8, 12),
                    palette=(("house", 1, 1), ("house", 1, 2), ("tree", 1, 2)), x_range=(5, 23), y_range=(4, 23))
        wires = _wire_corridor(6, 15, 9, 10, z=1)
        w = World(NX, NY, NZ, buildings, water=_vn_flood_water("tan_hoa", rng), risk_cells=wires)
        rb = astar(w, start, goal, improved=False)
        ra = astar(w, start, goal, improved=True)
        if rb.found and ra.found and ra.expanded < rb.expanded * 0.2:
            return Scenario(
                f"S4#{seed}", f"Rốn lũ Tân Hóa → Trường học 3T (biến thể #{seed})",
                w, start, goal, base_code="S4", seed=seed,
                note=f"Biến thể S4 #{seed}: rốn lũ ngập mênh mông, A* Sau cải tiến giảm mạnh ô mở rộng & bay thẳng tới sân thượng 12m.",
            )
    return _s4_tan_hoa_flood_basin()


def _rand_s5(seed: int) -> Scenario:
    from .search import astar
    for attempt in range(40):
        rng = random.Random(seed * 199 + attempt)
        sy = rng.randint(10, 19)
        start: Cell = (2, sy, 1)
        goal: Cell = (rng.randint(25, 27), sy + rng.randint(-1, 1), 1)

        buildings: list[Building] = []
        occ: set[tuple[int, int]] = set()
        keep = [(2, sy, 1), (goal[0], goal[1], 1)]
        wx = rng.randint(11, 15)
        span_a, span_b = rng.randint(3, 4), rng.randint(4, 5)
        y0, y1 = (max(2, sy - span_a), min(27, sy + span_b)) if rng.choice((True, False)) else (max(2, sy - span_b), min(27, sy + span_a))
        _add_if_clear(buildings, occ, Building(wx, wx + 3, y0, y1, 3, "building"), keep)
        keep_corridor = keep + [(wx + 1, max(1, y0 - 2), 2), (wx + 1, min(28, y1 + 2), 2)]
        _scatter_vn(rng, buildings, occ, keep_corridor, count=rng.randint(6, 9),
                    palette=(("house", 1, 2), ("building", 3, 4), ("tree", 2, 3), ("tower", 6, 6)))

        w = World(NX, NY, NZ, buildings, water=_vn_flood_water("ngoai_de", rng),
                  vertical_up=4.0, vertical_down=0.8)
        rb = astar(w, start, goal, improved=False)
        ra = astar(w, start, goal, improved=True)
        if rb.found and ra.found and rb.energy_cost >= ra.energy_cost + 3.0:
            return Scenario(
                f"S5#{seed}", f"Bãi ngoài đê chở hàng nặng c_up=4 (biến thể #{seed})",
                w, start, goal, base_code="S5", seed=seed,
                note=f"Biến thể S5 #{seed}: Trước cải tiến leo mái tốn {rb.energy_cost:.1f} năng lượng; Sau cải tiến bay vòng tầng 1 chỉ tốn {ra.energy_cost:.1f}.",
            )
    return _s5_heavy_relief_cargo()


def _rand_s6(seed: int) -> Scenario:
    rng = random.Random(seed * 223)
    sy = rng.randint(8, 21)
    gx, gy = rng.randint(21, 25), rng.randint(8, 21)
    start: Cell = (2, sy, 1)
    goal: Cell = (gx, gy, 2)

    buildings: list[Building] = []
    occ: set[tuple[int, int]] = set()
    keep = [(2, sy, 1)]
    x0, x1, y0, y1 = gx - 3, gx + 3, gy - 3, gy + 3
    _add_if_clear(buildings, occ, Building(x0, x1, y1, min(29, y1 + 1), 6, "hill"), keep)
    _add_if_clear(buildings, occ, Building(x0, x1, y0, y0, 6, "building"), keep)
    _add_if_clear(buildings, occ, Building(x0, x0, y0 + 1, y1 - 1, 6, "nofly"), keep)
    _add_if_clear(buildings, occ, Building(x1, x1, y0 + 1, y1 - 1, 6, "hill"), keep)
    _add_if_clear(buildings, occ, Building(gx - 1, gx + 1, gy - 1, gy + 1, 1, "house"), keep)
    _scatter_vn(rng, buildings, occ, keep, count=rng.randint(6, 9), x_range=(5, x0 - 2), y_range=(2, 27))

    w = World(NX, NY, NZ, buildings, water=_vn_flood_water("le_thuy", rng))
    return Scenario(
        f"S6#{seed}", f"Xóm kẹt giữa vách núi & điện 220kV (biến thể #{seed})",
        w, start, goal, expected_cost=None, base_code="S6", seed=seed,
        note=f"Biến thể S6 #{seed}: khép kín tới trần bay 18m (tầng 6) bởi vách núi & hành lang điện 220kV.",
    )


SCENARIO_BUILDERS = {
    "S1": _s1_le_thuy_village,
    "S2": _s2_urban_tube_alleys,
    "S3": _s3_mountain_spillway_valley,
    "S4": _s4_tan_hoa_flood_basin,
    "S5": _s5_heavy_relief_cargo,
    "S6": _s6_blocked_mountain_powerline,
}

SCENARIO_RANDOMIZERS = {
    "S1": _rand_s1,
    "S2": _rand_s2,
    "S3": _rand_s3,
    "S4": _rand_s4,
    "S5": _rand_s5,
    "S6": _rand_s6,
}

SCENARIO_CODES = list(SCENARIO_BUILDERS.keys())


def build_scenario(code: str, seed: int = 0) -> Scenario:
    code = code.upper().split("#")[0]
    if code not in SCENARIO_BUILDERS:
        raise KeyError(f"Không có kịch bản {code}. Chọn một trong {SCENARIO_CODES}")
    sc = SCENARIO_BUILDERS[code]() if seed <= 0 else SCENARIO_RANDOMIZERS[code](seed)
    if seed <= 0 and sc.expected_cost is None and code != "S6":
        from .search import dijkstra_reference
        sc.expected_cost = dijkstra_reference(sc.world, sc.start, sc.goal)
    return sc


def all_scenarios() -> list[Scenario]:
    return [build_scenario(c, seed=0) for c in SCENARIO_CODES]


def export_all_scenarios_json(out_dir: Path | str = "scenarios_json") -> list[Path]:
    """Xuất toàn bộ 6 bản đồ chuẩn S1–S6 ra file JSON theo đúng schema Mục 4.4 của đặc tả."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for sc in all_scenarios():
        p = out / f"{sc.code}.json"
        sc.world.save_spec_json(p, sc.code, sc.name, sc.start, sc.goal)
        paths.append(p)
    return paths
