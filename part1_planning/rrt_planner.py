"""RRT planner helpers for part1_planning/main.py (Task 3).

說明：此模組集中 Task 3 需要的幾何量測、目標選擇、RRT 搜尋與 RDF 紀錄。
獨立成模組的原因是參數實驗腳本 (experiments/param_sweep.py) 必須重用「完全相同」
的規劃器；main.py 的 TODO 區塊只負責串接這些函式，不改動老師提供的 main() 架構。
"""
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyshacl
from rdflib import RDF, XSD, Graph, Literal, Namespace
from scipy.ndimage import label
from scipy.spatial import cKDTree

from scene import PROJECTION, load_map, pixel_to_world, semantic_color, world_to_pixel
from testcase import PersonalSpace, TestCase

HW2 = Namespace("http://taica.course/hw2/ontology#")
SH = Namespace("http://www.w3.org/ns/shacl#")

# 貼地且可被機器人直接駛過的類別：保留在地圖中作為語意目標，但不視為障礙物。
TRAVERSABLE_CLASSES = ("rug", "mat")
# 封閉牆面縫隙以估計室內範圍時使用的半徑 (m)。
INTERIOR_CLOSING_M = 0.5
# 「開闊空間」的 clearance 下限 (m)，用於偏向開闊區域的取樣。
OPEN_SPACE_CLEARANCE_M = 0.40
# 目標可達性檢查時依序使用的通道餘裕 (m)：θ+0.10 -> θ+0.05 -> θ
GOAL_ACCESS_MARGINS_M = (0.10, 0.05, 0.0)


# ---------------------------------------------------------------------------
# 參數
# ---------------------------------------------------------------------------
@dataclass
class PlannerParams:
    # 實作原理：RRT 主要可調參數。clearance 門檻 θ 不在這裡寫死，
    # 而是由 ontology/rules.ttl 讀出，使 Python 量測與 SHACL 判斷使用同一個 θ。
    # 預設值為 tc_01–tc_03 參數實驗選出的最佳組合 (見 experiments/best_params.json)
    step_size_m: float = 0.50          # RRT 每次延伸的最大距離
    goal_bias: float = 0.10            # 以目標點作為取樣點的機率
    max_iterations: int = 20000        # 最多取樣次數
    clearance_m: float = 0.20          # θ，由 rules.ttl 覆寫
    sample_spacing_m: float = 0.01     # 量測邊 clearance 時沿線取樣間距
    goal_object_max_m: float = 0.55    # 目標點距離目標物件點雲的最大距離
    goal_extra_clearance_m: float = 0.05   # 目標點額外保留的 clearance
    open_space_bias: float = 0.5       # 非目標取樣中，從開闊空間取樣的機率


def clearance_threshold_from_rules(rules_graph: Graph) -> float:
    # 實作原理：在 SHACL shapes graph 中找出 sh:path hw2:obstacleClearance 的
    # property shape，取出其 sh:minInclusive 作為 θ (唯一的門檻來源)。
    for prop in rules_graph.subjects(SH.path, HW2.obstacleClearance):
        value = rules_graph.value(prop, SH.minInclusive)
        if value is not None:
            return float(value)
    raise ValueError("rules.ttl does not set sh:minInclusive on hw2:obstacleClearance")


# ---------------------------------------------------------------------------
# 地圖與 clearance
# ---------------------------------------------------------------------------
class PlanningMap:
    """Obstacle points (world metres) from map.npz plus semantic lookup."""

    def __init__(self, map_path: str):
        # 實作原理：map.npz 只存像素座標與語意顏色；以像素中心換回世界座標，
        # 建立障礙點集合 O 的 KD-tree，即可精確計算任意點到 O 的最近距離。
        x_img, z_img, colors = load_map(map_path)
        self.x_img, self.z_img, self.colors = x_img, z_img, colors
        wx, wz = pixel_to_world(x_img + 0.5, z_img + 0.5, PROJECTION)
        self.points = np.stack([wx, wz], axis=1)

        traversable = np.zeros(len(colors), dtype=bool)
        for name in TRAVERSABLE_CLASSES:
            traversable |= np.all(colors == np.array(semantic_color(name)), axis=1)
        self.obstacles = self.points[~traversable]
        self.tree = cKDTree(self.obstacles)
        self.lo = self.points.min(axis=0)
        self.hi = self.points.max(axis=0)
        self.interior = self._interior_mask(INTERIOR_CLOSING_M)
        self.interior_cells = np.argwhere(self.interior)      # (iz, ix)
        # 每個格點中心的 clearance (用於目標選擇與偏向開闊空間的取樣)
        n = PROJECTION.size
        centers = (np.arange(n) + 0.5) * PROJECTION.resolution
        self.GX, self.GZ = np.meshgrid(PROJECTION.origin[0] + centers,
                                       PROJECTION.origin[1] + centers)
        self.grid_pts = np.stack([self.GX.ravel(), self.GZ.ravel()], axis=1)
        self.cell_clearance = self.point_clearance(self.grid_pts).reshape(n, n)
        self.open_cells = np.argwhere(self.interior &
                                      (self.cell_clearance >= OPEN_SPACE_CLEARANCE_M))

    def _interior_mask(self, closing_m: float) -> np.ndarray:
        # 實作原理：掃描出的牆面是稀疏點，牆上有縫隙，RRT 會從縫隙長到公寓外面。
        # 先把障礙格以半徑 closing_m 膨脹 (封住 < 2*closing_m 的縫)，從地圖邊界
        # flood fill 得到「室外」，再把室外膨脹回 closing_m；剩下的即為室內規劃範圍。
        from scipy.ndimage import binary_dilation
        n = PROJECTION.size
        occ = np.zeros((n, n), dtype=bool)
        ox, oz = world_to_pixel(self.obstacles[:, 0], self.obstacles[:, 1], PROJECTION)
        occ[np.clip(oz, 0, n - 1), np.clip(ox, 0, n - 1)] = True
        r = int(round(closing_m / PROJECTION.resolution))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = xx ** 2 + yy ** 2 <= r * r
        lab, _ = label(~binary_dilation(occ, structure=disk))
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        exterior = np.isin(lab, border[border != 0])
        return ~binary_dilation(exterior, structure=disk)

    def is_interior(self, p) -> bool:
        ix, iz = world_to_pixel(p[0], p[1], PROJECTION)
        n = PROJECTION.size
        return 0 <= ix < n and 0 <= iz < n and bool(self.interior[iz, ix])

    def sample_interior(self, rng, open_bias: float = 0.0) -> np.ndarray:
        # 實作原理：在室內格點中挑一格，再於格內均勻抖動。
        # 以機率 open_bias 只從「開闊空間」(clearance >= OPEN_SPACE_CLEARANCE_M) 取樣，
        # 讓樹節點傾向遠離牆面與家具；否則在整個室內均勻取樣，保留穿越窄道的能力。
        # 掃描地圖會低估部分障礙物 (例如中島懸空檯面、椅腳)，此偏向可降低實際碰撞風險。
        cells = self.interior_cells
        if len(self.open_cells) and rng.random() < open_bias:
            cells = self.open_cells
        iz, ix = cells[rng.randrange(len(cells))]
        return np.array([PROJECTION.origin[0] + (ix + rng.random()) * PROJECTION.resolution,
                         PROJECTION.origin[1] + (iz + rng.random()) * PROJECTION.resolution])

    def class_points(self, name: str, robust: bool = True) -> np.ndarray:
        """World points of one semantic category.

        語意標註有雜訊 (例如零星被標成 cooktop / refrigerator 的點分散在數公尺外)，
        若直接以所有點選目標，可能選到離真實物件很遠的位置。因此 robust 模式下：
        將該類別的點畫到格點上、稍微膨脹後做連通元件分析，只保留點數足夠多的群聚
        (>= 最大群聚的 25% 且 >= 15 點)，視為真正的物件實例。
        """
        from scipy.ndimage import binary_dilation
        mask = np.all(self.colors == np.array(semantic_color(name)), axis=1)
        pts = self.points[mask]
        if not robust or len(pts) == 0:
            return pts
        xs, zs = self.x_img[mask], self.z_img[mask]
        grid = np.zeros((PROJECTION.size, PROJECTION.size), dtype=bool)
        grid[zs, xs] = True
        lab, _ = label(binary_dilation(grid, iterations=2), structure=np.ones((3, 3)))
        ids = lab[zs, xs]
        counts = np.bincount(ids)
        good = (counts >= max(15, 0.25 * counts[1:].max()))
        good[0] = False
        return pts[good[ids]]

    def point_clearance(self, pts: np.ndarray) -> np.ndarray:
        dist, _ = self.tree.query(pts)
        return dist

    def edge_clearance(self, a, b, spacing: float) -> float:
        # 實作原理：obstacleClearance(e) = min_{p∈e, o∈O} ||p - o||。
        # 沿線段以 spacing 密集取樣，對每個取樣點查詢 KD-tree 最近障礙點距離，取最小值；
        # 取樣造成的誤差最多為 spacing/2，因此再扣除 spacing/2 讓量測值保守 (不高估)。
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / spacing)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts = a + t * (b - a)
        return max(0.0, float(self.point_clearance(pts).min()) - spacing / 2)


# ---------------------------------------------------------------------------
# 幾何：限制區域 (多邊形) 與個人空間 (蛋形)
# ---------------------------------------------------------------------------
def _orient(p, q, r) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _on_segment(p, q, r, eps=1e-12) -> bool:
    return (min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps and
            min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps)


def segments_intersect(p1, p2, q1, q2, eps=1e-12) -> bool:
    # 實作原理：標準方向 (orientation) 測試，含共線與端點接觸 (閉集合) 的情況。
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
       ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    if abs(d1) <= eps and _on_segment(q1, p1, q2): return True
    if abs(d2) <= eps and _on_segment(q1, p2, q2): return True
    if abs(d3) <= eps and _on_segment(p1, q1, p2): return True
    if abs(d4) <= eps and _on_segment(p1, q2, p2): return True
    return False


def point_in_polygon(p, polygon) -> bool:
    # 實作原理：射線法 (ray casting) 判斷內部；落在邊界上也算在內 (poly(z) 為閉集合)。
    n = len(polygon)
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        if abs(_orient(a, b, p)) <= 1e-12 and _on_segment(a, p, b):
            return True
    inside = False
    x, z = p
    for i in range(n):
        (x1, z1), (x2, z2) = polygon[i], polygon[(i + 1) % n]
        if (z1 > z) != (z2 > z):
            x_cross = x1 + (z - z1) * (x2 - x1) / (z2 - z1)
            if x < x_cross:
                inside = not inside
    return inside


def points_in_polygon(pts: np.ndarray, polygon) -> np.ndarray:
    # 實作原理：point_in_polygon 的向量化版本 (射線法)，供目標選擇時一次判斷所有格點。
    # 只依賴 numpy，避免使用未在 pixi.toml 宣告、且各平台版本不同的 matplotlib。
    x, z = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    on_edge = np.zeros(len(pts), dtype=bool)
    n = len(polygon)
    for i in range(n):
        (x1, z1), (x2, z2) = polygon[i], polygon[(i + 1) % n]
        cross = (x2 - x1) * (z - z1) - (z2 - z1) * (x - x1)
        on_edge |= ((np.abs(cross) <= 1e-12) &
                    (np.minimum(x1, x2) - 1e-12 <= x) & (x <= np.maximum(x1, x2) + 1e-12) &
                    (np.minimum(z1, z2) - 1e-12 <= z) & (z <= np.maximum(z1, z2) + 1e-12))
        if z1 != z2:
            straddle = (z1 > z) != (z2 > z)
            x_cross = x1 + (z - z1) * (x2 - x1) / (z2 - z1)
            inside ^= straddle & (x < x_cross)
    return inside | on_edge


def segment_enters_polygon(a, b, polygon) -> bool:
    # 實作原理：e ∩ poly(z) ≠ ∅ 等價於「任一端點在多邊形內」或「線段與任一邊相交」。
    if point_in_polygon(a, polygon) or point_in_polygon(b, polygon):
        return True
    n = len(polygon)
    return any(segments_intersect(a, b, polygon[i], polygon[(i + 1) % n])
               for i in range(n))


def point_in_personal_space(p, person: PersonalSpace) -> bool:
    phi = math.radians(person.phi)
    dx, dz = p[0] - person.position[0], p[1] - person.position[1]
    alpha = dx * math.cos(phi) + dz * math.sin(phi)
    beta = -dx * math.sin(phi) + dz * math.cos(phi)
    rho = person.f if alpha >= 0 else person.b
    return (alpha / rho) ** 2 + (beta / person.s) ** 2 <= 1.0


def segment_enters_personal_space(a, b, person: PersonalSpace) -> bool:
    # 實作原理：將線段轉到人的座標系 (α 為面向方向、β 為側向)，α、β 皆為 t 的線性函數。
    # 以 α = 0 把線段切成前、後兩段，各段 ρ 固定 (f 或 b)，
    # g(t) = (α/ρ)^2 + (β/s)^2 是 t 的二次函數，在區間內解析求最小值；最小值 <= 1 即進入。
    phi = math.radians(person.phi)
    c, s_ = math.cos(phi), math.sin(phi)
    ax, az = a[0] - person.position[0], a[1] - person.position[1]
    bx, bz = b[0] - person.position[0], b[1] - person.position[1]
    a0, a1 = ax * c + az * s_, (bx - ax) * c + (bz - az) * s_          # α(t) = a0 + a1 t
    b0, b1 = -ax * s_ + az * c, -(bx - ax) * s_ + (bz - az) * c        # β(t) = b0 + b1 t

    cuts = [0.0, 1.0]
    if abs(a1) > 1e-15:
        t0 = -a0 / a1
        if 0.0 < t0 < 1.0:
            cuts.insert(1, t0)
    for lo, hi in zip(cuts, cuts[1:]):
        mid = 0.5 * (lo + hi)
        rho = person.f if a0 + a1 * mid >= 0 else person.b
        # g(t) = A t^2 + B t + C
        A = (a1 / rho) ** 2 + (b1 / person.s) ** 2
        B = 2 * (a0 * a1 / rho ** 2 + b0 * b1 / person.s ** 2)
        C = (a0 / rho) ** 2 + (b0 / person.s) ** 2
        candidates = [lo, hi]
        if A > 1e-15:
            candidates.append(min(max(-B / (2 * A), lo), hi))
        if min(A * t * t + B * t + C for t in candidates) <= 1.0 + 1e-12:
            return True
    return False


# ---------------------------------------------------------------------------
# 目標選擇
# ---------------------------------------------------------------------------
def select_goal(pmap: PlanningMap, case: TestCase, params: PlannerParams
                ) -> Tuple[Tuple[float, float], Dict]:
    # 實作原理：
    # 1. 取地圖中目標類別的點雲 (語意顏色)，在其周圍 goal_object_max_m 內的格點中，
    #    找 clearance >= θ + 額外餘裕、且不在任何個人空間內的候選位置。
    # 2. 以格點連通性 (clearance >= θ、避開個人空間與「不含該候選點」的限制區域)
    #    確認候選點與起點相連，避免選到被牆隔開的物件。
    # 3. 在可達候選中，選擇最靠近目標物件者 (次要考量：離起點較近)。
    obj = pmap.class_points(case.goal_object)
    if len(obj) == 0:
        raise ValueError(f"no '{case.goal_object}' points in the map")

    res = PROJECTION.resolution
    n = PROJECTION.size
    GX, GZ, grid_pts = pmap.GX, pmap.GZ, pmap.grid_pts      # [z, x]
    clear = pmap.cell_clearance
    obj_dist = cKDTree(obj).query(grid_pts)[0].reshape(n, n)

    # 以向量化方式計算格點是否落在個人空間 / 限制區域內 (僅用於目標選擇與連通性估計)
    in_person = np.zeros((n, n), dtype=bool)
    for person in case.people:
        phi = math.radians(person.phi)
        dx, dz = GX - person.position[0], GZ - person.position[1]
        alpha = dx * math.cos(phi) + dz * math.sin(phi)
        beta = -dx * math.sin(phi) + dz * math.cos(phi)
        rho = np.where(alpha >= 0, person.f, person.b)
        in_person |= (alpha / rho) ** 2 + (beta / person.s) ** 2 <= 1.0
    zone_masks = {z.id: points_in_polygon(grid_pts, z.polygon).reshape(n, n)
                  for z in case.restricted_zones}

    free = clear >= params.clearance_m
    candidate = (free & pmap.interior & (clear >= params.clearance_m + params.goal_extra_clearance_m)
                 & ~in_person & (obj_dist <= params.goal_object_max_m))
    if not candidate.any():
        raise ValueError("no free goal position near the goal object")

    start = np.array(case.start_world)
    score = obj_dist + 0.02 * np.hypot(GX - start[0], GZ - start[1])
    order = np.argsort(np.where(candidate, score, np.inf), axis=None)
    sx = int((start[0] - PROJECTION.origin[0]) / res)
    sz = int((start[1] - PROJECTION.origin[1]) / res)

    # 連通性先以較寬的通道 (θ + margin) 檢查，優先選擇「容易到達」的目標；
    # 找不到才逐步放寬到 θ。這可避免目標落在只能經由極窄縫隙進入的角落。
    for margin in GOAL_ACCESS_MARGINS_M:
        passable = clear >= params.clearance_m + margin
        labels_cache = {}
        for flat in order[:int(candidate.sum())]:
            iz, ix = divmod(int(flat), n)
            goal = (float(GX[iz, ix]), float(GZ[iz, ix]))
            allowed_zones = tuple(sorted(zid for zid, m in zone_masks.items() if m[iz, ix]))
            if allowed_zones not in labels_cache:
                blocked = ~passable | in_person | ~pmap.interior
                for zid, m in zone_masks.items():
                    if zid not in allowed_zones:
                        blocked |= m
                blocked[iz, ix] = False
                labels_cache[allowed_zones] = label(~blocked, structure=np.ones((3, 3)))[0]
            lab = labels_cache[allowed_zones]
            # 起點附近 (半徑 3 格) 任一可通行格與候選點同一連通區即視為可達
            near = lab[max(sz - 3, 0):sz + 4, max(sx - 3, 0):sx + 4]
            # 候選點本身可能 clearance 小於 θ+margin，因此看它 3x3 鄰域的連通標籤
            around = lab[max(iz - 1, 0):iz + 2, max(ix - 1, 0):ix + 2]
            labels_here = set(around[around > 0].tolist())
            if labels_here & set(near[near > 0].tolist()):
                return goal, {"goal_object_dist_m": float(obj_dist[iz, ix]),
                              "goal_clearance_m": float(clear[iz, ix]),
                              "goal_access_margin_m": margin}
    # 若格點連通性找不到可達候選 (估計可能過於保守)，仍回傳最佳候選並交由 RRT 嘗試，
    # 確保仍會產生並寫出搜尋紀錄。
    iz, ix = divmod(int(order[0]), n)
    return (float(GX[iz, ix]), float(GZ[iz, ix])), {
        "goal_object_dist_m": float(obj_dist[iz, ix]),
        "goal_clearance_m": float(clear[iz, ix]), "goal_unverified": True}


# ---------------------------------------------------------------------------
# RDF 紀錄
# ---------------------------------------------------------------------------
def _dbl(value: float) -> Literal:
    return Literal(float(value), datatype=XSD.double)


@dataclass
class Candidate:
    edge_id: int
    start: int
    end: int
    clearance: float
    zones: List[str]
    people: List[str]
    accepted: bool


@dataclass
class PlanResult:
    nodes: List[Tuple[float, float]] = field(default_factory=list)
    candidates: List[Candidate] = field(default_factory=list)
    root: int = 0
    goal: int = 1
    path_edges: List[int] = field(default_factory=list)
    zone_contains_goal: Dict[str, bool] = field(default_factory=dict)
    stats: Dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.path_edges)


def candidate_graph(cand: Candidate, contains_goal: Dict[str, bool]) -> Graph:
    # 實作原理：每個候選邊只建一個小型 data graph 交給 SHACL：
    # 邊本身 (型別、clearance、進入的區域/個人空間) + 它所引用的區域 (含 containsGoal)
    # 與個人空間的型別，足以讓 FeasibleEdgeShape 判斷 F1–F3。
    g = Graph()
    e = HW2[f"edge_{cand.edge_id}"]
    g.add((e, RDF.type, HW2.Edge))
    g.add((e, HW2.obstacleClearance, _dbl(cand.clearance)))
    for zid in cand.zones:
        g.add((e, HW2.entersRestrictedZone, HW2[zid]))
        g.add((HW2[zid], RDF.type, HW2.RestrictedZone))
        g.add((HW2[zid], HW2.containsGoal, Literal(contains_goal[zid])))
    for pid in cand.people:
        g.add((e, HW2.entersPersonalSpace, HW2[pid]))
        g.add((HW2[pid], RDF.type, HW2.PersonalSpace))
    return g


def shacl_accepts(cand: Candidate, contains_goal, rules_graph: Graph) -> bool:
    conforms, _, _ = pyshacl.validate(candidate_graph(cand, contains_goal),
                                      shacl_graph=rules_graph, inference="none")
    return bool(conforms)


def build_record(case: TestCase, result: PlanResult) -> Graph:
    # 實作原理：依 schema.ttl 詞彙輸出完整搜尋紀錄：
    # PlanningRun (goalObject/root/goal)、所有節點 (worldX/worldZ 為 xsd:double)、
    # 所有候選邊 (hw2:Edge)，被接受者加上 hw2:RRTTreeEdge，最終路徑再加 hw2:PathEdge；
    # 每個限制區域恰有一個 containsGoal，每個人宣告為 hw2:PersonalSpace，IRI 名稱等於 id。
    g = Graph()
    g.bind("hw2", HW2)
    g.bind("xsd", XSD)
    run = HW2[f"run_{case.id}"]
    g.add((run, RDF.type, HW2.PlanningRun))
    g.add((run, HW2.goalObject, Literal(case.goal_object, datatype=XSD.string)))
    g.add((run, HW2.hasRootNode, HW2[f"node_{result.root}"]))
    g.add((run, HW2.hasGoalNode, HW2[f"node_{result.goal}"]))

    for i, (x, z) in enumerate(result.nodes):
        node = HW2[f"node_{i}"]
        g.add((node, RDF.type, HW2.Node))
        g.add((node, HW2.worldX, _dbl(x)))
        g.add((node, HW2.worldZ, _dbl(z)))

    path = set(result.path_edges)
    for cand in result.candidates:
        e = HW2[f"edge_{cand.edge_id}"]
        g.add((e, RDF.type, HW2.Edge))
        if cand.accepted:
            g.add((e, RDF.type, HW2.RRTTreeEdge))
        if cand.edge_id in path:
            g.add((e, RDF.type, HW2.PathEdge))
        g.add((e, HW2.hasStartNode, HW2[f"node_{cand.start}"]))
        g.add((e, HW2.hasEndNode, HW2[f"node_{cand.end}"]))
        g.add((e, HW2.obstacleClearance, _dbl(cand.clearance)))
        for zid in cand.zones:
            g.add((e, HW2.entersRestrictedZone, HW2[zid]))
        for pid in cand.people:
            g.add((e, HW2.entersPersonalSpace, HW2[pid]))

    for zone in case.restricted_zones:
        g.add((HW2[zone.id], RDF.type, HW2.RestrictedZone))
        g.add((HW2[zone.id], HW2.containsGoal,
               Literal(result.zone_contains_goal[zone.id])))
    for person in case.people:
        g.add((HW2[person.id], RDF.type, HW2.PersonalSpace))
    return g


# ---------------------------------------------------------------------------
# RRT
# ---------------------------------------------------------------------------
def measure_edge(pmap: PlanningMap, case: TestCase, a, b, params: PlannerParams):
    # 實作原理：依第 2 節定義量測候選邊的三項性質 (clearance、進入的限制區域、進入的個人空間)。
    clearance = pmap.edge_clearance(a, b, params.sample_spacing_m)
    zones = [z.id for z in case.restricted_zones if segment_enters_polygon(a, b, z.polygon)]
    people = [p.id for p in case.people if segment_enters_personal_space(a, b, p)]
    return clearance, zones, people


def plan_rrt(pmap: PlanningMap, case: TestCase, rng, rules_graph: Graph,
             params: PlannerParams) -> PlanResult:
    # 實作原理 (RRT)：
    #   tree <- {start}；每次迭代以機率 goal_bias 取目標點、否則在室內區域取樣
    #   (以機率 open_space_bias 偏向開闊空間)，所有隨機選擇皆來自 rng；
    #   找樹上最近節點，往取樣點延伸至多 step_size 產生候選邊；
    #   量測 -> 寫成 RDF -> SHACL 驗證；通過才加入樹 (RRTTreeEdge)。
    #   每個新節點若距目標 <= step_size，再嘗試一條直連目標的候選邊；成功即回溯得到路徑。
    #   所有候選 (含被拒絕者) 與其端點節點都保留在紀錄中。
    t0 = time.perf_counter()
    result = PlanResult()
    start = tuple(case.start_world)
    goal, goal_info = select_goal(pmap, case, params)
    result.nodes = [start, goal]
    result.root, result.goal = 0, 1
    result.zone_contains_goal = {z.id: point_in_polygon(goal, z.polygon)
                                 for z in case.restricted_zones}

    tree_ids = [0]                       # 已在樹上的節點
    tree_xy = [np.array(start)]
    parent_edge: Dict[int, Candidate] = {}
    goal_xy = np.array(goal)
    reached = False

    def propose(from_id: int, to_xy, to_id: Optional[int] = None) -> Candidate:
        a = result.nodes[from_id]
        if to_id is None:
            result.nodes.append((float(to_xy[0]), float(to_xy[1])))
            to_id = len(result.nodes) - 1
        b = result.nodes[to_id]
        clearance, zones, people = measure_edge(pmap, case, a, b, params)
        cand = Candidate(len(result.candidates), from_id, to_id, clearance,
                         zones, people, False)
        cand.accepted = shacl_accepts(cand, result.zone_contains_goal, rules_graph)
        result.candidates.append(cand)
        if cand.accepted:
            tree_ids.append(to_id)
            tree_xy.append(np.array(b))
            parent_edge[to_id] = cand
        return cand

    iterations = 0
    for iterations in range(1, params.max_iterations + 1):
        if rng.random() < params.goal_bias:
            sample = goal_xy
        else:
            sample = pmap.sample_interior(rng, params.open_space_bias)
        dists = np.linalg.norm(np.asarray(tree_xy) - sample, axis=1)
        k = int(np.argmin(dists))
        if dists[k] < 1e-6:
            continue
        near_id = tree_ids[k]
        near_xy = tree_xy[k]
        step = min(params.step_size_m, dists[k])
        new_xy = near_xy + (sample - near_xy) * (step / dists[k])

        # 延伸點落在室外 (穿過牆縫) 時直接放棄此次取樣，不產生候選邊
        if not pmap.is_interior(new_xy):
            continue

        # 延伸點恰為目標點時，候選邊直接連到目標節點
        if np.linalg.norm(new_xy - goal_xy) < 1e-9:
            cand = propose(near_id, None, result.goal)
            if cand.accepted:
                reached = True
                break
            continue

        cand = propose(near_id, new_xy)
        if cand.accepted and np.linalg.norm(new_xy - goal_xy) <= params.step_size_m:
            if propose(cand.end, None, result.goal).accepted:
                reached = True
                break

    if reached:
        node, path = result.goal, []
        while node != result.root:
            edge = parent_edge[node]
            path.append(edge.edge_id)
            node = edge.start
        result.path_edges = path[::-1]

    path_len = 0.0
    for eid in result.path_edges:
        c = result.candidates[eid]
        path_len += math.dist(result.nodes[c.start], result.nodes[c.end])
    result.stats = {
        "success": reached,
        "iterations": iterations,
        "candidates": len(result.candidates),
        "accepted": sum(c.accepted for c in result.candidates),
        "rejected": sum(not c.accepted for c in result.candidates),
        "path_edges": len(result.path_edges),
        "path_length_m": path_len,
        "min_path_clearance_m": min((result.candidates[e].clearance
                                     for e in result.path_edges), default=float("nan")),
        "planning_time_s": time.perf_counter() - t0,
        "goal_world": goal,
        **goal_info,
    }
    return result
