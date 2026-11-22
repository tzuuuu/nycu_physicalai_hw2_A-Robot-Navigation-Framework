"""Shared evaluation harness for parameter experiments.

實作原理：對一組參數 (step size、goal bias、clearance θ…) 與一組 (case, seed)，
1. 以與 main.py 完全相同的規劃器 (rrt_planner) 規劃並輸出 record.ttl；
2. 用老師提供的 verifier 模組檢查：結構 (structure.ttl + path chain)、
   SHACL 一致性 (被 rules 拒絕的邊不在樹中)、Habitat 實際行駛碰撞數與到達目標距離；
3. 以「與規劃器不同的方法」(沿邊 1 cm 密集取樣點做 point-in-polygon / 蛋形測試)
   獨立重算樹邊是否進入不允許的限制區域或個人空間，模擬 grader-only 的第 3、4 項。
θ 透過產生暫存 rules.ttl (替換 sh:minInclusive) 傳入，與正式流程一樣由 SHACL 判斷。
"""
import math
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "part1_planning"),
                os.path.join(ROOT, "part2_verification")]
os.chdir(ROOT)

import numpy as np                                     # noqa: E402
from rdflib import Graph                               # noqa: E402

import paths                                           # noqa: E402
import rrt_planner                                     # noqa: E402
import record_reader                                   # noqa: E402
import navigator                                       # noqa: E402
from testcase import select_cases                      # noqa: E402

TMP = os.path.join(ROOT, "experiments", "tmp")
_PMAP = None
_STRUCTURE = None


def planning_map():
    global _PMAP
    if _PMAP is None:
        _PMAP = rrt_planner.PlanningMap(os.path.join(paths.PART1_OUTPUT, paths.MAP_NAME))
    return _PMAP


def rules_with_threshold(theta: float) -> str:
    """Write a copy of ontology/rules.ttl whose F1 bound is theta; return its path."""
    text = open(paths.ONTOLOGY_RULES).read()
    text, count = re.subn(r'sh:minInclusive\s+"[^"]*"\^\^xsd:double',
                          f'sh:minInclusive "{theta:.3f}"^^xsd:double', text)
    assert count == 1, "expected exactly one sh:minInclusive in rules.ttl"
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f"rules_theta_{theta:.3f}.ttl")
    with open(path, "w") as handle:
        handle.write(text)
    return path


def _dense_violations(record, case):
    """Independent re-check of kept edges by dense point sampling (1 cm)."""
    zones = {z.id: z for z in case.restricted_zones}
    people = {p.id: p for p in case.people}
    goal = record_reader.goal_world(record)
    allowed = {zid for zid, z in zones.items()
               if rrt_planner.point_in_polygon(goal, z.polygon)}
    zone_bad = person_bad = claim_mismatch = 0
    for edge in record_reader.typed(record, record_reader.HW2.RRTTreeEdge):
        a, b = record_reader.edge_world(record, edge)
        n = max(2, int(math.dist(a, b) / 0.01) + 1)
        pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
               for t in np.linspace(0, 1, n)]
        entered_z = {zid for zid, z in zones.items()
                     if any(rrt_planner.point_in_polygon(p, z.polygon) for p in pts)}
        entered_p = {pid for pid, p in people.items()
                     if any(rrt_planner.point_in_personal_space(q, p) for q in pts)}
        zone_bad += bool(entered_z - allowed)
        person_bad += bool(entered_p)
        claimed_z = record_reader.edge_claims(record, edge, record_reader.HW2.entersRestrictedZone)
        claimed_p = record_reader.edge_claims(record, edge, record_reader.HW2.entersPersonalSpace)
        # 密集取樣可能漏掉僅擦過角落的情況，因此只檢查「取樣有發現但紀錄沒宣告」
        claim_mismatch += bool(entered_z - claimed_z) + bool(entered_p - claimed_p)
    contains_ok = all(dict(record_reader.region_claims(record)).get(zid) == (zid in allowed)
                      for zid in zones)
    return zone_bad, person_bad, claim_mismatch, contains_ok


def evaluate(case_id: str, seed: int, params: rrt_planner.PlannerParams,
             rules_path: str, drive: bool = True, record_path: str = None) -> dict:
    global _STRUCTURE
    case = select_cases(paths.TESTCASES, case_id)[0]
    rules = Graph().parse(rules_path, format="turtle")
    params.clearance_m = rrt_planner.clearance_threshold_from_rules(rules)
    rng = random.Random(f"{seed}:{case.id}")          # 與 main.py 相同的種子規則
    row = {"case": case_id, "seed": seed, "step_size_m": params.step_size_m,
           "goal_bias": params.goal_bias, "clearance_m": params.clearance_m,
           "open_space_bias": params.open_space_bias,
           "max_iterations": params.max_iterations}
    try:
        result = rrt_planner.plan_rrt(planning_map(), case, rng, rules, params)
    except ValueError as problem:
        row.update(success=False, error=str(problem))
        return row
    record = rrt_planner.build_record(case, result)
    if record_path:
        os.makedirs(os.path.dirname(record_path), exist_ok=True)
        record.serialize(record_path, format="turtle")
    stats = dict(result.stats)
    stats.pop("goal_world", None)
    row.update(stats)

    # verifier item 1 (structure) and item 2 (consistency with the rules)
    if _STRUCTURE is None:
        _STRUCTURE = record_reader.load_structure()
    struct_ok = not record_reader.violations(record, _STRUCTURE)
    chain, _why = record_reader.path_chain(record)
    declared = record_reader.load_rules(rules_path)
    tree = record_reader.typed(record, record_reader.HW2.RRTTreeEdge)
    rules_ok = not (record_reader.rejected_edges(record, declared) & tree)
    zone_bad, person_bad, mismatch, contains_ok = _dense_violations(record, case)
    row.update(structure_ok=bool(struct_ok and chain), rules_ok=rules_ok,
               zone_violations=zone_bad, person_violations=person_bad,
               claim_mismatches=mismatch, contains_goal_ok=contains_ok)

    if drive and chain:
        t0 = time.perf_counter()
        d = navigator.drive_path(record_reader.world_path(record, chain),
                                 case.goal_object, draw_every=0)
        row.update(collisions=d.collisions, goal_distance_m=d.distance_m,
                   arrived=d.arrived, drive_time_s=time.perf_counter() - t0)
    row["all_pass"] = bool(row.get("structure_ok") and rules_ok and zone_bad == 0 and
                           person_bad == 0 and mismatch == 0 and contains_ok and
                           row.get("collisions", 1) == 0 and row.get("arrived", False))
    return row
