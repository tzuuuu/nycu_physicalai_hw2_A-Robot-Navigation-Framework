"""Independent check of grader-only items 3 (restricted zones) and 4 (personal space).

實作原理：part2 verifier 不檢查第 3、4 項，因此這裡讀取 part1_output/<case>/record.ttl，
以「與規劃器不同的方法」重新計算：
- 沿每條樹邊以 1 cm 間距密集取樣，對每個取樣點做 point-in-polygon 與蛋形不等式；
- 確認被樹接受的邊沒有進入「不含目標」的限制區域、也沒有進入任何個人空間；
- 確認取樣找到的區域/個人空間都已記錄在邊的 entersRestrictedZone / entersPersonalSpace；
- 確認每個限制區域的 containsGoal 與目標節點的實際位置一致，且 id 命名正確。
另外也對「所有候選邊」(含被拒絕者) 檢查記錄是否完整，因為規範要求被拒絕的邊也要正確記錄。
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness                     # noqa: E402  (sets sys.path and cwd)
import numpy as np                 # noqa: E402
import paths                       # noqa: E402
import record_reader               # noqa: E402
import rrt_planner                 # noqa: E402
from testcase import select_cases  # noqa: E402

HW2 = record_reader.HW2


def check_case(case, part1_output=paths.PART1_OUTPUT):
    record = record_reader.load_record(case.id, part1_output)
    zones = {z.id: z for z in case.restricted_zones}
    people = {p.id: p for p in case.people}
    goal = record_reader.goal_world(record)
    allowed = {zid for zid, z in zones.items() if rrt_planner.point_in_polygon(goal, z.polygon)}
    tree = record_reader.typed(record, HW2.RRTTreeEdge)
    out = {"case": case.id, "edges": 0, "tree_edges": len(tree), "tree_zone_violations": 0,
           "tree_person_violations": 0, "missing_zone_claims": 0,
           "missing_person_claims": 0, "extra_claims": 0}
    for edge in record_reader.typed(record, HW2.Edge):
        out["edges"] += 1
        a, b = record_reader.edge_world(record, edge)
        n = max(2, int(math.dist(a, b) / 0.01) + 1)
        pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]
        hit_z = {zid for zid, z in zones.items()
                 if any(rrt_planner.point_in_polygon(p, z.polygon) for p in pts)}
        hit_p = {pid for pid, p in people.items()
                 if any(rrt_planner.point_in_personal_space(q, p) for q in pts)}
        claim_z = record_reader.edge_claims(record, edge, HW2.entersRestrictedZone)
        claim_p = record_reader.edge_claims(record, edge, HW2.entersPersonalSpace)
        out["missing_zone_claims"] += len(hit_z - claim_z)
        out["missing_person_claims"] += len(hit_p - claim_p)
        # 解析法可偵測到取樣漏掉的「擦邊」交集；這裡只統計，非錯誤
        out["extra_claims"] += len(claim_z - hit_z) + len(claim_p - hit_p)
        if edge in tree:
            out["tree_zone_violations"] += bool(hit_z - allowed)
            out["tree_person_violations"] += bool(hit_p)
    claims = dict(record_reader.region_claims(record))
    out["contains_goal_ok"] = all(claims.get(zid) == (zid in allowed) for zid in zones)
    out["names_ok"] = (record_reader.named(record, HW2.RestrictedZone) == set(zones) and
                       record_reader.named(record, HW2.PersonalSpace) == set(people))
    out["pass"] = (out["tree_zone_violations"] == 0 and out["tree_person_violations"] == 0 and
                   out["missing_zone_claims"] == 0 and out["missing_person_claims"] == 0 and
                   out["contains_goal_ok"] and out["names_ok"])
    return out


def main():
    rows = [check_case(case) for case in select_cases(paths.TESTCASES)]
    keys = list(rows[0].keys())
    lines = ["  ".join(f"{k:>10}" for k in keys)]
    lines += ["  ".join(f"{str(r[k]):>10}" for k in keys) for r in rows]
    lines.append(f"{sum(r['pass'] for r in rows)} of {len(rows)} cases pass the independent "
                 f"restricted-zone / personal-space check.")
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    main()
