import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
from testcase import select_cases


def main():
    parser = argparse.ArgumentParser(
        description="Plan each test case under the rules, and record every "
                    "candidate the search considered.")
    parser.add_argument("--case", default=None,
                        help="Test case id to plan (default: every case).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seeds each case's sampler, so a run can be repeated "
                             "(default: 0).")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder holding {paths.MAP_NAME}, and where each case's "
                             f"{paths.RECORD_NAME} is written "
                             f"(default: {paths.PART1_OUTPUT}).")
    args = parser.parse_args()

    map_path = os.path.join(args.part1_output, paths.MAP_NAME)
    if not os.path.exists(map_path):
        print(f"{map_path} not found -- run process-map first.")
        sys.exit(1)

    for case in select_cases(paths.TESTCASES, args.case):
        # Seeded per case, so planning one case alone repeats the batch exactly.
        rng = random.Random(f"{args.seed}:{case.id}")
        os.makedirs(os.path.join(args.part1_output, case.id), exist_ok=True)
        record_path = os.path.join(args.part1_output, case.id, paths.RECORD_NAME)
        if os.path.exists(record_path):
            os.remove(record_path)          
        # TODO 
        # START
        # Load the map and plan the path using RRT and write its record to record_path.
        # Draw every random choice from `rng` so the run reproduces.
        # Write the record even when the search finds no path.
        #
        # ---------------------------------- Hints ----------------------------------
        # For every candidate edge, record in the RDF graph:
        #   - minimum obstacle clearance (metres)   -> hw2:obstacleClearance
        #   - each restricted zone it enters        -> hw2:entersRestrictedZone
        #   - each personal space it enters         -> hw2:entersPersonalSpace
        #   - for every restricted zone, whether it contains the goal
        #                                           -> hw2:containsGoal
        # Then check the candidate against your ontology/rules.ttl with SHACL:
        #   - pyshacl.validate(data_graph, shacl_graph=rules_graph)
        #   - validate a small graph (the edge plus the zones it refers to), not the
        #     whole record
        #   - SHACL constraints such as sh:datatype are sensitive to the datatype of a
        #     literal. In Turtle, an unquoted 0.25 denotes an xsd:decimal, whereas
        #     "0.25"^^xsd:double denotes an xsd:double.

        # 實作原理：
        # 1. 讀入 map.npz 建立障礙點 KD-tree，並讀入 ontology/rules.ttl；
        #    clearance 門檻 θ 直接從 rules.ttl 的 sh:minInclusive 取得，確保與 SHACL 一致。
        # 2. 依目標類別的語意點雲選出附近、可達且 clearance 足夠的自由點作為目標節點。
        # 3. 以 rng 驅動 RRT：取樣 (含 goal bias) -> 最近節點 -> 依 step size 延伸 ->
        #    量測 clearance / 限制區域 / 個人空間 -> 寫成小 RDF 圖 -> pyshacl 驗證 ->
        #    通過才加入樹；所有候選邊 (含被拒絕者) 都保留。
        # 4. 到達目標後回溯父節點得到路徑 (PathEdge)，輸出完整 record.ttl；
        #    找不到路徑時仍寫出已產生的搜尋紀錄，不偽造路徑。
        #    (詳細實作見 part1_planning/rrt_planner.py，該模組可被參數實驗重用。)
        from rdflib import Graph as _Graph
        import rrt_planner

        if "_pmap" not in locals():
            _pmap = rrt_planner.PlanningMap(map_path)
            _rules = _Graph().parse(paths.ONTOLOGY_RULES, format="turtle")
            _params = rrt_planner.PlannerParams(
                clearance_m=rrt_planner.clearance_threshold_from_rules(_rules))
        try:
            _result = rrt_planner.plan_rrt(_pmap, case, rng, _rules, _params)
        except ValueError as problem:
            print(f"{case.id}: planning could not start: {problem}")
        else:
            rrt_planner.build_record(case, _result).serialize(record_path, format="turtle")
            _s = _result.stats
            print(f"{case.id}: success={_s['success']} iterations={_s['iterations']} "
                  f"candidates={_s['candidates']} accepted={_s['accepted']} "
                  f"path={_s['path_length_m']:.2f} m time={_s['planning_time_s']:.1f}s")
        # END
    
        print(f"{case.id} -> {record_path}" if os.path.exists(record_path)
              else f"{case.id}: nothing was written to {record_path}")


if __name__ == "__main__":
    main()
