"""Robustness check of the final parameters on all ten cases over several seeds.

實作原理：以最終參數 (rrt_planner.PlannerParams 預設值 + ontology/rules.ttl 的 θ)
對 tc_01–tc_10 各跑多個種子，經 harness.evaluate 檢查所有可檢查的項目，
用來確認選出的參數不只在 seed 0 上成功 (評估 RRT 隨機性下的穩定度)。
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness                     # noqa: E402
import paths                       # noqa: E402
import rrt_planner                 # noqa: E402

OUT = os.path.join(harness.ROOT, "experiments", "results", "final", "robustness_seeds.csv")
FIELDS = ["case", "seed", "success", "iterations", "candidates", "path_length_m",
          "collisions", "goal_distance_m", "zone_violations", "person_violations",
          "claim_mismatches", "rules_ok", "structure_ok", "all_pass"]


def main(seeds=range(5)):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for i in range(1, 11):
        for seed in seeds:
            row = harness.evaluate(f"tc_{i:02d}", seed, rrt_planner.PlannerParams(),
                                   paths.ONTOLOGY_RULES)
            rows.append(row)
            print(f"tc_{i:02d} seed={seed} pass={row['all_pass']} "
                  f"coll={row.get('collisions')} cand={row.get('candidates')}", flush=True)
    with open(OUT, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['all_pass'] for r in rows)} of {len(rows)} runs pass every check")


if __name__ == "__main__":
    main()
