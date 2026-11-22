"""Parameter sweep on tc_01–tc_03: RRT step size, goal sampling bias and the
obstacle-clearance threshold θ.

實作原理：
- 採「一次只改一個參數」(one-factor-at-a-time) 的設計，以 v1 參數
  (step 0.25 m、goal bias 0.10、θ 0.25 m) 為中心，分別掃描三個參數；
  另可用 --stage grid 在候選最佳值附近做小型組合網格。
- 每組參數在 tc_01–tc_03 上各跑多個種子 (預設 0–4)，種子規則與 main.py 相同
  (random.Random(f"{seed}:{case_id}"))，因此任一結果都能被精確重現。
- 每次執行都經過 harness.evaluate：規劃 -> 結構/SHACL 一致性 -> Habitat 行駛
  (碰撞數、到達距離) -> 獨立的限制區域/個人空間檢查。
- 結果寫入 experiments/results/sweep/*.csv，並由 --analyze 產生彙整表與圖。

Usage:
    .pixi/envs/habitat/bin/python experiments/param_sweep.py --stage oat
    .pixi/envs/habitat/bin/python experiments/param_sweep.py --analyze
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness                     # noqa: E402  (sets sys.path and cwd)
import rrt_planner                 # noqa: E402

OUT = os.path.join(harness.ROOT, "experiments", "results", "sweep")
CASES = ("tc_01", "tc_02", "tc_03")
BASE = {"step_size_m": 0.25, "goal_bias": 0.10, "clearance_m": 0.25}
OAT_VALUES = {
    "step_size_m": [0.10, 0.15, 0.25, 0.35, 0.50, 0.75],
    "goal_bias": [0.0, 0.05, 0.10, 0.20, 0.30, 0.50],
    "clearance_m": [0.15, 0.20, 0.25, 0.30, 0.35],
}
FIELDS = ["stage", "factor", "case", "seed", "step_size_m", "goal_bias", "clearance_m",
          "open_space_bias", "max_iterations", "success", "iterations", "candidates",
          "accepted", "rejected", "path_edges", "path_length_m", "min_path_clearance_m",
          "planning_time_s", "goal_object_dist_m", "goal_clearance_m",
          "goal_access_margin_m", "structure_ok", "rules_ok", "zone_violations",
          "person_violations", "claim_mismatches", "contains_goal_ok", "collisions",
          "goal_distance_m", "arrived", "drive_time_s", "all_pass", "error"]


def configs(stage: str):
    # 實作原理：oat = 單因子掃描 (基準值只跑一次以免重複)；grid = 最佳值附近的組合。
    if stage == "oat":
        seen = set()
        for factor, values in OAT_VALUES.items():
            for value in values:
                cfg = dict(BASE, **{factor: value})
                key = tuple(sorted(cfg.items()))
                yield ("baseline" if key == tuple(sorted(BASE.items())) else factor,
                       cfg) if key not in seen else (None, None)
                seen.add(key)
    elif stage == "grid":
        # 單因子結果中 step 0.35/0.50、bias 0.05–0.20 表現最好，θ 只有 0.25 同時兼顧
        # 可達性與零碰撞，因此在此區域做組合確認 (並用更多種子檢查穩定性)。
        for step in (0.35, 0.50):
            for bias in (0.05, 0.10, 0.20):
                for theta in (0.25,):
                    yield "grid", {"step_size_m": step, "goal_bias": bias,
                                   "clearance_m": theta}


def run(stage: str, seeds, out_csv: str):
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as handle:
            for row in csv.DictReader(handle):
                done.add((row["stage"], row["factor"], row["case"], row["seed"],
                          row["step_size_m"], row["goal_bias"], row["clearance_m"]))
    new_file = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for factor, cfg in configs(stage):
            if factor is None:
                continue
            rules_path = harness.rules_with_threshold(cfg["clearance_m"])
            for case_id in CASES:
                for seed in seeds:
                    params = rrt_planner.PlannerParams(step_size_m=cfg["step_size_m"],
                                                       goal_bias=cfg["goal_bias"])
                    key = (stage, factor, case_id, str(seed), str(params.step_size_m),
                           str(params.goal_bias), str(float(cfg["clearance_m"])))
                    if key in done:          # 可中斷後續跑
                        continue
                    t0 = time.perf_counter()
                    row = harness.evaluate(case_id, seed, params, rules_path)
                    row.update(stage=stage, factor=factor)
                    writer.writerow(row)
                    handle.flush()
                    print(f"[{stage}/{factor}] {case_id} seed={seed} "
                          f"step={cfg['step_size_m']} bias={cfg['goal_bias']} "
                          f"θ={cfg['clearance_m']} success={row.get('success')} "
                          f"coll={row.get('collisions')} pass={row.get('all_pass')} "
                          f"({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze(csv_paths):
    # 實作原理：依 (step, bias, θ) 分組，計算成功率、零碰撞率、全部通過率、
    # 限制違規數，以及規劃效率 (迭代數、候選邊數、拒絕率、時間、路徑長)。
    # 排序準則：全部通過率 > 成功率 > 零碰撞率 > 平均候選邊數 (越少越好)。
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for path in csv_paths:
        if os.path.exists(path):
            with open(path) as handle:
                rows += list(csv.DictReader(handle))

    def f(v, default=float("nan")):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def b(v):
        return str(v) == "True"

    # 相同 (參數, case, seed) 只計一次 (oat 與 grid 階段可能重複跑到同一組合)
    unique = {}
    for r in rows:
        unique[(r["step_size_m"], r["goal_bias"], r["clearance_m"], r["case"], r["seed"])] = r
    rows = list(unique.values())
    groups = {}
    for r in rows:
        key = (f(r["step_size_m"]), f(r["goal_bias"]), f(r["clearance_m"]))
        groups.setdefault(key, {"rows": [], "factors": set(), "stages": set()})
        groups[key]["rows"].append(r)
        groups[key]["factors"].add(r["factor"])
        groups[key]["stages"].add(r["stage"])

    summary = []
    for (step, bias, theta), g in groups.items():
        rs = g["rows"]
        succ = [r for r in rs if b(r["success"])]
        summary.append({
            "step_size_m": step, "goal_bias": bias, "clearance_m": theta,
            "factors": "+".join(sorted(g["factors"])), "runs": len(rs),
            "success_rate": np.mean([b(r["success"]) for r in rs]),
            "collision_free_rate": np.mean([b(r["success"]) and f(r["collisions"], 1) == 0
                                            for r in rs]),
            "arrival_rate": np.mean([b(r["arrived"]) for r in rs]),
            "all_pass_rate": np.mean([b(r["all_pass"]) for r in rs]),
            "constraint_violations": int(sum(f(r["zone_violations"], 0) + f(r["person_violations"], 0)
                                             + f(r["claim_mismatches"], 0) for r in rs)),
            "rules_consistent_rate": np.mean([b(r["rules_ok"]) for r in rs if r["rules_ok"] != ""]
                                             or [0]),
            "mean_collisions": np.mean([f(r["collisions"], 0) for r in succ]) if succ else float("nan"),
            "mean_iterations": np.mean([f(r["iterations"]) for r in rs]),
            "mean_candidates": np.mean([f(r["candidates"]) for r in rs]),
            "std_candidates": np.std([f(r["candidates"]) for r in rs]),
            "rejection_rate": np.mean([f(r["rejected"]) / max(f(r["candidates"]), 1) for r in rs]),
            "mean_planning_time_s": np.mean([f(r["planning_time_s"]) for r in rs]),
            "mean_path_length_m": np.mean([f(r["path_length_m"]) for r in succ]) if succ else float("nan"),
            "mean_min_path_clearance_m": np.mean([f(r["min_path_clearance_m"]) for r in succ]) if succ else float("nan"),
        })
    summary.sort(key=lambda s: (-s["all_pass_rate"], -s["success_rate"],
                                -s["collision_free_rate"], s["mean_candidates"]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sweep_summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for s in summary:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})

    # 單因子圖：每個參數一張，左軸為比率，右軸為平均候選邊數
    labels = {"step_size_m": "RRT step size (m)", "goal_bias": "Goal sampling bias",
              "clearance_m": "Clearance threshold θ (m)"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, factor in zip(axes, OAT_VALUES):
        pts = sorted((s[factor], s) for s in summary
                     if all(s[k] == BASE[k] for k in BASE if k != factor)
                     and ("baseline" in s["factors"] or factor in s["factors"]))
        xs = [p[0] for p in pts]
        ax.plot(xs, [p[1]["success_rate"] for p in pts], "o-", label="success rate")
        ax.plot(xs, [p[1]["collision_free_rate"] for p in pts], "s-", label="collision-free rate")
        ax.plot(xs, [p[1]["all_pass_rate"] for p in pts], "^-", label="all checks pass")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(labels[factor])
        ax.set_ylabel("rate over 3 cases × seeds")
        ax2 = ax.twinx()
        ax2.plot(xs, [p[1]["mean_candidates"] for p in pts], "d--", color="gray",
                 label="mean candidates")
        ax2.set_ylabel("mean candidate edges")
        ax.grid(alpha=0.3)
        if factor == "step_size_m":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sweep_oat.png"), dpi=150)
    plt.close(fig)

    # 規劃效率：迭代數與路徑長
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, factor in zip(axes, OAT_VALUES):
        pts = sorted((s[factor], s) for s in summary
                     if all(s[k] == BASE[k] for k in BASE if k != factor)
                     and ("baseline" in s["factors"] or factor in s["factors"]))
        xs = [p[0] for p in pts]
        ax.plot(xs, [p[1]["mean_iterations"] for p in pts], "o-", label="mean iterations")
        ax.set_xlabel(labels[factor]); ax.set_ylabel("iterations"); ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(xs, [p[1]["mean_path_length_m"] for p in pts], "s--", color="tab:red",
                 label="mean path length")
        ax2.set_ylabel("path length (m)")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sweep_efficiency.png"), dpi=150)
    plt.close(fig)

    print(f"{'step':>5} {'bias':>5} {'θ':>5} {'runs':>4} {'succ':>5} {'nocol':>5} "
          f"{'pass':>5} {'viol':>4} {'iters':>7} {'cands':>7} {'rej%':>5} {'len':>6}")
    for s in summary:
        print(f"{s['step_size_m']:5.2f} {s['goal_bias']:5.2f} {s['clearance_m']:5.2f} "
              f"{s['runs']:4d} {s['success_rate']:5.2f} {s['collision_free_rate']:5.2f} "
              f"{s['all_pass_rate']:5.2f} {s['constraint_violations']:4d} "
              f"{s['mean_iterations']:7.0f} {s['mean_candidates']:7.0f} "
              f"{100 * s['rejection_rate']:5.1f} {s['mean_path_length_m']:6.2f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("oat", "grid"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    csvs = [os.path.join(OUT, "sweep_oat_raw.csv"), os.path.join(OUT, "sweep_grid_raw.csv")]
    if args.stage:
        run(args.stage, range(args.seeds), os.path.join(OUT, f"sweep_{args.stage}_raw.csv"))
    if args.analyze:
        analyze(csvs)


if __name__ == "__main__":
    main()
