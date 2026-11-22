"""Per-class point counts before and after each map-filtering step.

實作原理：以與 part1_planning/map_processor.py 相同的參數，逐步重算過濾流程，
統計每個語意類別在各步驟被移除的點數：
  1. 類別移除：ceiling、未標註 (黑色)、以及接近地板高度的 floor；
  2. 過低移除：低於地板 + 0.10 m 的點 (目標類別不受此限)；
  3. 過高移除：高於地板 + 1.50 m (機器人高度) 的點；
  4. 孤立點移除：5x5 像素鄰域內點數 < 4 的點。
最後檢查保留總數等於 part1_output/map.npz 的點數，確保統計反映實際繳交的地圖。
輸出：experiments/results/class_filter_stats.csv 與 .md。

Usage:
    .pixi/envs/habitat/bin/python experiments/class_filter_stats.py
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np                                     # noqa: E402
from scipy.ndimage import uniform_filter               # noqa: E402

import paths                                           # noqa: E402
from scene import (PROJECTION, SEMANTIC_COLORS, load_map, load_scan,  # noqa: E402
                   semantic_color, world_to_pixel)

# 與 map_processor.py 相同的參數
MISLABELED_FLOOR_M = 0.30
FLOOR_MARGIN_M = 0.10
ROBOT_HEIGHT_M = 1.50
MIN_NEIGHBOUR_POINTS = 4
NEIGHBOUR_WINDOW = 5

OUT = os.path.join(ROOT, "experiments", "results")


def main():
    coords, colors = load_scan()
    y = coords[:, 1]

    def is_class(name):
        return np.all(colors == np.array(semantic_color(name)), axis=1)

    floor_mask = is_class("floor")
    floor_y = float(np.median(y[floor_mask]))
    unknown = np.all(colors == 0, axis=1)
    structural = ((floor_mask & (y < floor_y + MISLABELED_FLOOR_M)) |
                  is_class("ceiling") | unknown)
    with open(paths.TESTCASES) as handle:
        goal_names = {case["goal_object"] for case in json.load(handle)["cases"]}
    goal_mask = np.zeros(len(colors), dtype=bool)
    for name in goal_names:
        goal_mask |= is_class(name)

    after_class = ~structural
    in_band = (y > floor_y + FLOOR_MARGIN_M) & (y < floor_y + ROBOT_HEIGHT_M)
    below_top = y < floor_y + ROBOT_HEIGHT_M
    after_height = after_class & (in_band | (goal_mask & below_top))
    too_low = after_class & ~after_height & (y <= floor_y + FLOOR_MARGIN_M)
    too_high = after_class & ~after_height & ~too_low

    px, pz = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    px = np.clip(px, 0, PROJECTION.size - 1)
    pz = np.clip(pz, 0, PROJECTION.size - 1)
    counts = np.zeros((PROJECTION.size, PROJECTION.size))
    np.add.at(counts, (pz[after_height], px[after_height]), 1)
    neighbourhood = uniform_filter(counts, size=NEIGHBOUR_WINDOW, mode="constant") \
        * NEIGHBOUR_WINDOW ** 2
    dense = np.rint(neighbourhood[pz, px]) >= MIN_NEIGHBOUR_POINTS
    kept = after_height & dense
    outlier = after_height & ~dense

    _, _, map_colors = load_map(os.path.join(paths.PART1_OUTPUT, paths.MAP_NAME))
    if len(map_colors) != int(kept.sum()):
        raise SystemExit(f"map.npz holds {len(map_colors)} points but this script keeps "
                         f"{int(kept.sum())}: the parameters no longer match map_processor.py")

    names = {rgb: name for name, rgb in SEMANTIC_COLORS.items()}
    labels = np.array([names.get(tuple(int(v) for v in c), "(unlabeled)") for c in colors])
    rows = []
    for name in np.unique(labels):
        m = labels == name
        rows.append({"class": name, "goal_class": name in goal_names, "raw": int(m.sum()),
                     "removed_by_class": int((m & structural).sum()),
                     "removed_too_low": int((m & too_low).sum()),
                     "removed_too_high": int((m & too_high).sum()),
                     "removed_outlier": int((m & outlier).sum()),
                     "kept": int((m & kept).sum())})
    rows.sort(key=lambda r: -r["raw"])
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("class", "goal_class")}

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "class_filter_stats.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Floor height y = {floor_y:.3f} m; kept height band = "
             f"({floor_y + FLOOR_MARGIN_M:.2f}, {floor_y + ROBOT_HEIGHT_M:.2f}) m. "
             "★ = goal class of a test case.", "",
             "| class | raw | removed: class | removed: too low | removed: too high "
             "| removed: outlier | kept | kept % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows + [dict(total, **{"class": "**total**", "goal_class": False})]:
        lines.append(f"| {r['class']}{' ★' if r['goal_class'] else ''} | {r['raw']} | "
                     f"{r['removed_by_class']} | {r['removed_too_low']} | "
                     f"{r['removed_too_high']} | {r['removed_outlier']} | {r['kept']} | "
                     f"{100 * r['kept'] / r['raw']:.0f}% |")
    kept_floor = floor_mask & kept
    lines += ["", f"Kept `floor`-labelled points (mislabelled cabinet / counter tops): "
              f"{int(kept_floor.sum())}, {np.min(y[kept_floor]) - floor_y:.2f}–"
              f"{np.max(y[kept_floor]) - floor_y:.2f} m above the floor."]
    text = "\n".join(lines)
    with open(os.path.join(OUT, "class_filter_stats.md"), "w") as handle:
        handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
