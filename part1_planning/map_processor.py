import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
from scene import PROJECTION, load_scan, save_map, world_to_pixel


def main():
    parser = argparse.ArgumentParser(
        description="Clean the scan into the one map all ten cases are planned on.")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder to write {paths.MAP_NAME} into "
                             f"(default: {paths.PART1_OUTPUT}).")
    args = parser.parse_args()

    coords, colors = load_scan()
    scanned = len(coords)

    # TODO
    # START
    # Remove the points that are not obstacles.
    # Assign the points you keep back to both coords and colors. They are saved
    # together, so they must stay the same length.
    #
    #   coords: shape (N, 3), world metres, y-up.
    #   colors: shape (N, 3), RGB in [0, 255]. See semantic_color for the table.
    #
    # Hints: You can start by dropping the ceiling and the floor points, and drop stray points that are not
    # really obstacles.

    # 實作原理：
    # 1. 依語意顏色移除 floor、ceiling 與未標註(黑色)的點，它們不是導航障礙物。
    # 2. 依高度 (y 軸) 只保留機器人身高範圍內的點：太貼近地板的雜點與高於機器人
    #    的物體 (吊櫃、燈具上半部等) 不會造成碰撞；但測試案例的目標類別 (rug、door…)
    #    不論高度一律保留，確保語意目標仍存在於地圖中。
    # 3. 以 2D 格點統計移除孤立雜點：某格與其 3x3 鄰域的點數過少即視為雜訊。
    #    目標類別的點不參與此刪除，避免點數稀少的目標 (如 cooktop) 被誤刪。
    import json
    import numpy as np
    from scipy.ndimage import uniform_filter
    from scene import semantic_color

    colors = np.asarray(colors)
    coords = np.asarray(coords)
    y = coords[:, 1]

    def is_class(name):
        return np.all(colors == np.array(semantic_color(name)), axis=1)

    floor_mask = is_class("floor")
    floor_y = float(np.median(y[floor_mask]))          # 地板高度 (約 -1.56 m)
    unknown = np.all(colors == 0, axis=1)
    structural = floor_mask | is_class("ceiling") | unknown

    # 目標類別：從 testcases.json 讀取，不論高度都保留。
    with open(paths.TESTCASES) as handle:
        goal_names = {case["goal_object"] for case in json.load(handle)["cases"]}
    goal_mask = np.zeros(len(colors), dtype=bool)
    for name in goal_names:
        goal_mask |= is_class(name)

    FLOOR_MARGIN_M = 0.10     # 地板上方 10 cm 內視為地面雜訊
    ROBOT_HEIGHT_M = 1.50     # 機器人 (Habitat agent) 高度
    in_band = (y > floor_y + FLOOR_MARGIN_M) & (y < floor_y + ROBOT_HEIGHT_M)
    keep = ~structural & (in_band | goal_mask)

    # 孤立點過濾：計算每個像素 3x3 鄰域內的點數，少於門檻的非目標點刪除。
    MIN_NEIGHBOUR_POINTS = 3
    px, pz = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    px = np.clip(px, 0, PROJECTION.size - 1)
    pz = np.clip(pz, 0, PROJECTION.size - 1)
    counts = np.zeros((PROJECTION.size, PROJECTION.size))
    np.add.at(counts, (pz[keep], px[keep]), 1)
    neighbourhood = uniform_filter(counts, size=3, mode="constant") * 9
    dense = neighbourhood[pz, px] >= MIN_NEIGHBOUR_POINTS
    keep &= dense | goal_mask

    coords, colors = coords[keep], colors[keep]
    # END

    # Convert the remaining points to the pixel space. Which you will plan path on in main.py.
    x_img, z_img = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)

    os.makedirs(args.part1_output, exist_ok=True)
    destination = os.path.join(args.part1_output, paths.MAP_NAME)
    save_map(destination, x_img, z_img, colors)
    print(f"kept {len(x_img)} of {scanned} points -> {destination}")


if __name__ == "__main__":
    main()
