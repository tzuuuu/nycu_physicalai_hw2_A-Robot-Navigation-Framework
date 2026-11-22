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
    #    但掃描中有誤標：部分櫃檯/櫃子頂面被標成 floor (高度約 -0.7 m)，
    #    因此只移除「高度接近地板」的 floor 點，明顯高於地面的 floor 點仍視為障礙。
    # 2. 依高度 (y 軸) 只保留機器人身高範圍內的點：太貼近地板的雜點與高於機器人
    #    的物體 (吊櫃、門楣、吊燈等) 不會造成碰撞；但測試案例的目標類別若貼近地板
    #    (例如 rug) 仍保留，確保語意目標存在於地圖中。目標類別仍受上限限制，
    #    否則門框上方的門楣會把門口封住。
    # 3. 以 2D 格點統計移除孤立雜點：某格與其 5x5 鄰域的點數過少即視為雜訊。
    #    所有類別 (含目標類別) 都套用：掃描中有零星漂浮的 door 點散落在空地上，
    #    若保留會在開闊處製造假的窄道；真正的物件 (含 cooktop) 點群密集，不會被刪除。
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
    MISLABELED_FLOOR_M = 0.30   # 高於地板 30 cm 以上的 floor 點視為誤標的障礙物
    real_floor = floor_mask & (y < floor_y + MISLABELED_FLOOR_M)
    structural = real_floor | is_class("ceiling") | unknown

    # 目標類別：從 testcases.json 讀取；只豁免「地板上方 10 cm」的下限 (保留 rug)，仍受身高上限限制。
    with open(paths.TESTCASES) as handle:
        goal_names = {case["goal_object"] for case in json.load(handle)["cases"]}
    goal_mask = np.zeros(len(colors), dtype=bool)
    for name in goal_names:
        goal_mask |= is_class(name)

    FLOOR_MARGIN_M = 0.10     # 地板上方 10 cm 內視為地面雜訊
    ROBOT_HEIGHT_M = 1.50     # 機器人 (Habitat agent) 高度
    in_band = (y > floor_y + FLOOR_MARGIN_M) & (y < floor_y + ROBOT_HEIGHT_M)
    below_ceiling = y < floor_y + ROBOT_HEIGHT_M
    keep = ~structural & (in_band | (goal_mask & below_ceiling))

    # 孤立點過濾：計算每個像素 5x5 鄰域內的點數，少於門檻者刪除。
    MIN_NEIGHBOUR_POINTS = 4
    NEIGHBOUR_WINDOW = 5
    px, pz = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    px = np.clip(px, 0, PROJECTION.size - 1)
    pz = np.clip(pz, 0, PROJECTION.size - 1)
    counts = np.zeros((PROJECTION.size, PROJECTION.size))
    np.add.at(counts, (pz[keep], px[keep]), 1)
    neighbourhood = uniform_filter(counts, size=NEIGHBOUR_WINDOW, mode="constant") \
        * NEIGHBOUR_WINDOW ** 2
    dense = np.rint(neighbourhood[pz, px]) >= MIN_NEIGHBOUR_POINTS
    keep &= dense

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
