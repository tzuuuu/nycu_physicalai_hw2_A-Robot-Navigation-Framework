# Homework 2：機器人導航框架（A Robot Navigation Framework）

> Physical AI，2026 秋季 — 在 Replica `apartment_0` 中，以 RRT、RDF 與 SHACL 實作具限制條件的語意導航
>
> **中文審閱稿**：此版本供確認內容與結構，定稿後再改寫為英文並輸出 `report.pdf`。

本作業的流程如下：先把語意 3D 點雲轉成 2D 障礙地圖（Task 1）；再在目標物附近選一個自由點作為目標，從起點長出 RRT。每條候選邊都會被量測，量測結果寫成 RDF，再用 SHACL shape `hw2:FeasibleEdgeShape` 驗證，決定這條邊能不能加入樹（Task 2～3）。

使用最終選定的參數（Step Size 0.50 m、Goal Bias 0.10、Clearance 門檻 θ = 0.25 m）時，10 個測試案例都通過驗證工具的 4 項檢查。另外用獨立方法重算限制區域與個人空間，10 個案例也全部通過。

---

## 1. 地圖處理（Map Processing）

### 1.1 過濾策略

點雲共有 126,700 個點（單位為公尺，y 軸朝上）。地板高度 y ≈ −1.56 m（`floor` 點的中位數），天花板約 0.95 m。過濾後保留 47,900 點，分成四個步驟：

1. **依類別移除。** 移除 `ceiling` 和 1,267 個未標註的黑色點。`floor` 只移除**高度在地板上方 0.30 m 以內**的點，因為掃描把部分廚房櫃檯和櫃子頂面（約 −0.7 m）誤標成 `floor`。如果只看類別就刪除，櫃檯旁會出現假缺口，第一版的機器人就是在那裡撞到。
2. **高度範圍。** 只保留地板上方 0.10～1.50 m 的點，1.5 m 是 Habitat agent 的高度。吊櫃、吊燈和門楣都在更高處，機器人碰不到。移除門楣特別重要，否則在 2D 投影中每個門口都會被封住。
3. **保護貼地的目標類別。** 對 10 個目標類別（從 `testcases.json` 讀取），取消「地板上方 0.10 m」的下限，讓平鋪在地上的 `rug` 留在地圖中；上限仍然適用。
4. **移除孤立點。** 把每個點投影到 500×500 格點上，如果它的 5×5 像素鄰域內少於 4 個點，就刪除。這一步套用到所有類別，包括目標類別。第一版曾經豁免目標類別，結果空地上零星的 `door` 點被保留下來，造出假的窄道：tc_03、tc_04、tc_08 起點到目標的最寬通道只剩 0.17 m，θ 只能調得很低，接著就在 Habitat 裡發生碰撞。點群密集的真實物件不受影響，例如只有 128 點的 cooktop 也完整保留。

```python
# part1_planning/map_processor.py（TODO 下方；中文註解省略）
floor_y = float(np.median(y[is_class("floor")]))
real_floor = is_class("floor") & (y < floor_y + MISLABELED_FLOOR_M)          # 0.30 m
structural = real_floor | is_class("ceiling") | np.all(colors == 0, axis=1)
in_band = (y > floor_y + FLOOR_MARGIN_M) & (y < floor_y + ROBOT_HEIGHT_M)    # 0.10 .. 1.50 m
keep = ~structural & (in_band | (goal_mask & (y < floor_y + ROBOT_HEIGHT_M)))
counts = np.zeros((500, 500)); np.add.at(counts, (pz[keep], px[keep]), 1)
dense = np.rint(uniform_filter(counts, size=5, mode="constant") * 25)[pz, px] >= 4
keep &= dense
coords, colors = coords[keep], colors[keep]          # 保持對齊，顏色不變
```

| 原始點雲 | 過濾後地圖（`map.npz`） | 室內範圍與開闊空間 |
|:---:|:---:|:---:|
| ![raw](figures/map_raw.png) | ![clean](figures/map_clean.png) | ![interior](figures/map_interior.png) |

**圖 1.** 左：原始點雲俯視投影。中：過濾後的障礙地圖（`part1_output/map.npz`）。右：規劃器估計的室內範圍（淺綠）與 clearance ≥ 0.40 m 的開闊空間（深綠），後者供取樣器使用。

**各步驟對各類別的影響。** 表 1 列出每個步驟從各類別刪除的點數（由 `experiments/class_filter_stats.py` 產生；45 個類別的完整表格在 `experiments/results/class_filter_stats.md`）。

- 刪除最多的是高度上限，共 28,481 點，幾乎都是牆、窗、百葉窗、吊櫃在機器人高度以上的部分。牆仍保留 17,349 點，所有房間輪廓都還在。
- 孤立點過濾只刪 385 點（0.3%），不會讓真實家具變稀疏。
- 10 個目標類別都保留下來。保留率最低的是 `lamp`（41%，刪掉的是吊燈，落地燈仍在）和 `door`（67%，刪掉的是門楣）。
- 保留的 402 個 `floor` 點位於地板上方 0.30～1.33 m，是被誤標的櫃檯和櫃子頂面，必須當成障礙物。

| 類別 | 原始 | 類別移除 | 過低 | 過高 | 孤立點 | 保留 | 保留率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| wall | 33917 | 0 | 1183 | 15351 | 34 | 17349 | 51% |
| ceiling | 26465 | 26465 | 0 | 0 | 0 | 0 | 0% |
| floor | 20280 | 19857 | 0 | 0 | 21 | 402 | 2% |
| door ★ | 8554 | 0 | 0 | 2809 | 37 | 5708 | 67% |
| window | 5405 | 0 | 0 | 2732 | 3 | 2670 | 49% |
| blinds | 5076 | 0 | 0 | 2471 | 0 | 2605 | 51% |
| chair ★ | 3533 | 0 | 0 | 0 | 78 | 3455 | 98% |
| wall-cabinet | 2906 | 0 | 0 | 2640 | 0 | 266 | 9% |
| base-cabinet | 2602 | 0 | 218 | 0 | 2 | 2382 | 92% |
| shower-stall | 1851 | 0 | 457 | 488 | 1 | 905 | 49% |
| rug ★ | 1806 | 0 | 0 | 0 | 57 | 1749 | 97% |
| （未標註） | 1267 | 1267 | 0 | 0 | 0 | 0 | 0% |
| sofa ★ | 1182 | 0 | 0 | 0 | 16 | 1166 | 99% |
| refrigerator ★ | 861 | 0 | 0 | 195 | 4 | 662 | 77% |
| stair ★ | 816 | 0 | 0 | 0 | 50 | 766 | 94% |
| mat | 393 | 0 | 364 | 0 | 0 | 29 | 7% |
| desk ★ | 380 | 0 | 0 | 0 | 31 | 349 | 92% |
| lamp ★ | 376 | 0 | 0 | 222 | 1 | 153 | 41% |
| rack ★ | 259 | 0 | 0 | 6 | 7 | 246 | 95% |
| cooktop ★ | 132 | 0 | 0 | 0 | 2 | 130 | 98% |
| 其他 25 類 | 8639 | 0 | 123 | 1567 | 41 | 6908 | 80% |
| **合計** | **126700** | **47589** | **2345** | **28481** | **385** | **47900** | **38%** |

**表 1.** 各過濾步驟從每個類別刪除的點數（★ = 測試案例的目標類別）。

### 1.2 影響規劃的地圖瑕疵與限制

- **牆面稀疏、有縫隙。** 掃描出的牆是一排分散的點，有些縫隙比 2θ 還寬。第一版的 RRT 從牆縫長到公寓外面去探索。現在規劃器直接從地圖估計室內範圍：把障礙物膨脹 0.5 m 封住縫隙，從影像邊界 flood fill 出室外區域，再把室外膨脹回來。隨機取樣點和延伸產生的新節點都必須落在這個範圍內。
- **語意標註有雜訊。** 有些被標成 `cooktop` 或 `refrigerator` 的點離真正的物件好幾公尺，第一版在 tc_01 停在離 cooktop 1.29 m 的地方。現在選目標時，先在格點上用連通元件把同類別的點分群，只使用點數至少為最大群 25%（且至少 15 點）的群。
- **掃描低估了部分物件的範圍。** 例如廚房中島的懸空檯面和餐椅的椅腳，掃描到的範圍比 Habitat mesh 小。把 Habitat navmesh 疊在地圖上診斷（只用於分析，不用於規劃）時發現，碰撞發生的位置在地圖上竟有 0.3 m 的 clearance。這是 θ 不能設得接近 agent 半徑 0.10 m 的主要原因（見 2.5 節），也是採用「偏向開闊空間取樣」的動機（見 2.2 節）。
- **地毯。** rug 必須留在地圖中才能當目標，但機器人可以直接開過去。因此規劃器在計算 clearance 時，把貼地的 `rug` 和 `mat` 排除在障礙集合 *O* 之外。否則 tc_07 的目標只能放在地毯邊緣，穿越客廳的路線也會被擋住。

---

## 2. 規劃流程（Planning Pipeline）

`main.py` 的 TODO 區塊負責讀入地圖和 `ontology/rules.ttl`，再呼叫 `part1_planning/rrt_planner.py` 中的函式。之所以獨立成模組，是因為參數實驗腳本必須使用完全相同的規劃器；老師提供的 `main()` 沒有改動。

所有隨機選擇都來自 starter code 為每個案例建立的 `rng`，所以執行 `pixi run -e habitat part1` 會產生逐位元組相同的 record（已重跑並比對全部 10 個檔案）。

### 2.1 語意目標選擇

1. 在每個格點中心預先計算 clearance（定義見 2.3 節）。
2. 候選目標格點必須同時符合：位於室內範圍、clearance ≥ θ + 0.05 m、不在任何個人空間內、距離目標類別的點（只用 1.2 節的穩健分群）不超過 0.55 m。
3. 候選點依「與物件的距離」排序，距離相同時稍微偏好離起點近的。
4. 選第一個**在格點上可到達**的候選點。可達性用連通元件判斷：只走 clearance ≥ θ + *m* 的格點，避開個人空間，也避開不包含該候選點的限制區域。餘裕 *m* 依序嘗試 0.10、0.05、0 m，所以只有在別無選擇時，才會選到只能經過極窄通道才到得了的目標。沒有這一步時，tc_06 的目標落在一個 RRT 跑了 20,000 次都進不去的角落。

整個過程只使用點雲和地圖，從未用 Habitat 選目標。選出的點成為 `node_1`，也就是 run 的 `hw2:hasGoalNode`。

### 2.2 RRT 與候選邊的產生

```python
# rrt_planner.plan_rrt（精簡版）
for it in range(1, params.max_iterations + 1):                 # 最多 20 000 次
    if rng.random() < params.goal_bias:  sample = goal
    else:                                sample = pmap.sample_interior(rng, params.open_space_bias)
    k = argmin(|tree_xy - sample|);  step = min(params.step_size_m, dist)
    new_xy = tree_xy[k] + (sample - tree_xy[k]) * step / dist
    if not pmap.is_interior(new_xy): continue                    # 延伸點跑出公寓外
    if new_xy == goal:   cand = propose(near_id, goal_node)        # 直接連到目標節點
    else:                cand = propose(near_id, new_xy)           # 新節點：量測 + SHACL 驗證
    if cand.accepted and |new_xy - goal| <= step:  propose(cand.end, goal_node)
    ...當一條連到目標節點的邊被接受時停止，再沿父節點回溯到根節點
```

`propose()` 會建立終點節點、量測這條邊、建一個小 RDF 圖並驗證，然後**不論結果如何**都把這個候選加入搜尋紀錄。只有被接受的候選會加入樹的最近鄰集合。

取樣方式：以 *goal_bias* 的機率直接取目標點；否則在室內範圍均勻取樣，其中一半的機率只從**開闊空間**（clearance ≥ 0.40 m 的格點）取樣。這讓大部分樹節點遠離掃描低估範圍的牆面和家具。窄道仍然到得了，因為從樹往遠處取樣點延伸時，還是會在門口產生節點。

### 2.3 候選邊的量測

- **Obstacle clearance。** 障礙集合 *O* 是地圖上的點（像素中心換回世界座標）去掉 rug 和 mat，存在 KD-tree 中。依照定義 min<sub>p∈e, o∈O</sub>‖p−o‖，沿邊每 1 cm 取樣一次，查每個取樣點的最近障礙物並取最小值，再扣掉半個取樣間距，確保記錄的值不會高估真正的最小距離。
- **限制區域（精確計算）。** 只要任一端點落在封閉多邊形內（射線法，邊界上算在內），或線段與多邊形任一邊相交（方向測試，含接觸和共線的情況），就判定 *e* ∩ poly(*z*) ≠ ∅。每個被碰到的區域都記錄為 `hw2:entersRestrictedZone`。`containsGoal` 是對目標節點做 point-in-polygon 判斷。
- **個人空間（精確計算）。** 把線段轉到人的座標系：α(t)、β(t) 都是 t 的一次函數。在 α = 0 處切開，每一段的 ρ 固定（*f* 或 *b*）。在每一段上，g(t) = (α/ρ)² + (β/*s*)² 是二次函數，可以直接求出最小值（頂點夾在區間內）。最小值 ≤ 1 就代表進入蛋形範圍。

```python
def segment_enters_personal_space(a, b, person):
    a0, a1 = ...; b0, b1 = ...                  # alpha(t) = a0 + a1 t,  beta(t) = b0 + b1 t
    cuts = [0, 1] + ([-a0 / a1] if 0 < -a0 / a1 < 1 else [])
    for lo, hi in pieces(cuts):
        rho = person.f if a0 + a1 * (lo + hi) / 2 >= 0 else person.b
        A = (a1/rho)**2 + (b1/s)**2;  B = 2*(a0*a1/rho**2 + b0*b1/s**2);  C = (a0/rho)**2 + (b0/s)**2
        ts = [lo, hi] + ([clamp(-B / (2*A), lo, hi)] if A > 0 else [])
        if min(A*t*t + B*t + C for t in ts) <= 1: return True
    return False
```

### 2.4 RDF 紀錄與 SHACL 判斷

每個候選都會建一個小 data graph，內容包括：

- 邊本身：`rdf:type hw2:Edge`，以及 `obstacleClearance`（`xsd:double`）；
- 它的 `entersRestrictedZone` 和 `entersPersonalSpace` 連結；
- 被引用的區域（含型別和 `containsGoal`）和被引用的人（含型別）。

接著呼叫 `pyshacl.validate(graph, shacl_graph=rules)`。符合規則的邊被接受，標為 `hw2:RRTTreeEdge`；抵達目標後，從根到目標的樹邊再加標 `hw2:PathEdge`。

寫入 `part1_output/<case>/record.ttl` 的紀錄包含：

- 一個 `hw2:PlanningRun`（`goalObject`、根節點 `node_0`、目標節點 `node_1`）；
- 所有建立過的節點（包括被拒絕候選的終點）；
- 每條候選邊及其量測值；
- 每個限制區域（恰好一個 `containsGoal`）和每個人，名稱等於測試案例中的 `id`。

如果找不到路徑，仍然寫出搜尋紀錄，只是沒有任何 `PathEdge`。

```turtle
# ontology/rules.ttl（TODO 下方）
hw2:FeasibleEdgeShape a sh:NodeShape ; sh:targetClass hw2:Edge ;
    sh:property [ sh:path hw2:obstacleClearance ; sh:datatype xsd:double ;          # F1
                  sh:minCount 1 ; sh:maxCount 1 ; sh:minInclusive "0.25"^^xsd:double ] ;
    sh:property [ sh:path hw2:entersRestrictedZone ; sh:class hw2:RestrictedZone ;  # F2
                  sh:node hw2:GoalZoneShape ] ;
    sh:property [ sh:path hw2:entersPersonalSpace ; sh:maxCount 0 ] .               # F3
hw2:GoalZoneShape a sh:NodeShape ;
    sh:property [ sh:path hw2:containsGoal ; sh:hasValue true ] .
```

- **F1** 限制記錄的 clearance，使用和規劃器寫入值相同的 `xsd:double` 型別。
- **F2** 要求邊進入的每個區域都是 `RestrictedZone`，而且 `containsGoal` 為 `true`；沒進入任何區域的邊自然符合。
- **F3** 不允許任何個人空間連結。

門檻 θ 只有一個來源：規劃器直接從 `obstacleClearance` property shape 的 `sh:minInclusive` 讀取，所以 Python 和 SHACL 的門檻不可能不一致。

### 2.5 Clearance 門檻的選擇：θ = 0.25 m

- **下限：** Habitat agent 是半徑 0.10 m 的圓柱，所以 θ 必須大於 0.10 m，再加上掃描與 mesh 之間誤差的餘裕（見 1.2 節）。
- **上限：** 來自地圖上的瓶頸。在最終地圖上，不考慮人和區域時，起點到目標的最寬通道只容許 θ 最大到 0.26 m（tc_07）和 0.29 m（tc_03、tc_04、tc_08）。
- **參數實驗結果（3.1 節）也落在這個範圍：** θ ≤ 0.20 m 時路徑會擦到掃描不完整的家具，只有 40～67% 的執行沒有碰撞；θ = 0.30 m 時三分之一過不了走道；0.35 m 則完全無法成功。

0.25 m 是能讓所有案例都到得了的最大門檻，比 agent 半徑多出 0.15 m 的安全餘裕。

---

## 3. 結果與討論（Results and Discussion）

### 3.1 參數實驗（tc_01～tc_03）

**實驗設計。**

1. **單因子掃描：** 以第一版參數（Step Size 0.25 m、Goal Bias 0.10、θ 0.25 m）為中心，一次只改一個參數，在 tc_01～tc_03 上各跑 seed 0～4，共 225 次：
   - Step Size ∈ {0.10, 0.15, 0.25, 0.35, 0.50, 0.75}
   - Goal Bias ∈ {0, 0.05, 0.10, 0.20, 0.30, 0.50}
   - θ ∈ {0.15, 0.20, 0.25, 0.30, 0.35}
2. **確認網格：** θ = 0.25 m 下，Step Size ∈ {0.35, 0.50} × Goal Bias ∈ {0.05, 0.10, 0.20}，各跑 seed 0～9，共 180 次。

每次執行都使用和 `main.py` 相同的種子規則，所以每一次都能重現。每次執行檢查的項目：

- 是否成功找到路徑；
- 驗證工具的結構與 SHACL 一致性檢查；
- 用老師提供的 Habitat navigator 實際行駛路徑後的碰撞數和到達距離；
- 用密集取樣獨立檢查限制區域與個人空間是否違規；
- 搜尋成本：迭代次數、候選邊數、拒絕率、路徑長度。

腳本為 `experiments/param_sweep.py`，原始資料在 `experiments/results/sweep/`。

![單因子掃描](figures/sweep_oat.png)

**圖 2.** tc_01～tc_03 的單因子掃描（每個點 15 次執行）。左軸為比率，右軸為平均候選邊數。

| Step (m) | Bias | θ (m) | 次數 | 成功率 | 無碰撞率 | 全部通過 | 區域/個人空間違規 | 平均候選邊（標準差） | 拒絕率 | 路徑長 (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | **0.10** | **0.25** | **30** | **1.00** | **1.00** | **1.00** | **0** | **468 (611)** | **58%** | **15.6** |
| 0.75 | 0.10 | 0.25 | 15 | 1.00 | 1.00 | 1.00 | 0 | 511 (621) | 60% | 15.9 |
| 0.35 | 0.20 | 0.25 | 30 | 1.00 | 1.00 | 1.00 | 0 | 582 (415) | 63% | 15.6 |
| 0.50 | 0.05 | 0.25 | 30 | 1.00 | 1.00 | 1.00 | 0 | 602 (635) | 59% | 15.8 |
| 0.35 | 0.10 | 0.25 | 30 | 1.00 | 0.97 | 0.97 | 0 | 515 (257) | 57% | 15.4 |
| 0.50 | 0.20 | 0.25 | 30 | 1.00 | 0.93 | 0.93 | 0 | 665 (995) | 64% | 15.6 |
| 0.25（v1） | 0.10 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 0 | 929 (350) | 57% | 15.9 |
| 0.10 | 0.10 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 0 | 1699 (626) | 53% | 15.9 |
| 0.25 | 0.00 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 0 | 1223 (877) | 49% | 16.4 |
| 0.25 | 0.50 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 0 | 1179 (527) | 75% | 15.6 |
| 0.25 | 0.10 | 0.20 | 15 | 1.00 | 0.67 | 0.67 | 0 | 840 (282) | 55% | 16.1 |
| 0.25 | 0.10 | 0.15 | 15 | 1.00 | 0.40 | 0.40 | 0 | 739 (511) | 52% | 15.7 |
| 0.25 | 0.10 | 0.30 | 15 | 0.67 | 0.67 | 0.67 | 0 | 7155 (9084) | 61% | 18.5 |
| 0.25 | 0.10 | 0.35 | 15 | 0.00 | – | 0.00 | 0 | –（用完上限） | – | – |

**觀察。**

1. **Step Size 主要影響效率。** 從 0.25 m 減半到 0.10 m，候選邊數幾乎加倍；0.35～0.75 m 只需要 0.25 m 的一半左右。大步長的碰撞也較少，因為路徑轉向次數少，而且每個節點離「擋住上一次延伸的障礙物」更遠。到 0.75 m 效益不再增加，因為長的候選邊在牆邊更常被拒絕（拒絕率 60%）。
2. **Goal Bias 對搜尋成本呈 U 形。** bias = 0 時樹只能靠運氣碰到目標（1,223 條候選邊）；0.05～0.20 最好；0.50 時樹一直往起點和目標之間的牆衝，75% 的候選被拒絕，成本又上升。
3. **θ 同時決定安全性與可行性**，原因見 2.5 節。
4. **沒有任何設定出現區域或個人空間違規，也沒有 SHACL 不一致**，因為每個候選都經過 SHACL 規則把關。
5. **不同種子之間的候選邊數差異很大**（標準差約等於平均值），所以最終選擇用 10 個種子確認穩定性。

> **選定參數：Step Size 0.50 m、Goal Bias 0.10、θ = 0.25 m。**
> 另外有幾個固定的設計選擇：開闊空間取樣機率 0.5、迭代上限 20,000、seed 0。這是確認網格中唯一 30/30 全部通過的設定，平均成本也最低（468 條候選邊）。參數存放在 `experiments/best_params.json`，也是 `PlannerParams` 的預設值。

![規劃效率](figures/sweep_efficiency.png)

**圖 3.** 單因子掃描中的規劃成本（平均迭代次數）與平均路徑長度。

### 3.2 十個測試案例的最終路徑

| tc_01 cooktop | tc_02 stair | tc_03 desk | tc_04 lamp | tc_05 refrigerator |
|:---:|:---:|:---:|:---:|:---:|
| ![](figures/tc_01_run.png) | ![](figures/tc_02_run.png) | ![](figures/tc_03_run.png) | ![](figures/tc_04_run.png) | ![](figures/tc_05_run.png) |
| **tc_06 sofa** | **tc_07 rug** | **tc_08 rack** | **tc_09 door** | **tc_10 chair** |
| ![](figures/tc_06_run.png) | ![](figures/tc_07_run.png) | ![](figures/tc_08_run.png) | ![](figures/tc_09_run.png) | ![](figures/tc_10_run.png) |

**圖 4.** 驗證工具繪製的紀錄：灰 = 被拒絕的候選邊，黑 = 樹，紅線 = 宣告的路徑，青色點 = 起點，紅點 = 目標。限制區域在紀錄宣告 `containsGoal true` 時為綠色，否則為紅色；個人空間為紫色。

### 3.3 驗證結果總表（seed 0，最終參數）

| 案例 | 目標 | 候選邊 | 樹邊 | 拒絕 | F1* | F2* | F3* | 路徑邊數 | 路徑長 (m) | 最小 clr (m) | 結構 | 規則一致 | 碰撞 | 到目標距離 (m) | 區域/個人空間（獨立檢查） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|
| tc_01 | cooktop | 157 | 78 | 79 | 53 | 36 | 0 | 33 | 16.11 | 0.26 | PASS | PASS | 0 | 0.50 | PASS |
| tc_02 | stair | 401 | 118 | 283 | 277 | 7 | 0 | 44 | 21.25 | 0.26 | PASS | PASS | 0 | 0.41 | PASS |
| tc_03 | desk | 1960 | 900 | 1060 | 920 | 324 | 15 | 24 | 10.36 | 0.25 | PASS | PASS | 0 | 0.24 | PASS |
| tc_04 | lamp | 98 | 37 | 61 | 59 | 0 | 4 | 20 | 9.83 | 0.25 | PASS | PASS | 0 | 0.24 | PASS |
| tc_05 | refrigerator | 495 | 202 | 293 | 235 | 70 | 16 | 27 | 12.33 | 0.29 | PASS | PASS | 0 | 0.24 | PASS |
| tc_06 | sofa | 183 | 62 | 121 | 111 | 10 | 1 | 24 | 11.96 | 0.25 | PASS | PASS | 0 | 0.39 | PASS |
| tc_07 | rug | 2257 | 174 | 2083 | 2067 | 29 | 0 | 30 | 13.13 | 0.25 | PASS | PASS | 0 | 0.01 | PASS |
| tc_08 | rack | 273 | 135 | 138 | 98 | 28 | 19 | 20 | 9.53 | 0.25 | PASS | PASS | 0 | 0.27 | PASS |
| tc_09 | door | 2 | 2 | 0 | 0 | 0 | 0 | 2 | 0.58 | 0.32 | PASS | PASS | 0 | 0.23 | PASS |
| tc_10 | chair | 3 | 3 | 0 | 0 | 0 | 0 | 2 | 0.77 | 0.25 | PASS | PASS | 0 | 0.15 | PASS |

\* 一條被拒絕的邊可能同時違反多個條件，所以 F1～F3 加總可能大於拒絕數。「到目標距離」是驗證工具量測的、停止點到最近目標物件外框的水平距離（上限 1.00 m）。

**總結。**

- `pixi run -e habitat part2 --no-draw` 回報 *10 of 10 cases pass all four*。
- 驗證工具不檢查第 3、4 項評分標準，所以由 `experiments/check_constraints.py` 每 1 cm 取樣一次獨立重算。結果：沒有任何樹邊進入非目標區域或個人空間，紀錄沒有漏記任何交集，`containsGoal` 和命名在 10 份紀錄中都正確。
- 在 5,829 條紀錄的邊中，有 1 條邊解析法判定為「擦過區域角落」，連 1 cm 取樣都抓不到；用細 10,000 倍的取樣確認，這確實是交集。
- **穩健性：** 用 seed 0～4 重跑全部 10 個案例，50 次中有 49 次全部通過。例外是 tc_07 的 seed 1：有抵達地毯，但在異常冗長的搜尋（18,179 條候選邊）後記錄到 1 次碰撞。繳交的是 seed 0 的結果。

### 3.4 代表性案例討論

- **tc_01（cooktop）：目標在限制區域內。** 目標節點位於 `zone_kitchen` 內，所以該區域記錄為 `containsGoal true`（綠色），路徑最後幾段依 F2 合法進入。另外兩個區域仍然禁止進入，共有 36 條候選因此被拒絕。這正是區域規則的設計用意：只有任務需要時才允許進入。
- **tc_03（desk）：繞開人。** 人的蛋形範圍擋住客廳和書房之間較短的開口。樹先填滿客廳（900 條樹邊、1,960 條候選，第二大的搜尋），再經由南側走道進入書房。路徑長 10.4 m，直線距離約 5.4 m。個人空間只造成 15 次拒絕，多數拒絕是餐桌附近的 F1。
- **tc_07（rug）：起點區域狹窄。** 起點位於 clearance 0.37 m 的走廊，出口是全地圖最窄的通道（可行 θ 最大 0.26 m）。92% 的候選因 F1 被拒絕，搜尋需要 2,257 條候選；參數實驗和穩健性測試中記錄到碰撞的也是這個案例。因為地毯可通行，目標可以直接放在地毯上（距外框 0.01 m）。
- **tc_09 / tc_10（door、chair）：目標就在附近。** 門和椅子都在起點 1 m 內，一兩次延伸就連到目標。這兩個短案例主要測試紀錄結構和目標選擇：會選擇可到達、且不在人身後的最近一組椅子。
- **不尋常的路線。** RRT 的路徑不是最佳解，會鋸齒狀前進，可能比最短路徑長 1.5～2 倍（tc_02：21 m）。沒有做路徑平滑，因為每條路徑邊都必須是經過驗證並記錄的候選。開闊空間取樣也刻意讓路線穿過房間中央，而不是貼著牆走。
- **開發過程中的失敗。** Git 中第一版的歷史記錄了一路修正的問題：從牆縫跑出公寓、目標標註雜訊（tc_01 停在離 cooktop 1.29 m 處）、門楣封住門口、零星 door 點逼得 θ 只能設 0.15 m，以及因此在廚房中島和餐椅旁發生的碰撞。

---

## 4. 問答題（Questions）

### (a) RRT 的 Step Size 與 Sampling Bias 如何影響探索（exploration）與利用（exploitation）之間的平衡？

**Sampling Bias 直接決定兩者的比例。**

- 均勻取樣會把樹拉向面積最大的未探索 Voronoi 區域，這是探索。目標取樣會把離目標最近的節點直接往目標拉，這是利用。
- 沒有 bias 時，樹只能靠涵蓋整個空間才碰得到目標：可靠但慢（本實驗中 1,223 條候選）。
- 適中的 bias（0.05～0.20）在樹找到通往目標的走廊後就能很快結束搜尋（約 470～770 條候選）。
- 太高的 bias（0.50）讓規劃器變得貪婪：一直把同一個最近節點往同一面牆或同一個人延伸，這些候選都被拒絕（拒絕率 75%），而像 tc_03 那樣需要繞路的探索被延後，路徑也沒有因此變短。
- 本規劃器中相關的設計是「開闊空間取樣」，它直接改變探索的分布：在開闊房間多取樣，牆邊少取樣。

**Step Size 決定每次決策要投入多遠。**

- 大步長讓樹擴張得快，用很少的迭代就到達目標，也就是利用長距離直線移動。但長的候選邊在障礙物附近較容易違反 clearance 或區域檢查，也可能跳過開口，所以找窄道要依賴取樣。
- 小步長能細緻地在局部探索、鑽過狹窄空間，但需要多很多節點才能涵蓋整個公寓（0.10 m 需要 1,699 條候選，0.50 m 只要 468 條），路徑也更鋸齒。
- 在本地圖中，通道約寬 0.5～0.6 m，0.35～0.50 m 取得最佳平衡；0.75 m 因拒絕率上升而沒有更好。
- 兩個參數會交互作用：大步長配高 bias 會產生貪婪、貼牆的成長；小步長配低 bias 探索徹底但很慢。

### (b) 將本作業的室內導航流程應用到真實環境時，可能會遇到哪些挑戰？

- **感知品質。** 真實掃描有雜訊且不完整。本作業已看到誤標的點（櫃檯頂面標成 `floor`、零星 `door` 點）、牆面縫隙，以及懸空處和細椅腳的幾何缺失。玻璃、鏡子和深色表面常常完全掃不到。地圖因此必須保守，而在擁擠的居家環境中，保守的地圖可能找不到任何可行路徑。
- **2D 簡化。** 投影到平面會忽略懸空結構、不同高度的桌面、門檻、小台階、斜坡，以及低於高度範圍卻仍會擋住機器人的地面物品（例如電線、玩具）。
- **靜態世界假設。** 本流程只依固定地圖規劃一次。真實世界中人會移動、門會開關、椅子會被拉開，個人空間和限制區域都會隨時間改變。需要重新規劃、追蹤與預測，RDF 紀錄也需要加上時間戳記。
- **定位與控制誤差。** 即使在模擬中，微小的轉向截斷和 navmesh 滑動也會在地圖顯示有 0.2～0.3 m clearance 的地方造成碰撞。真實機器人還有里程計漂移、延遲和非完整約束，直線加急轉的 RRT 路徑可能無法照規劃執行，需要局部規劃器和速度限制。
- **語意對應與規格制定。** 像「the chair」這樣的目標在有多個實例時並不明確，標註也可能錯誤。限制區域和個人空間的形狀在這裡是人工指定的，實際上會隨情境、文化和人正在做的事而改變。
- **計算量與規模。** 對每個候選做一次 SHACL 驗證在這裡可以接受（每個約 1 ms，最多幾千個候選）。但在機器人電腦上做即時規劃、面對更大的地圖和更多規則時，需要增量驗證，或把規則編譯成程式碼。保留 RDF 搜尋紀錄也需要儲存空間，不過對事後稽核仍然很有價值。

---

## 附錄：重現方式

```bash
pixi run -e habitat process-map         # part1_output/map.npz
pixi run -e habitat part1               # part1_output/tc_XX/record.ttl（seed 0）
pixi run -e habitat part2 --no-draw     # 驗證工具：10/10 全部通過
.pixi/envs/habitat/bin/python experiments/check_constraints.py   # 獨立檢查第 3、4 項
.pixi/envs/habitat/bin/python experiments/param_sweep.py --stage oat --seeds 5   # 參數實驗
.pixi/envs/habitat/bin/python experiments/param_sweep.py --stage grid --seeds 10
.pixi/envs/habitat/bin/python experiments/param_sweep.py --analyze
.pixi/envs/habitat/bin/python experiments/robustness.py         # 全部案例 seed 0～4
.pixi/envs/habitat/bin/python experiments/class_filter_stats.py # 表 1
.pixi/envs/habitat/bin/python experiments/audit_compliance.py   # 第 3～5 章共 42 項檢查
```

`experiments/audit_compliance.py` 會針對實際繳交的檔案，檢查第 3～5 章所有能用程式驗證的規範，包括：

- 老師提供的 schema、structure 規則與驗證工具沒有被修改；
- 地圖陣列對齊、保留原始顏色、包含所有目標類別；
- 用人工造的邊測試 F1～F3 的判斷都正確（包含 clearance 剛好等於 θ 的情況）；
- 每份 record 內容完整：型別明確標示、名稱等於 id、每個區域一個 `containsGoal`、根節點在題目給的起點、路徑是一條結束於目標節點的有效鏈，且記錄的決策與規則一致；
- record 可以逐位元組重現；
- 繳交檔案的目錄結構完整。

42 項檢查全部通過。

Git 歷程：`v1-baseline`（第一版完整實作）、參數實驗結果的 commit、採用最佳參數的 commit，以及 `final-run`。
