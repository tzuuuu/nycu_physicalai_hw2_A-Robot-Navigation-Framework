# Homework 2: A Robot Navigation Framework

Student ID: 114753116

Name: Li-Tzu, Ku 辜麗慈

Graduate Institute of Computer Science\
Second year master’s student

## Abstract

This assignment asks a robot to walk to a named object in the Replica apartment_0 scene while respecting three constraints: keep a safe distance from obstacles, stay out of restricted zones that are not relevant to the task, and do not enter any person's personal space.

The pipeline has three parts. The first part filters the semantic 3D point cloud into a 2D obstacle map (Task 1). The second part writes the three constraints as SHACL rules (Task 2). The third part runs RRT on the map: every candidate edge is first measured for its clearance from obstacles and for whether it enters a restricted zone or a personal space; the measurements are written as RDF, and the SHACL rules then decide whether the edge may join the search tree (Task 3).

A parameter study on tc_01 to tc_03 compared the step size, the goal bias and the clearance threshold θ, and selected a step size of 0.50 m, a goal bias of 0.10 and θ = 0.25 m. With these parameters, all 10 test cases pass the four checks of the provided verifier. An independent re-computation of restricted-zone and personal-space intersections also finds no violation in any of the 10 cases.

## 1. Map Processing

### 1.1 Filtering Strategy

The raw point cloud contains the whole apartment scan, and many of its points cannot block the robot: the floor, the ceiling, wall cabinets above the robot's head, and scattered noise points. If all of them were treated as obstacles, passages on the map would be falsely closed and RRT would find no path. The goal of Task 1 is therefore to keep only the points the robot can actually hit.

The point cloud holds 126,700 points, in metres, with the y axis pointing up. The floor height is taken as the median of the `floor` points, about y = −1.56 m; the ceiling is at about 0.95 m. Filtering runs in four steps and keeps 47,900 points. The implementation is in `part1_planning/map_processor.py`, lines 34–90 (below the TODO).

#### Step 1: Remove by Class

This step removes classes that are clearly not obstacles: `ceiling`, and 1,267 black points that carry no semantic label.

The `floor` class needs special handling. The scan also labels some kitchen counters and cabinet tops (at about −0.7 m) as `floor`. Removing the whole class would open a non-existent gap next to the counter, which is exactly where the first version of the robot collided with it. Only `floor` points within 0.30 m above the floor are therefore removed; higher `floor` points are kept as obstacles.

#### Step 2: Restrict the Height Range

The robot can only hit objects that overlap its own height. This step keeps only points between 0.10 m and 1.50 m above the floor, where 1.50 m is the height of the Habitat agent.

Wall cabinets, ceiling lamps and door lintels above this range are removed. Removing the lintels matters most: a lintel lies directly above a doorway, and once projected onto the 2D plane it would close every doorway.

#### Step 3: Keep Goal Objects That Lie on the Floor

Some goal objects lie on the floor themselves, such as the `rug` of tc_07. Under the 0.10 m lower bound of Step 2 the whole rug would disappear and the planner could not find the goal.

For the 10 goal classes (read from `testcases.json`), the 0.10 m lower bound is therefore dropped, but the 1.50 m upper bound still applies, so that the lintels of the goal class `door` do not close the doorways again.

#### Step 4: Remove Isolated Noise Points

This step removes scattered points so that they do not form non-existent obstacles in open space. Each point is projected onto the 500 × 500 grid, the points in its 5 × 5 pixel neighbourhood are counted, and the point is removed if the count is below 4.

This filter applies to all classes, including the goal classes. The first version exempted the goal classes, so a few stray `door` points in open space survived and made wide passages look narrow. Because a path must stay θ away from obstacles, narrower passages forced a lower θ, and the robot then hit furniture in Habitat. After filtering every class, the narrowest point between start and goal in tc_03, tc_04 and tc_08 recovered from 0.17 m to 0.29 m.

Real objects form dense point clusters and are not removed by this step; for example, the `cooktop`, with only 132 points, still keeps 130 after filtering.

```python
# part1_planning/map_processor.py, lines 57–90 (excerpt)
floor_y = float(np.median(y[floor_mask]))
# MISLABELED_FLOOR_M = 0.30, FLOOR_MARGIN_M = 0.10, ROBOT_HEIGHT_M = 1.50
real_floor = floor_mask & (y < floor_y + MISLABELED_FLOOR_M)
structural = real_floor | is_class("ceiling") | unknown
in_band = (y > floor_y + FLOOR_MARGIN_M) & (y < floor_y + ROBOT_HEIGHT_M)
keep = ~structural & (in_band | (goal_mask & below_ceiling))
np.add.at(counts, (pz[keep], px[keep]), 1)
window = uniform_filter(counts, size=5, mode="constant") * 25
dense = np.rint(window)[pz, px] >= 4
keep &= dense
coords, colors = coords[keep], colors[keep]
```

| Raw point cloud | Filtered map (map.npz) | Interior and open space |
|:---:|:---:|:---:|
| ![Raw point cloud](figures/map_raw.png) | ![Filtered map](figures/map_clean.png) | ![Interior](figures/map_interior.png) |

**Figure 1.** Left: top-down projection of the raw point cloud. Middle: the filtered obstacle map (`part1_output/map.npz`). Right: the interior estimated by the planner (light green) and the open space with clearance ≥ 0.40 m (dark green); both are explained in Section 2.3.2.

#### Effect of Each Step on Each Class

To confirm that filtering does not remove important objects, `experiments/class_filter_stats.py` repeats every step with the same parameters and counts the points removed from each class (Table 1). The full table of all 45 classes is stored in `experiments/results/class_filter_stats.md`.

**Table 1.** Points removed from each class by each filtering step (★ = goal class of a test case)

| Class | Raw | By class | Too low | Too high | Isolated | Kept | Kept % |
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
| (unlabelled) | 1267 | 1267 | 0 | 0 | 0 | 0 | 0% |
| sofa ★ | 1182 | 0 | 0 | 0 | 16 | 1166 | 99% |
| refrigerator ★ | 861 | 0 | 0 | 195 | 4 | 662 | 77% |
| stair ★ | 816 | 0 | 0 | 0 | 50 | 766 | 94% |
| mat | 393 | 0 | 364 | 0 | 0 | 29 | 7% |
| desk ★ | 380 | 0 | 0 | 0 | 31 | 349 | 92% |
| lamp ★ | 376 | 0 | 0 | 222 | 1 | 153 | 41% |
| rack ★ | 259 | 0 | 0 | 6 | 7 | 246 | 95% |
| cooktop ★ | 132 | 0 | 0 | 0 | 2 | 130 | 98% |
| 25 other classes | 8639 | 0 | 123 | 1567 | 41 | 6908 | 80% |
| **Total** | **126700** | **47589** | **2345** | **28481** | **385** | **47900** | **38%** |

Table 1 shows the following:

- The height upper bound removes the most points, 28,481 in total, almost all of them the parts of walls, windows, blinds and wall cabinets above the robot's height. The walls still keep 17,349 points, and every room outline is preserved.
- The isolated-point filter removes only 385 points, about 0.3% of the total, so real furniture does not become sparse.
- All 10 goal classes are kept. The lowest keep rates belong to `lamp` (41%) and `door` (67%); the removed points are ceiling lamps and door lintels respectively, while floor lamps and door leaves remain on the map.
- The 402 `floor` points that remain lie 0.30 m to 1.33 m above the floor. They are exactly the mislabelled counters and cabinet tops and must be treated as obstacles.

### 1.2 Map Defects and Limitations That Affect Planning

The filtered map still carries problems that come from the scan itself. The following describes how each problem affects planning and how the planner handles it.

#### Sparse Walls with Gaps

The scanned walls are not continuous surfaces but rows of scattered points, and some gaps between them are wider than 2θ. The first version of RRT therefore grew through the wall gaps out of the apartment and spent many iterations exploring outside.

To solve this, the planner first estimates the interior of the apartment from the map and samples and extends only inside it. The estimation method is described in Section 2.3.2.

#### Noisy Semantic Labels

Some points labelled `cooktop` or `refrigerator` lie several metres away from the real object. The first version selected the goal from all points of the class and, in tc_01, stopped 1.29 m from the cooktop, beyond the 1.0 m arrival criterion.

Before selecting a goal, the planner now groups the points of the class into clusters and uses only clusters large enough to represent the real object. The method is described in Section 2.3.4.

#### Scan Underestimates Some Objects

The overhanging top of the kitchen island and the legs of the dining chairs are smaller in the scan than in the actual Habitat model. To find the cause of the collisions, the Habitat navmesh was overlaid on the map for comparison (for analysis only, never for planning). Collisions happened at places where the map still showed about 0.3 m of clearance.

This is the main reason θ cannot be set close to the 0.10 m agent radius (Section 2.4), and the reason the planner biases its sampling towards open space (Section 2.3.2).

#### Rugs

The `rug` must stay on the map to serve as the goal of tc_07, yet the robot can drive straight over it. If the rug were an obstacle, the goal could only be placed on its edge and routes across the living room would be blocked.

The planner therefore excludes the floor-level `rug` and `mat` from the obstacles when computing clearance (`rrt_planner.py`, line 25 and lines 76–80).

## 2. Planning Pipeline

The assignment handout already defines obstacle clearance, restricted zones and personal space, as well as the RDF vocabulary and record format. This chapter does not repeat those definitions; it explains what was implemented in the three TODOs and why. Line numbers refer to commit `1a31a0a`.

### 2.1 Code Structure and TODO Mapping

Table 2 lists the three TODOs and where they are implemented. Task 3 involves the most code, so it lives in a separate module, `part1_planning/rrt_planner.py`, and the TODO in `main.py` only calls it. The parameter-study scripts can then use exactly the same planner as the submitted run, and the `main()` structure provided by the course stays unchanged.

**Table 2.** TODO locations and their implementation

| Task | TODO location | Implementation | Content |
|---|---|---|---|
| Task 1 | `map_processor.py`, line 22 | Same file, lines 34–90 | Point-cloud filtering (Chapter 1) |
| Task 2 | `ontology/rules.ttl`, line 6 | Same file, lines 12–56 | SHACL feasibility rules (Section 2.2) |
| Task 3 | `main.py`, line 39 | Same file, lines 60–87, calling `rrt_planner.py` | RRT, measurements, RDF record (Section 2.3) |

### 2.2 Task 2: SHACL Rule Design

The rule file `ontology/rules.ttl` declares `hw2:FeasibleEdgeShape`, which checks three conditions, F1 to F3, on every `hw2:Edge`. The design and rationale of each condition are as follows.

```turtle
# ontology/rules.ttl, lines 20–56 (excerpt, sh:message omitted)
hw2:FeasibleEdgeShape a sh:NodeShape ;
    sh:targetClass hw2:Edge ;
    sh:property [                                   # F1
        sh:path hw2:obstacleClearance ; sh:datatype xsd:double ;
        sh:minCount 1 ; sh:maxCount 1 ;
        sh:minInclusive "0.25"^^xsd:double ] ;
    sh:property [                                   # F2
        sh:path hw2:entersRestrictedZone ;
        sh:class hw2:RestrictedZone ; sh:node hw2:GoalZoneShape ] ;
    sh:property [                                   # F3
        sh:path hw2:entersPersonalSpace ; sh:maxCount 0 ] .
hw2:GoalZoneShape a sh:NodeShape ;
    sh:property [ sh:path hw2:containsGoal ; sh:hasValue true ] .
```

#### F1: Obstacle Clearance

Every edge must have exactly one `obstacleClearance` value, and it must not be smaller than the threshold θ. The threshold is written as `"0.25"^^xsd:double`, the same datatype the planner writes into the record; an unquoted 0.25 would be read by Turtle as an `xsd:decimal`, and the `sh:datatype` check would no longer match the record.

θ is set in this file only. The planner reads θ from here at start-up (`rrt_planner.py`, lines 52–64), so the Python measurements and the SHACL decision always use the same threshold, and changing θ requires editing a single place.

#### F2: Restricted Zones

Every zone an edge enters must be a `RestrictedZone`, and its `containsGoal` must be `true`. This check is factored into a helper shape, `hw2:GoalZoneShape`, which `sh:node` applies to every zone entered.

The benefit of this design is that an edge entering no zone satisfies the rule without special handling, and a zone may be entered only when the task requires it, for example when the goal itself lies in the kitchen.

#### F3: Personal Space

An edge may not have any `entersPersonalSpace` link, expressed with `sh:maxCount 0`.

### 2.3 Task 3: RRT Planner

The planner is divided into the following eight modules. The first seven are in `part1_planning/rrt_planner.py`, and the last one is the wiring in `main.py`. Each module is described by the problem it solves, followed by the method and its location in the code.

#### 2.3.1 Parameters and Threshold (Lines 24–64)

All tunable parameters are collected in `PlannerParams` (lines 38–49), whose defaults are the best combination found in the parameter study:

- step size 0.50 m: the maximum distance of one extension;
- goal bias 0.10: the probability of using the goal itself as the sample;
- iteration limit 20,000;
- open-space sampling probability 0.5 (see Section 2.3.2);
- sampling interval of 1 cm along an edge when measuring clearance.

Lines 24–31 also define several map constants: the classes the robot can drive over (`rug`, `mat`), the 0.5 m radius used to estimate the interior, and the 0.40 m open-space threshold. θ is not hard-coded here; `clearance_threshold_from_rules` (lines 52–64) reads it from `rules.ttl`.

#### 2.3.2 Planning Map: Obstacles, Interior and Sampling (Lines 65–169)

`PlanningMap` turns `map.npz` into the data the planner needs. It has four parts.

##### Obstacle Set

`map.npz` stores only pixel coordinates, so each pixel centre is first converted back to world coordinates; the drivable `rug` and `mat` are excluded, and the remaining points are stored in a KD-tree, which gives fast queries of the distance from any point to the nearest obstacle (lines 68–80). The clearance of every grid-cell centre is also precomputed (lines 82–93) for goal selection and sampling.

##### Interior

To keep RRT from growing out of the apartment through wall gaps, `_interior_mask` (lines 95–110) estimates the interior as follows:

1. Dilate the obstacles by 0.5 m, which closes wall gaps narrower than 1 m;
2. Flood-fill from the map border; the filled region is the exterior;
3. Dilate the exterior by 0.5 m to undo the dilation of step 1; the remaining region is the interior.

The result is the light-green region in Figure 1 (right).

##### Sampling Biased Towards Open Space

`sample_interior` (lines 117–127) generates random samples. Normally it samples uniformly inside the interior, but with probability one half it samples only from open space, that is, grid cells with clearance ≥ 0.40 m (the dark-green region in Figure 1, right).

The reason is that the scan underestimates some furniture (Section 1.2). Keeping most tree nodes in the middle of rooms, away from walls and furniture, reduces the chance of a real collision in Habitat. Narrow passages remain reachable: when the tree extends towards distant samples, it still creates nodes around doorways.

##### Goal-Object Points

`class_points` (lines 129–150) returns the map points of a class and handles the label noise described in Section 1.2. The points are drawn onto the grid and slightly dilated, grouped by connected components, and only clusters with at least 25% of the largest cluster's points and at least 15 points are kept, as they represent the real object.

#### 2.3.3 Measuring Candidate Edges (Lines 156–282 and 464–469)

Each candidate edge is measured for three properties, matching F1 to F3. `measure_edge` (lines 464–469) calls the following three computations in turn.

##### Obstacle Clearance

The obstacle set is the KD-tree built in Section 2.3.2. `edge_clearance` (lines 156–169) takes a point every 1 cm along the edge, queries the distance from each point to the nearest obstacle, and takes the minimum.

Because gaps remain between the sample points, the true minimum distance can be smaller than the measured value by at most half a sampling interval. The recorded value is therefore reduced by 0.5 cm, which guarantees that the clearance in the record never overestimates the real distance. For an edge from $a$ to $b$ with sampling interval $\Delta = 0.01$ m, the recorded clearance is

$$c(e) = \max\left(0,\; \min_{k = 0, \dots, n} \; \min_{o \in O} \lVert p_k - o \rVert - \frac{\Delta}{2}\right), \qquad p_k = a + \frac{k}{n}(b - a), \qquad n = \left\lceil \frac{\lVert b - a \rVert}{\Delta} \right\rceil$$

##### Restricted Zones

Restricted zones are tested exactly, without sampling. An edge enters a zone if either of the following holds:

- either endpoint lies inside the polygon or exactly on its boundary (`point_in_polygon`, lines 193–208, ray casting);
- the edge intersects any side of the polygon, including touching at a single point or overlapping collinearly (`segments_intersect`, lines 179–190).

Both tests are combined in `segment_enters_polygon` (lines 231–237). Every zone entered is recorded as `hw2:entersRestrictedZone`.

##### Personal Space

A personal space is an egg shape that differs in front of and behind the person, and it is also tested exactly (`segment_enters_personal_space`, lines 249–282):

1. Transform the edge into the person's frame and parameterise positions along the edge by $t \in [0, 1]$; the forward coordinate $\alpha$ and the lateral coordinate $\beta$ are then linear functions of $t$:

    $$\alpha(t) = \alpha_0 + \alpha_1 t, \qquad \beta(t) = \beta_0 + \beta_1 t$$

2. Split the edge at $\alpha = 0$ (directly beside the person) into a front piece and a back piece; each piece uses only one radius, $\rho = f$ in front of the person or $\rho = b$ behind.
3. On each piece $[t_{lo}, t_{hi}]$, the egg test is a quadratic function of $t$, so its minimum over the interval can be computed directly from the vertex:

    $$g(t) = \left(\frac{\alpha(t)}{\rho}\right)^2 + \left(\frac{\beta(t)}{s}\right)^2 = A t^2 + B t + C, \qquad t^{*} = \min\left(\max\left(-\frac{B}{2A},\, t_{lo}\right),\, t_{hi}\right)$$

4. If $\min\{g(t_{lo}),\, g(t_{hi}),\, g(t^{*})\} \le 1$ on any piece, the edge enters the personal space.

This method cannot miss an edge that only grazes the edge of the egg because of a sampling interval.

#### 2.3.4 Semantic Goal Selection (Lines 283–361)

RRT needs a concrete goal point, but a test case only names the goal class (for example `sofa`). `select_goal` finds a suitable stopping position near the goal object in the following steps:

1. Find all candidate grid cells that are inside the interior, have clearance ≥ θ + 0.05 m, lie in no personal space, and are within 0.55 m of the goal object (using only the clusters filtered in Section 2.3.2).
2. Sort them by distance to the object; between similar distances, slightly prefer positions closer to the start.
3. Check in order whether each candidate is reachable from the start and choose the first reachable one. Reachability is tested by connected components on the grid: only cells with enough clearance are passable, and personal spaces and restricted zones that do not contain the candidate are avoided.
4. The passage width in step 3 is tried as θ + 0.10 m, then θ + 0.05 m, then θ. A goal that can only be reached through a very narrow passage is therefore chosen only when there is no other option.

Steps 3 and 4 were added for tc_06. Its goal originally fell into a corner that RRT could not enter even after 20,000 iterations; in the final version, tc_06 finds a path after only 183 candidate edges.

The whole selection uses only the point cloud and the map and never uses any information from Habitat.

#### 2.3.5 SHACL Validation (Lines 392–413)

For every candidate edge, `candidate_graph` (lines 392–407) builds a small RDF graph that contains only this edge:

- the edge's type and `obstacleClearance`;
- the zones and personal spaces it enters;
- the types and `containsGoal` of the referenced zones, and the types of the referenced people.

`shacl_accepts` (lines 410–413) then calls `pyshacl.validate` with `rules.ttl` to decide whether the edge may join the tree. Acceptance is decided entirely by SHACL, and the planner makes no decision of its own, so the decisions in the record are always consistent with the rules.

#### 2.3.6 RRT Main Loop (Lines 472–572)

`plan_rrt` is the core of the search. Each iteration performs the following steps:

1. **Sample** (lines 515–518): with probability equal to the goal bias, take the goal point; otherwise call `sample_interior`. Every random choice comes from the `rng` passed in by `main.py`.
2. **Find the nearest node and extend** (lines 519–526): find the tree node nearest to the sample and move towards the sample by at most one step size to obtain a new endpoint.
3. **Interior check** (lines 529–530): if the new endpoint lies outside, discard this sample without creating a candidate edge.
4. **Create and validate the candidate edge** (lines 533–540): the inner function `propose` (lines 496–511) creates the endpoint, measures the edge and runs SHACL validation. Every candidate edge is recorded whether or not it passes; only accepted edges join the tree and become starting points for later extensions.
5. **Try to connect to the goal** (lines 541–544): if the new node is within one step size of the goal, create a candidate edge directly to the goal node, validated in the same way.
6. **Trace back the path** (lines 546–552): as soon as an edge to the goal is accepted, the search stops and the path is traced from the goal node back to the start through the parent nodes.

```python
# rrt_planner.py, lines 514–544 (excerpt)
for iterations in range(1, params.max_iterations + 1):
    if rng.random() < params.goal_bias:
        sample = goal_xy
    else:
        sample = pmap.sample_interior(rng, params.open_space_bias)
    k = argmin(|tree_xy - sample|)
    step = min(params.step_size_m, dists[k])
    new_xy = near_xy + (sample - near_xy) * (step / dists[k])
    if not pmap.is_interior(new_xy): continue
    cand = propose(near_id, new_xy)
    if cand.accepted and |new_xy - goal_xy| <= params.step_size_m:
        if propose(cand.end, None, result.goal).accepted:
            reached = True
            break
```

The path is not smoothed afterwards, because the assignment requires every path edge to be a validated and recorded candidate edge.

#### 2.3.7 Writing the Search Record (Lines 416–463)

`build_record` writes the whole search into `record.ttl` in the format required by the assignment: all nodes, all candidate edges (including rejected ones), the tree-edge and path-edge markers, and the `containsGoal` of every restricted zone. A record is also written when the search fails; it simply contains no path edge.

#### 2.3.8 Wiring in main.py (main.py, Lines 60–87)

The TODO block in `main.py` does the following in order:

1. For the first case, load the map and `rules.ttl` and read θ from the rules; later cases reuse them without reloading (lines 73–77).
2. Call `plan_rrt` with the `rng` that the starter code creates for each case (line 79).
3. Write the result to `record.ttl` and print the iteration count, the number of candidate edges and the path length (lines 83–87).

Because every random choice comes from the fixed-seed `rng`, re-running `pixi run -e habitat part1` produces the same 10 records byte for byte. If the map contains no point of the goal class or no usable goal position, planning cannot start; the program prints the reason and writes no record. This does not happen in any of the 10 test cases.

### 2.4 Choice of the Clearance Threshold: θ = 0.25 m

θ sets the minimum distance between the path and the obstacles. If θ is too small, the robot scrapes furniture; if it is too large, narrow corridors and doorways become impassable. The final choice is 0.25 m, for the following reasons.

#### Lower Bound: Robot Size and Map Error

The Habitat agent is a cylinder with a radius of 0.10 m, so θ must be larger than 0.10 m. In addition, Section 1.2 showed that the scan underestimates some furniture, which calls for an extra safety margin.

#### Upper Bound: The Narrowest Required Passage on the Map

On the final map, ignoring people and restricted zones, the narrowest passage between start and goal allows θ of at most 0.26 m (tc_07) and 0.29 m (tc_03, tc_04, tc_08). With a larger θ, these cases cannot find any path.

#### Confirmation by the Parameter Study

The results of Section 3.1 fall in the same range: with θ ≤ 0.20 m, paths graze incompletely scanned furniture and only 40–67% of the runs are collision-free; with θ = 0.30 m, one third of the runs cannot get through the corridors; with θ = 0.35 m, no run succeeds.

Taking these three points together, 0.25 m is the largest threshold that keeps every case reachable, and it leaves a safety margin of 0.15 m beyond the agent radius.

## 3. Results and Discussion

### 3.1 Parameter Study (tc_01 to tc_03)

RRT results depend on randomness, and the same parameters can give a different path with a different seed. The parameter study therefore aims not only to find the best-performing parameters but also to confirm that they are stable across seeds.

#### Experimental Design

The study has two stages. The script is `experiments/param_sweep.py`, and the raw data are stored in `experiments/results/sweep/`.

The first stage is a one-factor-at-a-time sweep. Centred on the first-version parameters (step size 0.25 m, goal bias 0.10, θ 0.25 m), one parameter was changed at a time, with seeds 0–4 on each of tc_01 to tc_03, for 225 runs in total:

- Step size: 0.10, 0.15, 0.25, 0.35, 0.50, 0.75 m
- Goal bias: 0, 0.05, 0.10, 0.20, 0.30, 0.50
- θ: 0.15, 0.20, 0.25, 0.30, 0.35 m

The second stage is a confirmation experiment. The first stage showed θ = 0.25 m to be the most suitable, while the step size and the goal bias each had several values with similar performance. θ was therefore fixed at 0.25 m, and the 6 combinations of step size ∈ {0.35, 0.50} and goal bias ∈ {0.05, 0.10, 0.20} were compared with seeds 0–9 each, for 180 runs in total.

Every run uses the same seeding rule as `main.py`, so each one can be reproduced. Each run checks the following:

- whether a path is found;
- the verifier's structure check and SHACL consistency check;
- the number of collisions and the arrival distance when the path is driven with the Habitat navigator provided by the course;
- violations of restricted zones or personal spaces, checked independently by dense sampling;
- search cost: iterations, candidate edges, rejection rate and path length.

#### Results

![One-factor sweep](figures/sweep_oat.png)

**Figure 2.** One-factor-at-a-time sweep on tc_01 to tc_03; each point is the mean of 15 runs. The left axis shows rates and the right axis the mean number of candidate edges.

**Table 3.** Parameter-study results (sorted by all-pass rate and mean candidate edges; the selected parameters are in bold)

| Step (m) | Bias | θ (m) | Runs | Success | No collision | All pass | Candidates, mean (std) | Rejected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | **0.10** | **0.25** | **30** | **1.00** | **1.00** | **1.00** | **468 (611)** | **58%** |
| 0.75 | 0.10 | 0.25 | 15 | 1.00 | 1.00 | 1.00 | 511 (621) | 60% |
| 0.35 | 0.20 | 0.25 | 30 | 1.00 | 1.00 | 1.00 | 582 (415) | 63% |
| 0.50 | 0.05 | 0.25 | 30 | 1.00 | 1.00 | 1.00 | 602 (635) | 59% |
| 0.35 | 0.10 | 0.25 | 30 | 1.00 | 0.97 | 0.97 | 515 (257) | 57% |
| 0.50 | 0.20 | 0.25 | 30 | 1.00 | 0.93 | 0.93 | 665 (995) | 64% |
| 0.25 (v1) | 0.10 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 929 (350) | 57% |
| 0.10 | 0.10 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 1699 (626) | 53% |
| 0.25 | 0.00 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 1223 (877) | 49% |
| 0.25 | 0.50 | 0.25 | 15 | 1.00 | 0.93 | 0.93 | 1179 (527) | 75% |
| 0.25 | 0.10 | 0.20 | 15 | 1.00 | 0.67 | 0.67 | 840 (282) | 55% |
| 0.25 | 0.10 | 0.15 | 15 | 1.00 | 0.40 | 0.40 | 739 (511) | 52% |
| 0.25 | 0.10 | 0.30 | 15 | 0.67 | 0.67 | 0.67 | 7155 (9084) | 61% |
| 0.25 | 0.10 | 0.35 | 15 | 0.00 | – | 0.00 | – | – |

No setting in the table produced a restricted-zone or personal-space violation or a SHACL inconsistency, so those two columns are omitted. With θ = 0.35 m, every run reached the iteration limit without finding a path, so no cost is reported. The mean path length lies between 15.4 m and 16.4 m for most settings; only θ = 0.30 m rises to 18.5 m because of detours.

#### Observations

##### Step Size Mainly Affects Search Efficiency

The smaller the step size, the more the tree must grow to reach the goal. Halving the step from 0.25 m to 0.10 m almost doubles the number of candidate edges (929 → 1,699); steps of 0.35–0.75 m need only about half as many as 0.25 m.

Large steps also collide less, because the path turns fewer times and each node lies farther from the obstacle that blocked the previous extension. The benefit stops growing at 0.75 m, however: long candidate edges near walls are rejected more often, and the rejection rate rises to 60%.

##### Goal Bias Has a U-Shaped Effect on Search Cost

A goal bias that is too low or too high both increase the search cost. With a goal bias of 0, the tree reaches the goal only by chance through random expansion and needs 1,223 candidate edges; values between 0.05 and 0.20 perform best.

With a goal bias of 0.50, the tree keeps extending straight towards the goal and repeatedly runs into the wall between start and goal; 75% of the candidate edges are rejected, and the cost rises again.

##### θ Determines Both Safety and Feasibility

The smaller θ is, the more likely a collision in Habitat; the larger θ is, the more likely a narrow passage cannot be crossed. The trade-off is explained in Section 2.4.

##### SHACL Keeps the Constraints Independent of the Parameters

No parameter setting produced a restricted-zone or personal-space violation. Because every candidate edge is checked by the SHACL rules, the parameters affect only search efficiency and collisions, not whether the rules are respected.

##### Large Variation Between Seeds

For the same parameters, the standard deviation of the candidate-edge count is roughly as large as its mean. In other words, a single seed cannot tell whether a parameter setting is good, which is why the second stage used 10 seeds to confirm stability.

#### Selected Parameters

The final choice is **step size 0.50 m, goal bias 0.10, θ = 0.25 m**.

This combination was chosen because, in the second-stage confirmation experiment, it is the only one that passes every check on all 10 seeds and 3 cases (30 runs in total), and it also needs the fewest candidate edges on average (468).

The settings kept fixed are an open-space sampling probability of 0.5, an iteration limit of 20,000 and seed 0. The selected parameters are recorded in `experiments/best_params.json` and are also the defaults of `PlannerParams`.

![Planning efficiency](figures/sweep_efficiency.png)

**Figure 3.** Planning cost (mean iterations) and mean path length in the one-factor-at-a-time sweep.

### 3.2 Final Routes of the Ten Test Cases

Figure 4 shows the search and the final path that the verifier draws from each record.

| tc_01 cooktop | tc_02 stair |
|:---:|:---:|
| ![tc_01](figures/tc_01_run.png) | ![tc_02](figures/tc_02_run.png) |
| **tc_03 desk** | **tc_04 lamp** |
| ![tc_03](figures/tc_03_run.png) | ![tc_04](figures/tc_04_run.png) |
| **tc_05 refrigerator** | **tc_06 sofa** |
| ![tc_05](figures/tc_05_run.png) | ![tc_06](figures/tc_06_run.png) |
| **tc_07 rug** | **tc_08 rack** |
| ![tc_07](figures/tc_07_run.png) | ![tc_08](figures/tc_08_run.png) |
| **tc_09 door** | **tc_10 chair** |
| ![tc_09](figures/tc_09_run.png) | ![tc_10](figures/tc_10_run.png) |

**Figure 4.** Search records of the ten test cases. Grey: rejected candidate edges; black: search tree; red line: final path; cyan dot: start; red dot: goal. A restricted zone is green when the record declares `containsGoal true` and red otherwise; purple marks personal spaces.

### 3.3 Verification Results (Seed 0, Final Parameters)

#### Search Statistics

Table 4 lists the size of each search and which conditions the rejected candidate edges violated (Cand. = candidate edges, Tree = tree edges, Rej. = rejected edges, Min clr. = minimum clearance along the path).

**Table 4.** Search statistics per case

| Case | Goal | Cand. | Tree | Rej. | F1 | F2 | F3 | Path edges | Length (m) | Min clr. (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tc_01 | cooktop | 157 | 78 | 79 | 53 | 36 | 0 | 33 | 16.11 | 0.26 |
| tc_02 | stair | 401 | 118 | 283 | 277 | 7 | 0 | 44 | 21.25 | 0.26 |
| tc_03 | desk | 1960 | 900 | 1060 | 920 | 324 | 15 | 24 | 10.36 | 0.25 |
| tc_04 | lamp | 98 | 37 | 61 | 59 | 0 | 4 | 20 | 9.83 | 0.25 |
| tc_05 | refrigerator | 495 | 202 | 293 | 235 | 70 | 16 | 27 | 12.33 | 0.29 |
| tc_06 | sofa | 183 | 62 | 121 | 111 | 10 | 1 | 24 | 11.96 | 0.25 |
| tc_07 | rug | 2257 | 174 | 2083 | 2067 | 29 | 0 | 30 | 13.13 | 0.25 |
| tc_08 | rack | 273 | 135 | 138 | 98 | 28 | 19 | 20 | 9.53 | 0.25 |
| tc_09 | door | 2 | 2 | 0 | 0 | 0 | 0 | 2 | 0.58 | 0.32 |
| tc_10 | chair | 3 | 3 | 0 | 0 | 0 | 0 | 2 | 0.77 | 0.25 |

A rejected edge can violate several conditions at once, so F1 to F3 can add up to more than the number of rejections.

#### Verifier Results

Table 5 shows the output of `pixi run -e habitat part2 --no-draw`; the last column is the independent check described in the next subsection. The verifier reports that all 10 cases pass all four checks.

**Table 5.** Verification results per case

| Case | Goal | Structure | Rule consistency | Collisions | Distance to goal (m) | Zones and personal space (independent check) |
|---|---|:---:|:---:|---:|---:|:---:|
| tc_01 | cooktop | PASS | PASS | 0 | 0.50 | PASS |
| tc_02 | stair | PASS | PASS | 0 | 0.41 | PASS |
| tc_03 | desk | PASS | PASS | 0 | 0.24 | PASS |
| tc_04 | lamp | PASS | PASS | 0 | 0.24 | PASS |
| tc_05 | refrigerator | PASS | PASS | 0 | 0.24 | PASS |
| tc_06 | sofa | PASS | PASS | 0 | 0.39 | PASS |
| tc_07 | rug | PASS | PASS | 0 | 0.01 | PASS |
| tc_08 | rack | PASS | PASS | 0 | 0.27 | PASS |
| tc_09 | door | PASS | PASS | 0 | 0.23 | PASS |
| tc_10 | chair | PASS | PASS | 0 | 0.15 | PASS |

"Distance to goal" is the horizontal distance, measured by the verifier, from the stopping point to the bounding box of the nearest goal object; the pass limit is 1.00 m.

#### Independent Check of Restricted Zones and Personal Spaces

The verifier does not check grading items 3 and 4 (correctness of restricted zones and personal spaces), so they were re-computed independently with `experiments/check_constraints.py`. This script does not use the planner's exact computation; instead, it takes a point every 1 cm along each edge and tests each point against the zones and eggs.

The check shows that no tree edge enters a non-goal zone or a personal space, that the records miss no intersection, and that `containsGoal` and naming are correct in all 10 records.

Among all 5,829 recorded edges, only one gives a different result: the planner reports that it grazes the corner of a zone, but 1 cm sampling does not detect it. Sampling 10,000 times more finely confirms that the intersection is real, so the planner's exact computation is correct.

#### Robustness Across Seeds

To confirm that the results do not depend on a lucky seed, each of the 10 cases was re-run with seeds 0–4 (`experiments/robustness.py`).

49 of the 50 runs pass every check. The only exception is tc_07 with seed 1: the robot does reach the rug, but this search runs unusually long (18,179 candidate edges) and records one collision on the way. The start of tc_07 lies in the narrowest corridor of the map (Section 3.4), and this failure is consistent with that property. The submitted version uses seed 0.

### 3.4 Discussion of Representative Cases

#### tc_01 (cooktop): Goal Inside a Restricted Zone

The goal node of tc_01 lies inside `zone_kitchen`, so the record declares `containsGoal` as `true` for that zone (the green zone in Figure 4), and the last segments of the path enter the kitchen legally under F2.

The other two zones do not contain the goal and remain forbidden; 36 candidate edges are rejected for this reason. This is exactly the intent of the zone rule: a restricted zone may be entered only when the task requires it.

#### tc_03 (desk): Detouring Around a Person

In tc_03, a person's personal space blocks the shorter opening between the living room and the study. The search tree first fills the whole living room and then enters the study through the southern corridor, producing 1,960 candidate edges and 900 tree edges, the second-largest search.

The final path is 10.4 m long, while the straight-line distance from start to goal is only about 5.4 m. The personal space causes only 15 rejections; most rejections come from insufficient clearance near the dining table (F1).

#### tc_07 (rug): Start in a Narrow Corridor

The start of tc_07 lies in a corridor with only 0.37 m of clearance, and its exit is the narrowest passage on the map, allowing θ of at most 0.26 m.

Most extensions are therefore rejected for coming too close to the walls: 92% of the candidate edges violate F1, and 2,257 candidate edges are needed to find a path. The collisions in the parameter study and the robustness test also all occurred in this case. On the other hand, because the rug is not an obstacle, the goal can be placed directly on the rug, giving a distance to goal of only 0.01 m.

#### tc_09 and tc_10 (door, chair): Goal Close By

In both cases the goal lies within 1 m of the start and is reached in one or two extensions. They mainly test whether the record structure and the goal selection are correct: tc_10, for example, has several groups of chairs, and the planner chooses the nearest group that is reachable and not behind the person.

#### Unusual Routes

The paths found by RRT are not shortest paths; they zigzag and can be 1.5 to 2 times as long as the shortest path, as in tc_02, whose path is 21 m long. As noted in Section 2.3.6, the paths are not smoothed, because every path edge must be a validated and recorded candidate edge. In addition, the open-space sampling deliberately routes the path through the middle of rooms rather than along the walls.

#### Failures During Development

The problems encountered and fixed between the first and the final version were, in order: RRT growing out of the apartment through wall gaps, label noise that made tc_01 stop 1.29 m from the cooktop, door lintels closing the doorways, and stray door points that forced θ down to 0.15 m and led to collisions next to the kitchen island and the dining chairs. Every fix is kept in the Git history (the first version is tagged `v1-baseline` and the final version `final-run`).

## 4. Questions

### (a) How do the step size and sampling bias of RRT affect the balance between exploration and exploitation?

#### Sampling Bias: Directly Sets the Ratio of Exploration to Exploitation

Each RRT sample chooses between exploration and exploitation. Uniform sampling over the whole space pulls the tree towards the largest unexplored regions, which is exploration; sampling the goal pulls the tree node nearest to the goal towards it, which is exploitation. The goal bias is the probability of choosing exploitation.

The experiments in this assignment show this trade-off:

- With a goal bias of 0, the tree reaches the goal only by covering the whole space. This is reliable but slow and needs 1,223 candidate edges.
- With a goal bias between 0.05 and 0.20, the search finishes quickly once the tree finds the corridor leading to the goal, needing about 470–770 candidate edges.
- With a goal bias of 0.50, the planner becomes too greedy: it keeps extending the same nearest node towards the same wall or the same person, and these candidate edges are rejected (rejection rate 75%). Detours such as the one in tc_03 are delayed, and the path does not become shorter.

The open-space sampling of this planner is related to the same question. It does not change the ratio of exploration to exploitation; instead, it changes where exploration happens: more samples in open rooms and fewer near walls.

#### Step Size: Sets How Far Each Step Goes

The step size sets how far the tree advances in each extension, which determines how much each decision commits.

A large step lets the tree expand quickly and reach the goal in few iterations, fully exploiting long straight moves. The drawback is that long candidate edges near obstacles are more likely to violate the clearance or restricted-zone rules, and may skip over openings, so finding a narrow passage depends on a sample happening to fall in the right place.

A small step explores locally in fine detail and can slip through narrow spaces, but needs many more nodes to cover the whole apartment. In this assignment, a step size of 0.10 m needs 1,699 candidate edges while 0.50 m needs only 468, and small steps also produce more jagged paths.

The passages on this map are about 0.5–0.6 m wide, and step sizes of 0.35–0.50 m give the best balance; 0.75 m does no better because its rejection rate rises.

#### Interaction of the Two Parameters

The two parameters interact. A large step with a high goal bias makes the tree rush greedily towards the goal and keep hitting walls; a small step with a low goal bias explores thoroughly but slowly. The two should therefore be tuned together rather than optimised separately.

### (b) What challenges might arise when applying this indoor navigation pipeline to real-world environments?

#### Perception Quality

Real scans are noisy and often incomplete. This assignment already met mislabelled points (counter tops labelled `floor`, stray `door` points), gaps in walls, and underestimated overhanging tops and thin chair legs. In real environments, glass, mirrors and dark surfaces are often not scanned at all.

For safety the map must be conservative, but in a cluttered home an overly conservative map may leave the planner with no feasible path.

#### 2D Simplification

Projecting the 3D point cloud onto a plane loses height information. Overhanging structures, tables at different heights, door sills, small steps and ramps cannot be represented correctly. Objects on the floor that lie below the height range but still block the robot, such as cables or toys, are also filtered out.

#### Static-World Assumption

This pipeline plans once on a fixed map. In the real world, people walk around, doors open and close, and chairs are pulled out, so personal spaces and restricted zones change over time. Continuous re-planning is needed, together with tracking and prediction of people's motion, and the RDF record also needs time information.

#### Localisation and Control Errors

Even in simulation, the truncation of turning angles and sliding along the navmesh caused collisions where the map still showed 0.2–0.3 m of clearance. A real robot adds odometry drift, control latency and motion constraints (for example, it cannot move sideways), so an RRT path made of straight segments and sharp turns may not be executable as planned; a local planner and speed limits are needed.

#### Semantic Grounding and Rule Specification

A goal such as "the chair" is ambiguous when the environment contains several chairs, and the semantic labels themselves may be wrong. In addition, the shapes of restricted zones and personal spaces in this assignment are specified by hand; in real environments they change with the situation, the culture and what the people are doing.

#### Computation and Scale

This assignment runs one SHACL validation per candidate edge, about 1 ms each for at most a few thousand candidate edges, which is acceptable. Real-time planning on a robot, with larger maps and more rules, would need incremental validation or rules compiled into code. Storing the full RDF search record also takes space, although such records remain valuable for later auditing.
