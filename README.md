# Physical AI HW2: A Robot Navigation Framework

NYCU Physical AI, Homework 2. A robot in the Replica `apartment_0` scene plans a route to a
semantic goal (for example "go to the cooktop") with RRT. Every candidate edge the search
considers is written to an RDF record, and a SHACL shape decides whether the edge may join
the tree. The planned paths are then driven in Habitat to verify them.

Assignment handout: [HW2_A_Robot_Navigation_Framework.pdf](HW2_A_Robot_Navigation_Framework.pdf)

## Pipeline

1. **Map processing** (`part1_planning/map_processor.py`)
   Filters the semantic point cloud into a 2D obstacle map, `part1_output/map.npz`:
   - removes floor, ceiling and unlabeled points (floor-labeled points more than 0.30 m above
     the floor are kept as obstacles, since some counter tops are mislabeled as floor);
   - keeps only points between 0.10 m and 1.50 m above the floor (the robot's height band);
     goal classes that lie on the floor, such as rug, are exempt from the lower bound;
   - drops isolated points whose 5×5 pixel neighbourhood has fewer than 4 points.
2. **Feasibility rules** (`ontology/rules.ttl`)
   `hw2:FeasibleEdgeShape` targets every `hw2:Edge`:
   - F1: obstacle clearance ≥ θ = 0.25 m;
   - F2: an edge may enter a restricted zone only if that zone contains the goal;
   - F3: an edge must not enter any person's personal space.
3. **Planning** (`part1_planning/rrt_planner.py`, `part1_planning/main.py`)
   RRT on the processed map. Each candidate edge is measured (clearance, restricted zones,
   personal spaces), recorded in RDF, and validated against the SHACL shape before it is added
   to the tree. One `record.ttl` per test case is written to `part1_output/tc_XX/`.
4. **Verification** (`part2_verification/`, provided by the course)
   Checks the record structure and rule consistency, then drives the path in Habitat to check
   for collisions and goal reaching. Results go to `part2_output/`.

## Repository layout

| Path | Contents |
|---|---|
| `part1_planning/` | Map processing, RRT planner and the Part 1 entry point |
| `ontology/` | `schema.ttl`, `structure.ttl` and the SHACL rules `rules.ttl` |
| `part1_output/` | Processed map `map.npz` and the RDF record of each test case |
| `part2_verification/` | Course-provided verifier (record checks and Habitat driving) |
| `part2_output/` | Verifier output: `summary.txt` and each case's report and route image |
| `experiments/` | Parameter sweep, robustness and independent constraint-check scripts, with results (`results/v1` first version, `results/sweep`, `results/final`) |
| `figures/` | Map and route figures used in the report |
| `semantic_3d_pointcloud/` | Semantic point cloud of the scene (course data) |
| `scene.py`, `testcase.py`, `paths.py`, `testcases.json` | Course starter helpers and the ten test cases |

## Setup

The environment is managed with [pixi](https://pixi.sh) (linux-64 or osx-arm64).

```bash
pixi install -e habitat
```

```bash
pixi run -e habitat smoke
```

Download the Replica scene (about 7 GB, into `replica_v1/`); it is needed only for Part 2:

```bash
pixi run -e habitat fetch-replica
```

## Usage

Process the map and plan all ten cases (writes `part1_output/`):

```bash
pixi run -e habitat part1
```

Plan a single case with a given seed:

```bash
pixi run -e habitat python part1_planning/main.py --case tc_03 --seed 0
```

Verify the records and drive the paths in Habitat (writes `part2_output/`):

```bash
pixi run -e habitat part2
```

Independent check of the restricted-zone and personal-space items, which the verifier does
not check:

```bash
pixi run -e habitat python experiments/check_constraints.py
```

## Final parameters

| Parameter | Value |
|---|---|
| RRT step size | 0.50 m |
| Goal bias | 0.10 |
| Clearance threshold θ | 0.25 m (read from `ontology/rules.ttl`) |
| Open-space bias | 0.5 |
| Max iterations | 20000 |
| Seed | 0 |

Chosen by the sweep in `experiments/param_sweep.py` on tc_01–tc_03 over seeds 0–9: the
highest all-checks pass rate, then the fewest candidate edges. See
`experiments/best_params.json`.

## Results

All ten cases pass all four verifier checks (`part2_output/summary.txt`), and the independent
check finds no restricted-zone or personal-space violation.

| Case | Candidates | Accepted | Path length (m) | Verifier |
|---|---:|---:|---:|---|
| tc_01 | 157 | 78 | 16.11 | PASS |
| tc_02 | 401 | 118 | 21.25 | PASS |
| tc_03 | 1960 | 900 | 10.36 | PASS |
| tc_04 | 98 | 37 | 9.83 | PASS |
| tc_05 | 495 | 202 | 12.33 | PASS |
| tc_06 | 183 | 62 | 11.96 | PASS |
| tc_07 | 2257 | 174 | 13.13 | PASS |
| tc_08 | 273 | 135 | 9.53 | PASS |
| tc_09 | 2 | 2 | 0.58 | PASS |
| tc_10 | 3 | 3 | 0.77 | PASS |

Route images of each case are in `figures/` and `part2_output/tc_XX/run.png`.
