"""Audit the submission against the requirements of the HW2 handout (Sections 3–5).

實作原理：把作業 PDF 第 3、4、5 章中「可以用程式驗證」的每一條規範寫成一個檢查，
直接讀取實際要繳交的檔案 (map.npz、rules.ttl、10 個 record.ttl、report) 逐條判斷，
輸出 experiments/results/compliance_audit.md，每一項標示 PASS / FAIL 與對應章節。
需要人工判斷的項目 (例如報告內容是否充分) 只檢查其「存在性」，並在報告中標註。

Usage:
    .pixi/envs/habitat/bin/python experiments/audit_compliance.py
"""
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness                     # noqa: E402  (sets sys.path and cwd)

import numpy as np                 # noqa: E402
import pyshacl                     # noqa: E402
from rdflib import RDF, XSD, Graph, Literal  # noqa: E402

import check_rules                 # noqa: E402
import paths                       # noqa: E402
import record_reader               # noqa: E402
import rrt_planner                 # noqa: E402
import check_constraints           # noqa: E402
from scene import PROJECTION, SEMANTIC_COLORS, load_map, load_scan, world_to_pixel  # noqa: E402
from testcase import select_cases  # noqa: E402

HW2, SH = record_reader.HW2, record_reader.SH
ROOT = harness.ROOT
INITIAL_COMMIT = "6fda2ad"
results = []          # (section, requirement, passed, detail)


def check(section, requirement, passed, detail=""):
    results.append((section, requirement, bool(passed), detail))


# ---------------------------------------------------------------------------
# §3: provided files untouched, TODOs preserved
# ---------------------------------------------------------------------------
def audit_repository():
    fixed = ["ontology/schema.ttl", "ontology/structure.ttl", "ontology/reference",
             "part2_verification", "scene.py", "testcase.py", "paths.py",
             "testcases.json", "pixi.toml", "pixi.lock", "semantic_3d_pointcloud"]
    diff = subprocess.run(["git", "diff", "--name-only", INITIAL_COMMIT, "--", *fixed],
                          capture_output=True, text=True).stdout.split()
    check("§3", "Supplied schema, structural rules, verifier and utilities are unmodified",
          not diff, ", ".join(diff) or "no differences from the initial commit")
    removed = [line for line in subprocess.run(
        ["git", "diff", INITIAL_COMMIT, "--", "part1_planning/main.py",
         "part1_planning/map_processor.py", "ontology/rules.ttl"],
        capture_output=True, text=True).stdout.splitlines()
        if line.startswith("-") and not line.startswith("---")]
    check("§3", "Original TODO markers and starter code lines are preserved", not removed,
          f"{len(removed)} original lines removed")
    sources = "".join(open(os.path.join(ROOT, "part1_planning", f)).read()
                      for f in os.listdir(os.path.join(ROOT, "part1_planning")) if f.endswith(".py"))
    check("§3.4.1", "Planner never imports Habitat (goal not selected with Habitat)",
          not re.search(r"^\s*(import|from)\s+(habitat|navigator|magnum)", sources, re.M))
    declared = open(os.path.join(ROOT, "pixi.toml")).read()
    third_party = set(re.findall(r"^\s*(?:import|from)\s+([a-zA-Z_]\w*)", sources, re.M))
    local = {"paths", "scene", "testcase", "rrt_planner"}
    stdlib = {"argparse", "os", "random", "sys", "json", "math", "time", "dataclasses",
              "typing", "csv", "re"}
    # rdflib / pyshacl / numpy / scipy are declared in pixi.toml
    undeclared = sorted(m for m in third_party - local - stdlib
                        if m not in declared and m not in ("numpy", "scipy"))
    check("§3.1", "part1_planning only uses dependencies declared in pixi.toml",
          not undeclared, ", ".join(undeclared) or "numpy, scipy, rdflib, pyshacl")


# ---------------------------------------------------------------------------
# §3.2: Task 1 map
# ---------------------------------------------------------------------------
def audit_map():
    path = os.path.join(paths.PART1_OUTPUT, paths.MAP_NAME)
    check("§3.2 / §4.1", "part1_output/map.npz exists (mandatory)", os.path.exists(path))
    x_img, z_img, colors = load_map(path)
    check("§3.2", "x_img, z_img and colors stay aligned (same length)",
          len(x_img) == len(z_img) == len(colors), f"{len(colors)} points")
    check("§3.2", "All map points lie in the fixed 500×500 pixel space",
          x_img.min() >= 0 and z_img.min() >= 0 and x_img.max() < 500 and z_img.max() < 500)
    # every retained point keeps its original colour: each (pixel, colour) must exist in the scan
    coords, scan_colors = load_scan()
    sx, sz = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    scan_keys = set(zip(sx.tolist(), sz.tolist(), map(tuple, scan_colors.astype(int).tolist())))
    missing = sum((int(x), int(z), tuple(int(v) for v in c)) not in scan_keys
                  for x, z, c in zip(x_img, z_img, colors))
    check("§3.2", "Every retained point keeps its original semantic colour", missing == 0,
          f"{missing} map points have no scan point with the same pixel and colour")
    goal_names = sorted({c.goal_object for c in select_cases(paths.TESTCASES)})
    counts = {g: int(np.all(colors == np.array(SEMANTIC_COLORS[g]), axis=1).sum())
              for g in goal_names}
    check("§3.2", "All semantic goal categories remain represented (incl. rug and door)",
          all(v > 0 for v in counts.values()),
          ", ".join(f"{g} {v}" for g, v in counts.items()))


# ---------------------------------------------------------------------------
# §3.3: Task 2 SHACL rules
# ---------------------------------------------------------------------------
def audit_rules():
    rules_path = os.path.join(ROOT, paths.ONTOLOGY_RULES)
    check("§3.3 / §4.1", "ontology/rules.ttl exists (mandatory)", os.path.exists(rules_path))
    rules = Graph().parse(rules_path, format="turtle")
    shape = HW2.FeasibleEdgeShape
    check("§3.3", "hw2:FeasibleEdgeShape is a sh:NodeShape targeting hw2:Edge",
          (shape, RDF.type, SH.NodeShape) in rules and (shape, SH.targetClass, HW2.Edge) in rules)
    declared = record_reader.load_rules()
    missing = check_rules.unstated_constraints(declared)
    check("§3.3", "Rules constrain obstacleClearance, entersRestrictedZone, entersPersonalSpace",
          not missing, ", ".join(missing) or "all three paths constrained")
    theta = rrt_planner.clearance_threshold_from_rules(rules)
    bound = next(rules.objects(None, SH.minInclusive))
    check("§3.3 / §3.5", "Clearance bound is an xsd:double literal (matches recorded datatype)",
          bound.datatype == XSD.double, f"θ = {theta} m")
    uses = set(str(p) for p in rules.objects(None, SH.path))
    check("§3.3", "Rules use the exact vocabulary (hw2:containsGoal for F2)",
          str(HW2.containsGoal) in uses)

    # behavioural tests on synthetic candidates
    def verdict(clearance, zones=(), people=(), contains=None, typed=True):
        g = Graph()
        e = HW2.edge_test
        g.add((e, RDF.type, HW2.Edge))
        if clearance is not None:
            g.add((e, HW2.obstacleClearance, Literal(clearance, datatype=XSD.double)))
        for z in zones:
            g.add((e, HW2.entersRestrictedZone, HW2[z]))
            if typed:
                g.add((HW2[z], RDF.type, HW2.RestrictedZone))
            g.add((HW2[z], HW2.containsGoal, Literal(bool(contains[z]))))
        for p in people:
            g.add((e, HW2.entersPersonalSpace, HW2[p]))
            g.add((HW2[p], RDF.type, HW2.PersonalSpace))
        return pyshacl.validate(g, shacl_graph=rules, inference="none")[0]

    cases = [
        ("clear edge above θ is accepted", verdict(theta + 0.1), True),
        ("clearance exactly θ is accepted (F1 is ≥)", verdict(theta), True),
        ("clearance below θ is rejected (F1)", verdict(theta - 0.001), False),
        ("missing clearance is rejected (F1)", verdict(None), False),
        ("entering the goal zone is accepted (F2)",
         verdict(theta + 0.1, ["zone_a"], contains={"zone_a": True}), True),
        ("entering a non-goal zone is rejected (F2)",
         verdict(theta + 0.1, ["zone_b"], contains={"zone_b": False}), False),
        ("goal zone + non-goal zone is rejected (F2)",
         verdict(theta + 0.1, ["zone_a", "zone_b"], contains={"zone_a": True, "zone_b": False}),
         False),
        ("entering a personal space is rejected (F3)", verdict(theta + 0.1, people=["p1"]), False),
    ]
    for name, got, want in cases:
        check("§2.2.1 / §3.3", f"SHACL test: {name}", got == want,
              "conforms" if got else "violates")


# ---------------------------------------------------------------------------
# §3.4: Task 3 records
# ---------------------------------------------------------------------------
def audit_records():
    structure = record_reader.load_structure()
    declared = record_reader.load_rules()
    pmap = rrt_planner.PlanningMap(os.path.join(paths.PART1_OUTPUT, paths.MAP_NAME))
    lo = PROJECTION.origin
    hi = (lo[0] + PROJECTION.size * PROJECTION.resolution,
          lo[1] + PROJECTION.size * PROJECTION.resolution)
    for case in select_cases(paths.TESTCASES):
        cid = case.id
        rec_path = os.path.join(paths.PART1_OUTPUT, cid, paths.RECORD_NAME)
        if not os.path.exists(rec_path):
            check("§3.4", f"{cid}: record.ttl exists", False)
            continue
        g = record_reader.load_record(cid)
        problems = []
        runs = record_reader.runs(g)
        if len(runs) != 1:
            problems.append(f"{len(runs)} PlanningRun")
        run = runs[0]
        goal_obj = g.value(run, HW2.goalObject)
        if str(goal_obj) != case.goal_object or goal_obj.datatype != XSD.string:
            problems.append("goalObject wrong or not xsd:string")
        if record_reader.violations(g, structure):
            problems.append("structure.ttl violations")
        root, goal = g.value(run, HW2.hasRootNode), g.value(run, HW2.hasGoalNode)
        if not np.allclose(record_reader.node_world(g, root), case.start_world, atol=1e-9):
            problems.append("root node is not the supplied start position")

        nodes = record_reader.typed(g, HW2.Node)
        referenced = {root, goal}
        for e in record_reader.typed(g, HW2.Edge):
            referenced |= {g.value(e, HW2.hasStartNode), g.value(e, HW2.hasEndNode)}
        if referenced != nodes:
            problems.append(f"{len(nodes ^ referenced)} nodes unreferenced or undeclared")
        coords = [record_reader.node_world(g, n) for n in nodes]
        if not all(math.isfinite(x) and math.isfinite(z) and lo[0] <= x < hi[0]
                   and lo[1] <= z < hi[1] for x, z in coords):
            problems.append("node outside the 500×500 pixel space or non-finite")

        edges = record_reader.typed(g, HW2.Edge)
        tree = record_reader.typed(g, HW2.RRTTreeEdge)
        path = record_reader.typed(g, HW2.PathEdge)
        if not tree <= edges:
            problems.append("RRTTreeEdge not explicitly typed hw2:Edge")
        if not path <= tree:
            problems.append("PathEdge not explicitly typed hw2:RRTTreeEdge")
        chain, why = record_reader.path_chain(g)
        if not chain:
            problems.append(f"path: {why}")
        elif g.value(chain[-1], HW2.hasEndNode) != goal:
            problems.append("claimed path does not end at hasGoalNode")

        rejected_by_rules = record_reader.rejected_edges(g, declared)
        if rejected_by_rules & tree:
            problems.append("tree edge violates the rules")
        if (edges - tree) - rejected_by_rules:
            problems.append(f"{len((edges - tree) - rejected_by_rules)} rejected candidates "
                            "actually conform to the rules (decision misrecorded)")

        zone_ids = {z.id for z in case.restricted_zones}
        person_ids = {p.id for p in case.people}
        if record_reader.named(g, HW2.RestrictedZone) != zone_ids:
            problems.append("restricted-zone IRIs do not match test-case ids")
        if record_reader.named(g, HW2.PersonalSpace) != person_ids:
            problems.append("personal-space IRIs do not match test-case ids")
        for z in record_reader.typed(g, HW2.RestrictedZone):
            values = list(g.objects(z, HW2.containsGoal))
            if len(values) != 1 or values[0].datatype != XSD.boolean:
                problems.append(f"{z} does not have exactly one boolean containsGoal")

        independent = check_constraints.check_case(case)
        if not independent["pass"]:
            problems.append(f"independent zone/person check failed: {independent}")

        gx, gz = record_reader.goal_world(g)
        obj = pmap.class_points(case.goal_object)
        obj_dist = float(np.min(np.hypot(obj[:, 0] - gx, obj[:, 1] - gz)))
        if obj_dist > 1.0:
            problems.append(f"goal node {obj_dist:.2f} m from the nearest {case.goal_object} point")

        check("§3.4", f"{cid}: record contents, types, naming, path chain, measurements",
              not problems, "; ".join(problems) or
              f"{len(edges)} candidates, {len(tree)} tree edges, {len(chain)} path edges, "
              f"goal {obj_dist:.2f} m from {case.goal_object} points")


# ---------------------------------------------------------------------------
# §3.5 / §4.1: verifier results and reproducibility
# ---------------------------------------------------------------------------
def audit_verifier_and_reproducibility():
    summary = os.path.join(paths.PART2_OUTPUT, "summary.txt")
    text = open(summary).read() if os.path.exists(summary) else ""
    check("§3.5 / §4.1", "part2 verifier: all ten cases pass the four visible checks",
          "10 of 10 cases pass all four" in text,
          "part2_output/summary.txt" if text else "run `pixi run -e habitat part2 --no-draw` first")
    tmp = os.path.join(harness.TMP, "repro")
    os.makedirs(tmp, exist_ok=True)
    import shutil
    shutil.copy(os.path.join(paths.PART1_OUTPUT, paths.MAP_NAME), tmp)
    subprocess.run([sys.executable, "part1_planning/main.py", "--part1-output", tmp],
                   capture_output=True, check=True)
    same = all(open(os.path.join(tmp, c.id, paths.RECORD_NAME), "rb").read() ==
               open(os.path.join(paths.PART1_OUTPUT, c.id, paths.RECORD_NAME), "rb").read()
               for c in select_cases(paths.TESTCASES))
    check("§3.4 (starter)", "Re-running the planner with seed 0 reproduces every record "
          "byte for byte", same)


# ---------------------------------------------------------------------------
# §4.2 / §5.1: report and package layout
# ---------------------------------------------------------------------------
def audit_report_and_layout():
    pdf = os.path.join(ROOT, "report.pdf")
    check("§5.1", "report.pdf exists at the package root", os.path.exists(pdf))
    html = open(os.path.join(ROOT, "report", "report.html"), encoding="utf-8").read()
    body = re.sub(r"<[^>]+>", " ", html)
    check("§4.2 / §5.2", "Report is written in English (no CJK characters)",
          not re.search(r"[一-鿿]", body))
    required = {
        "1. Map Processing": ["1. Map Processing", "Filtering choices", "artifacts", "<pre>"],
        "2. Planning Pipeline": ["2. Planning Pipeline", "goal selection", "Measuring a candidate",
                                 "RDF record and SHACL", "clearance threshold"],
        "3. Results and Discussion": ["3. Results and Discussion", "Final routes for all ten",
                                      "Verification summary", "Discussion of representative"],
        "4. Questions": ["(a) How do the RRT step size", "(b) What challenges"],
    }
    for section, needles in required.items():
        missing = [n for n in needles if n.lower() not in html.lower()]
        check("§4.2", f"Report contains {section}", not missing, ", ".join(missing))
    routes = [f"tc_{i:02d}_run.png" for i in range(1, 11)]
    check("§4.2", "Report shows the planned route of all ten test cases",
          all(r in html and os.path.exists(os.path.join(ROOT, "report", "figures", r))
              for r in routes))
    package = ["part1_output/map.npz"] + [f"part1_output/tc_{i:02d}/record.ttl"
                                          for i in range(1, 11)] + \
              ["ontology/rules.ttl", "part1_planning/main.py",
               "part1_planning/map_processor.py", "part1_planning/rrt_planner.py", "report.pdf"]
    absent = [p for p in package if not os.path.exists(os.path.join(ROOT, p))]
    check("§5.1", "Every file of the submission package exists at its required path",
          not absent, ", ".join(absent) or f"{len(package)} files")


def main():
    audit_repository()
    audit_map()
    audit_rules()
    audit_records()
    audit_verifier_and_reproducibility()
    audit_report_and_layout()
    passed = sum(r[2] for r in results)
    lines = ["# HW2 compliance audit", "",
             "Generated by `experiments/audit_compliance.py` from the files that are submitted.",
             "", f"**{passed} of {len(results)} checks pass.**", "",
             "| section | requirement | result | detail |", "|---|---|---|---|"]
    lines += [f"| {s} | {r} | {'PASS' if p else '**FAIL**'} | {d} |" for s, r, p, d in results]
    text = "\n".join(lines) + "\n"
    out = os.path.join(ROOT, "experiments", "results", "compliance_audit.md")
    with open(out, "w") as handle:
        handle.write(text)
    print(text)
    return passed == len(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
