#!/usr/bin/env python3
"""Oracle / GT upper-bound baseline (Reviewer 3).

Runs the SAME planners on the ground-truth occupancy grid with collision
checking against that same perfect map, for the SAME (start, goal) pairs used
by the multi-seed benchmark. This isolates the planner/query ceiling from
perception+mapping error: any gap between Oracle and 'clean' is caused by the
reconstruction pipeline, and the gap between 'clean' and degraded variants is
caused by hardware degradation.

Output: outputs/planning_multiseed/oracle/samples.csv (variant='oracle')
"""
from __future__ import annotations
import sys, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from run_bev_planning_benchmark import ply_to_bev, run_planners_on_bev, AVAILABLE_PLANNERS  # noqa
from run_multiseed_planning import sample_pairs, METHODS_5, SCENES, STOCHASTIC, _row, _write_samples  # noqa

MAP = ROOT / "outputs/3d_mapping_benchmark"
OUT = ROOT / "outputs/planning_multiseed/oracle"
N_PAIRS, N_SEEDS = 20, 5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    for scene in SCENES:
        gt_ply = None
        for m in ["tsdf_fusion"] + METHODS_5:
            c = MAP / scene / m / "clean" / "reconstruction.ply"
            if c.exists(): gt_ply = c; break
        if gt_ply is None:
            print(f"[skip] {scene}"); continue
        gt_obstacle, gt_observed, gt_meta = ply_to_bev(gt_ply)
        pairs = sample_pairs(gt_obstacle, gt_observed, N_PAIRS, seed=abs(hash(scene)) & 0xFFFFFFFF)
        gt_len = [run_planners_on_bev(gt_obstacle, s, g, ["astar_uniform"],
                                      observed_grid=gt_observed)["astar_uniform"]["length"] or 0.0
                  for (s, g) in pairs]
        det = [p for p in AVAILABLE_PLANNERS if p not in STOCHASTIC]
        for pi, (s, g) in enumerate(pairs):
            gl = gt_len[pi]
            r = run_planners_on_bev(gt_obstacle, s, g, det,
                                    observed_grid=gt_observed, gt_obstacle_grid=gt_obstacle)
            for pn, res in r.items():
                samples.append(_row(scene, "oracle", "oracle", pn, pi, 0, res, gl))
            for sd in range(N_SEEDS):
                for pn in STOCHASTIC:
                    if pn in AVAILABLE_PLANNERS:
                        AVAILABLE_PLANNERS[pn].seed = 1000 * (pi + 1) + sd
                r = run_planners_on_bev(gt_obstacle, s, g, list(STOCHASTIC),
                                        observed_grid=gt_observed, gt_obstacle_grid=gt_obstacle)
                for pn, res in r.items():
                    samples.append(_row(scene, "oracle", "oracle", pn, pi, sd, res, gl))
        print(f"[{scene}] oracle done ({len(samples)} rows)")
    _write_samples(samples, OUT / "samples.csv")
    print(f"wrote {len(samples)} -> {OUT/'samples.csv'}")


if __name__ == "__main__":
    main()
