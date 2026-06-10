# Approximate Analog Vision Front-Ends for Free-Space Perception and Indoor Robot Navigation

This repository contains the full source code for a **system-level study of approximate,
low-power analog vision front-ends** and their effect on the perception → mapping →
planning stack of an indoor mobile robot.

We ask a single question: *can a coarse, energy-cheap image sensor (low-bit
quantization, read noise, gain/offset drift, fixed-pattern noise) still support
reliable free-space perception and collision-free navigation?* To answer it we
emulate a configurable analog front-end, push **21 degradation variants** through a
bank of learned perception models, reconstruct 3-D maps, extract bird's-eye-view
(BEV) occupancy grids, and run a suite of path planners — measuring quality and
success at every layer.

---

## Highlights

- **Front-end emulator** modelling gain, offset, read noise, fixed-pattern noise,
  dynamic-range clipping and quantization, with a compact variant-naming scheme.
- **Perception zoo:** 10 free-space segmentation models, 5 monocular depth models,
  5 visual-odometry models — all trainable/evaluatable from the CLI.
- **Cross-layer pipeline:** 10 3-D mapping methods → BEV occupancy → 10 path planners.
- **Rigorous evaluation:** multi-seed planning with 95 % confidence intervals
  (scene-cluster bootstrap), paired significance testing (McNemar / Wilcoxon), and a
  ground-truth Oracle upper bound.

## Repository layout

```
src/approx_nav/
  frontend/          analog front-end degradation emulator
  perception/        free-space segmentation models, data, metrics
  depth_estimation/  monocular depth models, data, metrics
  visual_odometry/   VO models, data, metrics
  mapping/           3-D mapping algorithms + depth degradation
  planning/          path planners (A*, Dijkstra, Theta*, D*-Lite, RRT/RRT*, PRM, …)
  navigation/        sequential navigation / episode driving
  labeling/          free-space label generation
  habitat/           Habitat/Replica scene + episode generation
  utils/             IO helpers
scripts/             CLI entry points (training, benchmarks, reports)
analysis/            evaluation + figure-generation scripts and result figures
configs/             dataset / navigation configuration files
```

## The approximate front-end model

Given an RGB image normalised to `[0, 1]`, each pixel is transformed as

```
x' = clip( gain * x + offset + N_read + N_fpn,  clip_min,  clip_max )
x_out = round( x' * (2^bits - 1) ) / (2^bits - 1)
```

Variants are encoded compactly, e.g. `q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01`
( 4-bit ADC, read-noise σ=0.03, gain 1.2, offset 0.05, clip to [0,0.8], column/pixel
FPN ). `clean` is the unmodified 8-bit input. The 21 variants sweep quantization
(q2–q8), read noise, gain, offset, clipping, FPN, and several multi-effect
combinations. See `src/approx_nav/frontend/emulator.py`.

## Installation

```bash
conda env create -f environment.yml      # creates the `approx-nav` environment
conda activate approx-nav
pip install -e .                          # installs the approx_nav package
python scripts/check_env.py               # sanity-check the environment
```

The code uses PyTorch (perception/depth/VO), Open3D (3-D mapping/BEV), SciPy and
Matplotlib.

## Data

The large datasets and benchmark outputs are **not** stored in this repository.
Perception models are trained on Habitat / Replica-CAD renders; the 3-D mapping
benchmark uses prepared RGB-D sequences (Replica, ICL, TUM). Point them at your local
copies with the `--dataset-root` / `--mapping-root` flags, or regenerate them with the
`generate_*` scripts under `scripts/`.

## Reproducing the experiments

```bash
# ---- perception (trained on clean, evaluated zero-shot on all 21 variants) ----
python scripts/run_free_space_baseline.py --model fastscnn --train-variant clean
python scripts/run_depth_baseline.py       --model depth_unet --train-variant clean
python scripts/run_vo_baseline.py          --model vo_recurrent --train-variant clean

# degradation-aware training (train *with* the degradation applied)
python scripts/run_depth_baseline.py --model depth_unet --train-variant q8_rn0p03 \
    --eval-variants q8_rn0p03 clean

# ---- 3-D mapping + BEV planning ----
python scripts/run_3d_mapping_benchmark.py
python scripts/run_bev_planning_benchmark.py

# ---- rigorous planning evaluation (multi-seed, CI, significance) ----
python analysis/run_multiseed_planning.py --n-pairs 20 --n-seeds 5
python analysis/run_oracle_baseline.py
python analysis/analyze_multiseed.py        # writes CI tables, significance, figures

# ---- analysis figures ----
python analysis/make_causal_figures.py
python analysis/make_clip_mechanism_figure.py
python analysis/make_occupancy_fpfn_figure.py
python analysis/make_cascade_figure.py
python analysis/make_degaug_figure.py
```

### Evaluation methodology (planning)

Planning success is measured over **N = 20 randomly sampled (start, goal) pairs per
scene** (held fixed across variants for paired comparison) and **K = 5 seeds** for the
stochastic planners. Aggregates report **mean ± 95 % confidence interval** via a
scene-cluster bootstrap; clip-vs-clean comparisons use **McNemar's exact test** on
success and **Wilcoxon signed-rank** on path-length ratio, broken down by scene,
planner and mapping method. A **ground-truth Oracle** (planning on the perfect
occupancy grid) provides the system ceiling.

## Selected results

Representative figures are in `analysis/figures/`:

| figure | shows |
|---|---|
| `planning_success_ci.png` | planning success per variant with 95 % CI, vs Oracle ceiling |
| `clip_occupancy_identical.png` | clip[0,0.6] and clip[0,0.8] yield pixel-identical occupancy grids |
| `occupancy_fpfn_depth_residual.png` | occupancy false-positive/negative rates + depth residuals per variant |
| `clip_mechanism_filtering.png` | clipping as analog-domain filtering (intensity + gradient) |
| `causal_readnoise_depth_vs_seg.png` | read noise collapses depth but not segmentation |
| `causal_offset_nav_vs_seg.png` | DC offset breaks navigation while segmentation degrades gradually |
| `cascade_perception_to_planning.png` | cross-layer amplification of small perception errors |
| `degradation_aware_training.png` | degradation-aware vs clean-trained perception |

## License

Released under the Apache License 2.0 — see [LICENSE](LICENSE).
