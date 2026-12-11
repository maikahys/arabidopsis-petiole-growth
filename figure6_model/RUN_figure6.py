#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 19 12:12:00 2026

@author: Benjamin Lapointe
"""

"""
Full petiole pipeline, tying _general_analysis (per-interval geometry + measures) to _curve_analysis
(curve plots). For each consecutive timepoint pair:

  GROWTH  -- each cell's longitudinal stretch is read as a log-strain (log stretch). Its transverse
             gradient along the bezier is `gradient`; its value on the midline is `baseline` (the
             midline log-stretch). So both the gradient and the midline growth use log stretch.
  BENDING -- the bezier midline curvature CHANGE is measured IN-PLANE, i.e. within the gradient
             (leaf) plane, oriented relative to that same transverse gradient direction.
  TEST    -- differential growth bends toward the slower-growing side, so the expected in-plane
             curvature change is  dkappa_in_pred = -gradient * baseline. measured vs expected is
             compared as a correlation (R^2 + scale slope), per-cell through time, and as mgx heatmaps.
"""

from pathlib import Path
import sys

# Existing analysis modules (read only). Change this if moving the dataset/project.
PIPELINE_DIR = Path('/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/PIPELINE')
# Prefer this script's companion module; reuse the existing analysis modules.
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _general_analysis as ga
import _curve_analysis as ca
import _figure6_model as f6

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# ── Paths, mirroring mgx/compute_params.py ───────────────────────────────────────
# root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S2/"
# root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S3/"
root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/260116-17_Test69_S4/"

# per-timepoint inputs (4 timepoints): recomputed bezier + bezier-line-coord (x)
bez = [root + "bezier/computed/" + b for b in (
    # "1D_0935_curvature_3.bez", "1D_1735_curvature_4.bez", "2D_0040_curvature_2.bez", "2D_0920_curvature_3_extended.bez")]
    # "260430_1D_0955.bez", "260430_1D_1755.bez", "260430_2D_0105.bez", "260325_2D_0935.bez")]
    "260429_1D_0950_curvature_2.bez", "260429_1D_1800_curvature_2.bez", "260429_2D_0130_curvature_2.bez", "260424_2D_0955_curvature_2.bez")]
coord = [root + "heatmaps/X/" + c for c in (
    # "260413_1D_0935_x.csv", "260413_1D_1735_x.csv", "260414_2D_0040_x.csv", "260723_2D_0920_x.csv")]
    # "260505_1D_0955_x.csv", "260505_1D_1744_x.csv", "260505_2D_0105_x.csv", "260325_2D_0935_x.csv")]
    "260415_1D_0950_x.csv", "260415_1D_1800_x.csv", "260415_2D_0130_x.csv", "260723_2D_0955_x.csv")]

# per-interval-start inputs (the t0 of each interval): dis-from-bezier (y) + up/down side (4/3)
dist = [root + "heatmaps/Y/" + y for y in (
    # "260413_1D_0935_y.csv", "260413_1D_1735_1_y.csv", "260414_2D_0040_y.csv")]
    # "260505_1D_0955_y.csv", "260505_1D_1744_y.csv", "260505_2D_0105_y.csv")]
    "260415_1D_0950_y.csv", "260415_1D_1800_y.csv", "260415_2D_0130_y.csv")]
side = [root + "heatmaps/Draft/" + s for s in (
    # "1D_0935_1D_1735/260413_1D_0935_parents_up-down.csv",
    # "1D_1735_2D_0040/260413_1D_1735_parents_up-down.csv",
    # "2D_0040_2D_0920/260414_2D_0040_parents_up-down.csv")]
    
    # "1D_0955_1D_1755/260414_1D_0955_parents_up-down.csv",
    # "1D_1744_2D_0105/260414_1D_1744_parents_up-down.csv",
    # "2D_0105_2D_0935/260415_2D_0105_parents_up-down.csv")]

    "1D_0950_1D_1800/260415_1D_0950_parents_up-down.csv",
    "1D_1800-2D_0130/260415_1D_1800_parents_up-down.csv",
    "2D_0130-2D_0955/260415_2D_0130_parents_up-down.csv")]

# per-interval inputs: longitudinal stretch (growth i -> i+1) + lineage (t_{i+1} -> t_i)
stretch = [root + "heatmaps/LONG/" + l for l in (
    # "260330_1D_0935_1D_1735_long.csv",
    # "260414_1D_1735_2D_0040_long.csv",
    # "260505_2D_0040_2D_0920_long.csv")]
    
    # "260505_1D_0955_1D_1755_long.csv",
    # "260505_1D_1744_2D_0105_long.csv",
    # "260505_2D_0105_2D_0935_long.csv")]

    "260211_1D_0950_1D_1800_long.csv",
    "260211_1D_1800-2D_0130_long.csv",
    "260211_2D_0130-2D_0955_long.csv")]

parents = [root + "parents/" + p for p in (
    # "260723_1D_1735_parents.csv", "260723_2D_0040_parents.csv", "260723_2D_0920_parents.csv")]
    # "260430_1D_1755_parents.csv", "260430_2D_0105_parents.csv", "260325_2D_0935_parents.csv")]
    "260723_parents_1D_1800.csv", "260723_parents_2D_0130.csv", "260723_parents_2D_0955.csv")]

# one labelled output per interval, for side-by-side comparison through time
# tags = ["1D_0935_1D_1735", "1D_1735_2D_0040", "2D_0040_2D_0920"]
# tags = ["1D_0955_1D_1755", "1D_1744_2D_0105", "2D_0105_2D_0935"]
tags = ["1D_0950_1D_1800", "1D_1800-2D_0130", "2D_0130-2D_0955"]

# New outputs only: never overwrite the original pipeline's result folders.
output_root = Path(__file__).resolve().parent / 'results' / Path(root).name
grad_out = str(output_root / 'heatmaps/GRADIENT') + '/'
curv_out = str(output_root / 'heatmaps/CURVATURE') + '/'
conc_out = str(output_root / 'heatmaps/CONCORDANCE') + '/'
curves_out = str(output_root / 'curves') + '/'
analysis_out = str(output_root / 'analysis') + '/'

# ── Parameters ───────────────────────────────────────────────────────────────────
x = 600
growth_window      = x
curvature_window   = x
concordance_window = x  # local window for the measured-vs-predicted R^2
midline_dist       = 10  # max |signed_distance| counted as a midline cell (tune to cell size)

# Figure 6-inspired circular arcs adapted to tracked cell stretch (not the paper's
# calibrated cell-number model). Positive signed distance is label 4; negative is 3.
# None shows BOTH PCA sign hypotheses, without choosing the best fit to measured data.
fig6_positive_side = None  # +1: positive PCA bend toward label 4; -1: toward label 3
fig6_thickness = None     # None: local mean distance on each side, summed (length units)
fig6_min_cells_per_side = 3
# Keep the growth/curvature windows above for comparison with the existing predictor.
# Thickness is held fixed over each interval; the original paper's 8% correction is NOT used.
Path(analysis_out).mkdir(parents=True, exist_ok=True)

# ── Run the whole sequence; every interval cropped to the last timepoint's bezier ──
period = ga.Period(bez, coord, dist, side, stretch, parents,
                   growth_window=growth_window, curvature_window=curvature_window)
period.run()

for tag, bundle, c in zip(tags, period.intervals, coord):
    mgx_len = max(ga.Heatmaps._read_map(c).values())
    bez_len = bundle["midline_0"].length
    print(f"{tag}: cells kept {len(bundle['heat'].cells):4d}  "
          f"bezier {round(bez_len, 1)}  mgx_coord_max {round(mgx_len, 1)}  "
          f"ratio {round(mgx_len / bez_len, 3)}  "
          f"-> t1 len {round(bundle['midline_1'].length, 1)}")

# ── Outputs: gradient + measured curvature heatmaps, one labelled file per timepoint ──
period.write(grad_out, curv_out, tags)

# per interval: add the expected curvature + its signed concordance with the measured one, save the
# curve, and write the expected-curvature and concordance heatmaps
for tag, bundle in zip(tags, period.intervals):
    result = bundle["result"]
    heat = bundle["heat"]
    m0 = bundle["midline_0"]

    ca.add_reference(result)                                    # dkappa_in_pred = -gradient * baseline
    f6.add_prediction(bundle, growth_window, curvature_window,
                      min_cells_per_side=fig6_min_cells_per_side,
                      positive_side=fig6_positive_side, fixed_thickness=fig6_thickness)
    ca.local_r(result, concordance_window, out="concordance")  # signed agreement, measured vs expected

    ca.save_curve(m0, result, curves_out + tag + ".csv")
    heat.write(m0, result, ["dkappa_in_pred", f6.COL_PLUS, f6.COL_MINUS], curv_out, prefix=tag + "_")  # expected curvature heatmap
    heat.write(m0, result, ["concordance"], conc_out, prefix=tag + "_", max_dist=midline_dist)

# ── Curve-level analysis ───────────────────────────────────────────────────────────
# measured vs predicted curvature change, one point per cell
f6.plot_cell_comparison(period.intervals, tags, analysis_out, positive_side=fig6_positive_side)
f6.write_metadata(period.intervals, tags, analysis_out)

# ── Along-midline plots ───────────────────────────────────────────────────────────
# all three panels are built from cell-centroid positions: curvature and dkappa_in are sampled
# from the bezier result at each cell's arclength, sorted, then gaussian-smoothed in cell-spacing
# units using the same window as the rest of the pipeline.
# panel 1: curvature vs each interval's own arclength (shape at that timepoint)
# panel 2: curvature vs material frame (all intervals mapped to bezier_0)
# panel 3: in-plane curvature change vs material frame
# panels 2 and 3 share the x-axis.

ref_maps = period.ref_frame()
f6.plot_profiles(period.intervals, tags, ref_maps, analysis_out,
                 positive_side=fig6_positive_side)

# fig, (ax_ks, ax_km, ax_dk, ax_dp, ax_gr) = plt.subplots(5, 1, figsize=(9, 17))
# ax_km.sharex(ax_dk)
# ax_dk.sharex(ax_dp)
# ax_dp.sharex(ax_gr)
fig_ks, ax_ks = plt.subplots(figsize=(8,4))
fig_km, ax_km = plt.subplots(figsize=(8,4))
fig_dk, ax_dk = plt.subplots(figsize=(8,4))
fig_dp, ax_dp = plt.subplots(figsize=(8,4))
fig_gr, ax_gr = plt.subplots(figsize=(8,4))

for i, (tag, bundle) in enumerate(zip(tags, period.intervals)):
    result = bundle["result"]
    s  = result["s"].to_numpy()
    s0 = ref_maps[i](s)
    c  = ca._color(i)
    ax_ks.plot(s,  result["curvature"],      color=c, lw=2, label=tag)
    ax_km.plot(s0, result["curvature"],      color=c, lw=2, label=tag)
    ax_dk.plot(s0, result["dkappa_in"],      color=c, lw=2, label=tag)
    ax_dp.plot(s0, result["dkappa_in_pred"], color=c, lw=2, label=tag)
    if fig6_positive_side in (None, 1):
        ax_dp.plot(s0, result[f6.COL_PLUS], color=c, ls="--", lw=1.6,
                   label=tag + " | arc: + toward label 4")
    if fig6_positive_side in (None, -1):
        ax_dp.plot(s0, result[f6.COL_MINUS], color=c, ls=":", lw=1.6,
                   label=tag + " | arc: + toward label 3")
    ax_gr.plot(s0, result["gradient"],       color=c, lw=2, label=tag)

ax_ks.set_ylabel("curvature")
ax_ks.set_title("curvature vs petiole length  (each interval's own frame)")
ax_ks.legend(fontsize=8)

ax_km.set_ylabel("curvature")
ax_km.set_title("curvature vs material frame  (all mapped to first bezier)")
ax_km.legend(fontsize=8)

ax_dk.axhline(0, color="k", lw=0.6)
ax_dk.set_ylabel("dkappa_in")
ax_dk.set_title("measured curvature change along material frame")
ax_dk.legend(fontsize=8)

ax_dp.axhline(0, color="k", lw=0.6)
ax_dp.set_ylabel("dkappa_in_pred")
ax_dp.set_title("predicted curvature change: existing + Figure 6-inspired arcs")
ax_dp.legend(fontsize=6, ncol=2)

ax_gr.axhline(0, color="k", lw=0.6)
ax_gr.set_xlabel("s₀  (arclength on first bezier)")
ax_gr.set_ylabel("gradient")
ax_gr.set_title("transverse log-strain gradient  (d(log λ)/dy)")
ax_gr.legend(fontsize=8)

# plt.tight_layout()
# plt.show()
for fig in [fig_ks, fig_km, fig_dk, fig_dp, fig_gr]:
    fig.tight_layout()

fig_ks.savefig(analysis_out + "curvature_vs_length.png", dpi=300)

fig_km.savefig(analysis_out + "curvature_material_frame.png", dpi=300)

fig_dk.savefig(analysis_out + "dkappa_in.png", dpi=300)

fig_dp.savefig(analysis_out + "dkappa_in_pred.png", dpi=300)

fig_gr.savefig(analysis_out + "gradient.png", dpi=300)
plt.show()
