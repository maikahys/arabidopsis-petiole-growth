#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 19 12:10:00 2026

@author: Benjamin Lapointe
"""

"""
Curve-level analysis. Each midline (its geometry along arclength + the per-sample descriptors from
_general_analysis) is saved as one csv per interval, and per-interval data is used to:
  - add_reference: compute the expected in-plane curvature change (-gradient * baseline),
  - local_r: compute the signed local agreement (concordance) between measured and expected,
  - plot_cell_comparison: scatter of measured vs predicted at actual cell positions.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


# blues getting darker through time: light blue -> sky blue -> navy, one per timepoint interval
BLUES = ["lightblue", "blue", "navy"]


def _color(i):
    return BLUES[i % len(BLUES)]


# save one curve: midline geometry (x, y, z along arclength) + every per-sample descriptor -> csv
def save_curve(midline, result, path):

    curve = result.copy()

    # carry the 3d geometry next to s, so the curve can be plotted in space directly
    xyz = midline.points
    curve.insert(1, "x", xyz[:, 0])
    curve.insert(2, "y", xyz[:, 1])
    curve.insert(3, "z", xyz[:, 2])

    os.makedirs(os.path.dirname(path), exist_ok=True)
    curve.to_csv(path, index=False)

    return path


# prediction: -gradient * baseline  (log-strain gradient × midline log-strain).
# gradient = d(log stretch)/dy captures the transverse heterogeneity (side-to-middle relative
# difference); baseline = log stretch at y=0 captures the overall growth rate. their product
# is the main predictor for in-plane curvature change.
def add_reference(curve):

    curve["dkappa_in_pred"] = -curve["gradient"] * curve["baseline"]
    curve["dkappa_total"]   = curve["dkappa_in"] + curve["dkappa_out"]

    return curve


# local agreement between a measured curvature change and the model prediction along the curve: the
# SIGNED pearson correlation (r, -1..1) within a sliding window in s. +1 where the measured change
# tracks the prediction (including matching sign inversions), -1 where it goes the opposite way, ~0
# where it doesn't track. signed so curvature inversions are scored correctly (the global sign is
# in the geometric frame -- see curvature_components). run add_reference first. meas picks which
# measured change (dkappa_in / dkappa_out / dkappa_total); out names the stored column.
def local_r(curve, window, meas="dkappa_in", out="concordance", pred="dkappa_in_pred"):

    s = curve["s"].to_numpy()
    pred_arr = curve[pred].to_numpy()
    meas_arr = curve[meas].to_numpy()

    half = 0.5 * window
    r = np.full(s.shape, np.nan)

    for i, c in enumerate(s):
        # samples within the local window, where both measured and predicted are finite
        w = (s >= c - half) & (s < c + half)
        p, m = pred_arr[w], meas_arr[w]
        ok = np.isfinite(p) & np.isfinite(m)

        if np.count_nonzero(ok) < 3 or np.std(p[ok]) == 0 or np.std(m[ok]) == 0:
            continue

        r[i] = np.corrcoef(p[ok], m[ok])[0, 1]

    curve[out] = r
    return curve


# scatter of measured vs predicted dkappa_in at cell-centroid positions, one point per cell per
# interval. gradient, baseline, and dkappa_in are interpolated from the bezier result grid to each
# cell's arclength coordinate -- one honest data point per actual measurement, not per bezier sample.
# legend shows pearson r and NRMSE (RMSE / std(measured)); y = x is perfect agreement.
def plot_cell_comparison(bundles, tags, figsize=(6, 5)):

    fig, ax = plt.subplots(figsize=figsize)

    for i, (tag, bundle) in enumerate(zip(tags, bundles)):
        result = bundle["result"]
        cell_s = bundle["heat"].cells["s"].to_numpy()
        s_grid = result["s"].to_numpy()

        def at_cells(col):
            return interp1d(s_grid, result[col].to_numpy(),
                            bounds_error=False, fill_value=np.nan)(cell_s)

        pred = -at_cells("gradient") * at_cells("baseline")
        meas = at_cells("dkappa_in")

        ok = np.isfinite(pred) & np.isfinite(meas)
        p, m = pred[ok], meas[ok]
        if len(p) < 2:
            continue

        rmse  = np.sqrt(np.mean((p - m) ** 2))
        nrmse = rmse / m.std()
        r     = np.corrcoef(p, m)[0, 1]

        ax.scatter(p, m, s=10, alpha=0.5, color=_color(i),
                   label=f"{tag}  r={r:+.2f}  NRMSE={nrmse:.2f}")

    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("predicted  (−gradient × baseline)")
    ax.set_ylabel("measured  dkappa_in")
    ax.set_title("differential growth prediction  (cell level)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
