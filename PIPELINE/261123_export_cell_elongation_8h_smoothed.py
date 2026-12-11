#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone cell-elongation exporter that REUSES the precise RUN(6) growth fit.

Put this script in: 261115_SCRIPTS_MAIKA_02/PIPELINE/
Run THIS script; no edits to RUN(6).py are required.

It imports the existing _general_analysis.py from the project root and uses
Period(... growth_window=600).run() so the windowed regression, Gaussian smoothing,
and the final-timepoint lineage cropping are identical to RUN(6).py.

CRITICAL DATA DEFINITION (confirmed against _general_analysis.py):
    LONG CSV contains stretch ratio lambda = L_end / L_start (NOT log stretch).
    true/hencky strain = log(lambda)
    8h cell elongation (%) = 100 * (lambda - 1)

RUN's growth_gradient fits log(lambda) ~ a(s) * signed_y + b(s) within each
600-µm sliding window (s +/- 300 µm), then Gaussian-smooths a and b with
sigma=300 µm along the midline. It is NOT a within-side Gaussian cell average.

For cellwise output we evaluate the fitted model AT EACH CELL'S signed_y:
    fitted_logstretch_i = b(s_i) + a(s_i)*signed_y_i
    fitted_growth_i (%) = 100*(exp(fitted_logstretch_i)-1)

Two supplementary curve-ready CSVs are produced:
  * side_profiles: same RUN fit evaluated at each side's locally observed median
    signed transverse position (within +/- 300 µm). This is a visualization
    convention, NOT an additional method used within RUN(6).py.
  * growth_model: the exact midline b(s), a(s) output from RUN's model.

Distances: interval-start s (µm) and tracked ZT0 material coordinate (µm).
The inverse material mapping is also reused from _general_analysis.Period.ref_frame().

Requires the same Python environment/dependencies used for RUN(6).py:
    numpy, pandas, scipy, networkx, bezier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# This file resides in PIPELINE/; _general_analysis.py resides one level above.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
try:
    import _general_analysis as ga
except ImportError as exc:
    raise SystemExit(
        f"Failed to import _general_analysis.py or its dependencies from {PROJECT_DIR}.\n"
        "Use the same Python environment that successfully runs RUN(6).py.\n"
        f"Original error: {exc}"
    ) from exc

# ── Paths, mirroring RUN(6).py / mgx/compute_params.py ──────────────────────────
# To analyze another specimen, switch the 'root' AND the active filenames in
# BEZ, COORD, DIST, SIDE, LONG, PARENTS and TAGS to the SAME specimen.
# For a different Mac/Linux computer but the SAME specimen, change only root.
# root = "/Users/maikahys/Academic/inshi/NAIST/出村研/data/conforcal_images/code/261115_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S2/"
# root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S2/"
# root = "/Users/maikahys/Academic/inshi/NAIST/出村研/data/conforcal_images/code/261115_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S3/"
# root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/251226-27_Test66_S3/"
root = "/Users/maikahys/Academic/inshi/NAIST/出村研/data/conforcal_images/code/261115_SCRIPTS_MAIKA_02/DATA/260116-17_Test69_S4/"
# root = "/Users/maika/demura-lab/data/confocal/code/260626_SCRIPTS_MAIKA_02/DATA/260116-17_Test69_S4/"

# Per-timepoint inputs (four timepoints): Bezier curves + longitudinal x coords.
# Files below are RELATIVE to 'root'. Only one specimen's entries should be active.
BEZ = [
    # Test66_S2
    # "bezier/computed/1D_0935_curvature_3.bez",
    # "bezier/computed/1D_1735_curvature_4.bez",
    # "bezier/computed/2D_0040_curvature_2.bez",
    # "bezier/computed/2D_0920_curvature_3_extended.bez",
    # Test66_S3 (active)
    # "bezier/computed/260430_1D_0955.bez",
    # "bezier/computed/260430_1D_1755.bez",
    # "bezier/computed/260430_2D_0105.bez",
    # "bezier/computed/260325_2D_0935.bez",
    # Test69_S4
    "bezier/computed/260429_1D_0950_curvature_2.bez",
    "bezier/computed/260429_1D_1800_curvature_2.bez",
    "bezier/computed/260429_2D_0130_curvature_2.bez",
    "bezier/computed/260424_2D_0955_curvature_2.bez",
]
COORD = [
    # Test66_S2
    # "heatmaps/X/260413_1D_0935_x.csv",
    # "heatmaps/X/260413_1D_1735_x.csv",
    # "heatmaps/X/260414_2D_0040_x.csv",
    # "heatmaps/X/260723_2D_0920_x.csv",
    # Test66_S3 (active)
    # "heatmaps/X/261123_1D_0955_x.csv",
    # "heatmaps/X/261123_1D_1744_x.csv",
    # "heatmaps/X/261123_2D_0105_x.csv",
    # "heatmaps/X/261123_2D_0935_x.csv",
    # Test69_S4
    "heatmaps/X/260415_1D_0950_x.csv",
    "heatmaps/X/260415_1D_1800_x.csv",
    "heatmaps/X/260415_2D_0130_x.csv",
    "heatmaps/X/260723_2D_0955_x.csv",
]

# Per-interval-start inputs: unsigned distance from midline (y) and Side 4/3.
DIST = [
    # Test66_S2
    # "heatmaps/Y/260413_1D_0935_y.csv",
    # "heatmaps/Y/260413_1D_1735_1_y.csv",
    # "heatmaps/Y/260414_2D_0040_y.csv",
    # Test66_S3 (active)
    # "heatmaps/Y/260505_1D_0955_y.csv",
    # "heatmaps/Y/260505_1D_1744_y.csv",
    # "heatmaps/Y/260505_2D_0105_y.csv",
    # Test69_S4
    "heatmaps/Y/260415_1D_0950_y.csv",
    "heatmaps/Y/260415_1D_1800_y.csv",
    "heatmaps/Y/260415_2D_0130_y.csv",
]
SIDE = [
    # Test66_S2
    # "heatmaps/Draft/1D_0935_1D_1735/260413_1D_0935_parents_up-down.csv",
    # "heatmaps/Draft/1D_1735_2D_0040/260413_1D_1735_parents_up-down.csv",
    # "heatmaps/Draft/2D_0040_2D_0920/260414_2D_0040_parents_up-down.csv",
    # Test66_S3 (active)
    # "heatmaps/Draft/1D_0955_1D_1755/260414_1D_0955_parents_up-down.csv",
    # "heatmaps/Draft/1D_1744_2D_0105/260414_1D_1744_parents_up-down.csv",
    # "heatmaps/Draft/2D_0105_2D_0935/260415_2D_0105_parents_up-down.csv",
    # Test69_S4
    "heatmaps/Draft/1D_0950_1D_1800/260415_1D_0950_parents_up-down.csv",
    "heatmaps/Draft/1D_1800-2D_0130/260415_1D_1800_parents_up-down.csv",
    "heatmaps/Draft/2D_0130-2D_0955/260415_2D_0130_parents_up-down.csv",
]

# Per-interval inputs: longitudinal stretch and t1 -> t0 cell lineage.
LONG = [
    # Test66_S2
    # "heatmaps/LONG/260330_1D_0935_1D_1735_long.csv",
    # "heatmaps/LONG/260414_1D_1735_2D_0040_long.csv",
    # "heatmaps/LONG/260505_2D_0040_2D_0920_long.csv",
    # Test66_S3 (active)
    # "heatmaps/LONG/260505_1D_0955_1D_1755_long.csv",
    # "heatmaps/LONG/260505_1D_1744_2D_0105_long.csv",
    # "heatmaps/LONG/260505_2D_0105_2D_0935_long.csv",
    # Test69_S4
    "heatmaps/LONG/260211_1D_0950_1D_1800_long.csv",
    "heatmaps/LONG/260211_1D_1800-2D_0130_long.csv",
    "heatmaps/LONG/260211_2D_0130-2D_0955_long.csv",
]
PARENTS = [
    # Test66_S2
    # "parents/260723_1D_1735_parents.csv",
    # "parents/260723_2D_0040_parents.csv",
    # "parents/260723_2D_0920_parents.csv",
    # Test66_S3 (active)
    # "parents/260430_1D_1755_parents.csv",
    # "parents/260430_2D_0105_parents.csv",
    # "parents/260325_2D_0935_parents.csv",
    # Test69_S4
    "parents/260723_parents_1D_1800.csv",
    "parents/260723_parents_2D_0130.csv",
    "parents/260723_parents_2D_0955.csv",
]

# Interval names: same order as the six lists above.
# TAGS = ["1D_0935_1D_1735", "1D_1735_2D_0040", "2D_0040_2D_0920"]  # Test66_S2
# TAGS = ["1D_0955_1D_1755", "1D_1744_2D_0105", "2D_0105_2D_0935"]  # Test66_S3
TAGS = ["1D_0950_1D_1800", "1D_1800-2D_0130", "2D_0130-2D_0955"]  # Test69_S4

DEFAULT_DATA_DIR = Path(root)
WINDOW_UM = 600.0
ZT_NAMES = ["ZT0–8", "ZT8–16", "ZT16–24"]
ZT_SLUGS = ["ZT0-8", "ZT8-16", "ZT16-24"]


def paths(data_dir: Path, relative):
    p = [data_dir / name for name in relative]
    missing = [str(f) for f in p if not f.is_file()]
    if missing:
        raise FileNotFoundError("Missing RUN(6) input files:\n" + "\n".join(missing))
    return [str(f) for f in p]


def save_csv(frame: pd.DataFrame, destination: Path) -> None:
    frame.to_csv(destination, index=False, encoding="utf-8-sig", float_format="%.9g")


def export(data_dir: Path, output_dir: Path, growth_window: float, grid_step: float,
           side_min_cells: int) -> None:
    data_dir = data_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Same exact pipeline code, including cell lineage pruning and growth gradient.
    period = ga.Period(
        paths(data_dir, BEZ), paths(data_dir, COORD), paths(data_dir, DIST),
        paths(data_dir, SIDE), paths(data_dir, LONG), paths(data_dir, PARENTS),
        growth_window=growth_window,
        curvature_window=growth_window,
    )
    period.run()
    to_ZT0 = period.ref_frame()
    all_cells, all_curves, all_models = [], [], []

    for i, bundle in enumerate(period.intervals):
        zt, slug, tag = ZT_NAMES[i], ZT_SLUGS[i], TAGS[i]
        measured = bundle["heat"].cells.copy()
        model = bundle["result"].copy()
        s = measured["s"].to_numpy(dtype=float)
        y = measured["signed_distance"].to_numpy(dtype=float)
        lam = measured["stretch"].to_numpy(dtype=float)
        eps = measured["strain"].to_numpy(dtype=float)

        # Recover side from original labels, not inferred from the sign of y.
        side_map = ga.Heatmaps._read_map(str(data_dir / SIDE[i]))
        side_codes = np.array([side_map.get(int(lab), np.nan)
                               for lab in measured["label"].to_numpy()], dtype=float)
        valid = np.isin(side_codes, [3.0, 4.0]) & np.isfinite(lam) & (lam > 0)
        if not np.all(valid):
            print(f"  {zt}: excluded {int((~valid).sum())} cells with invalid side/stretch")
            measured = measured.loc[valid].reset_index(drop=True)
            s, y, lam, eps, side_codes = (v[valid] for v in (s, y, lam, eps, side_codes))
        side_codes = side_codes.astype(int)
        sides = np.where(side_codes == 4, "Adaxial", "Abaxial")

        # Use RUN's *already Gaussian-smoothed* regression coefficients.
        positions = model["s"].to_numpy(dtype=float)
        baseline = np.interp(s, positions, model["baseline"].to_numpy(dtype=float))
        gradient = np.interp(s, positions, model["gradient"].to_numpy(dtype=float))
        fitted_eps = baseline + gradient * y
        s_0 = np.asarray(to_ZT0[i](s), dtype=float)

        cells = pd.DataFrame({
            "Specimen": data_dir.name,
            "ZT interval": zt,
            "Interval tag": tag,
            "Cell ID (start)": measured["label"].to_numpy(),
            "Side code": side_codes,
            "Side": sides,
            "Distance from base (um; interval start)": s,
            "Distance from base (um; ZT0 material frame)": s_0,
            "Signed transverse distance from midline (um)": y,
            "LONG stretch ratio lambda (raw)": lam,
            "Log strain ln(lambda) (raw)": eps,
            "Cell elongation 8h (%) (raw)": 100.0 * (lam - 1.0),
            "RUN-smoothed baseline ln(lambda)": baseline,
            "RUN-smoothed transverse gradient (ln(lambda)/um)": gradient,
            "RUN-model fitted log strain at cell": fitted_eps,
            "Cell elongation 8h (%) (RUN-model fitted)": 100.0 * np.expm1(fitted_eps),
        })
        cells = cells.sort_values(["Side code", "Distance from base (um; interval start)"])
        save_csv(cells, output_dir / f"cell_elongation_cellwise_{slug}.csv")
        all_cells.append(cells)

        # Export the exact fitted spatial functions, on the RUN sampled grid (~1um).
        m = model[["s", "baseline", "gradient", "gradient_std",
                   "baseline_stretch", "gradient_stretch"]].copy()
        m.insert(0, "ZT interval", zt)
        m.insert(0, "Specimen", data_dir.name)
        m["Distance from base (um; ZT0 material frame)"] = np.asarray(
            to_ZT0[i](m["s"].to_numpy(dtype=float)), dtype=float)
        m = m.rename(columns={
            "s": "Distance from base (um; interval start)",
            "baseline": "RUN-smoothed baseline ln(lambda)",
            "gradient": "RUN-smoothed gradient ln(lambda)/um",
            "gradient_std": "RUN-smoothed gradient SE",
            "baseline_stretch": "RUN-smoothed baseline lambda (fit in lambda space)",
            "gradient_stretch": "RUN-smoothed gradient lambda/um (fit in lambda space)",
        })
        save_csv(m, output_dir / f"RUN_growth_model_{slug}.csv")
        all_models.append(m)

        # For visualization ONLY, evaluate RUN's model at each SIDE's locally
        # observed median transverse position. RUN does not perform this step.
        half_window = growth_window / 2.0
        curve_rows = []
        s_grid = np.arange(0, positions[-1] + grid_step * 0.5, grid_step)
        for side_code, side_label in [(4, "Adaxial"), (3, "Abaxial")]:
            mask = side_codes == side_code
            side_s, side_y = s[mask], y[mask]
            if not len(side_s):
                continue
            for x in s_grid:
                tol = 1e-6  # Numerical tolerance in µm

                # Allow estimation at the basal end (x = 0).
                # Do not extend beyond the distal end.
                if x > side_s.max() + tol:
                    continue
                win = (side_s >= x - half_window) & (side_s < x + half_window)
                n = int(win.sum())
                if n < side_min_cells:
                    continue
                y_representative = float(np.median(side_y[win]))
                b = float(np.interp(x, positions, model["baseline"].to_numpy()))
                a = float(np.interp(x, positions, model["gradient"].to_numpy()))
                if not np.isfinite(a) or not np.isfinite(b):
                    continue
                fitted = 100.0 * np.expm1(b + a * y_representative)
                curve_rows.append({
                    "Specimen": data_dir.name,
                    "ZT interval": zt,
                    "Side code": side_code,
                    "Side": side_label,
                    "Distance from base (um; interval start)": x,
                    "Distance from base (um; ZT0 material frame)": float(to_ZT0[i](x)),
                    "Representative signed transverse distance (um; local median)": y_representative,
                    "Cells used to define representative side position (n)": n,
                    "Cell elongation 8h (%) (RUN model at side position)": fitted,
                })
        curves = pd.DataFrame(curve_rows, columns=[
            "Specimen", "ZT interval", "Side code", "Side",
            "Distance from base (um; interval start)",
            "Distance from base (um; ZT0 material frame)",
            "Representative signed transverse distance (um; local median)",
            "Cells used to define representative side position (n)",
            "Cell elongation 8h (%) (RUN model at side position)",
        ])
        save_csv(curves, output_dir / f"cell_elongation_side_profiles_{slug}.csv")
        all_curves.append(curves)
        print(f"  {zt}: raw+fitted cells {len(cells)} (Ad {(side_codes==4).sum()}, "
              f"Ab {(side_codes==3).sum()}); profile positions {len(curves)}")

    save_csv(pd.concat(all_cells, ignore_index=True),
             output_dir / "cell_elongation_cellwise_ALL.csv")
    save_csv(pd.concat(all_curves, ignore_index=True),
             output_dir / "cell_elongation_side_profiles_ALL.csv")
    save_csv(pd.concat(all_models, ignore_index=True),
             output_dir / "RUN_growth_model_ALL.csv")
    (output_dir / "READ_ME.txt").write_text(
        "RUN-matched cell elongation exports.\n"
        "IMPORTANT: LONG CSV stores stretch ratio lambda (not log lambda).\n"
        "Raw 8h elongation (%) = 100*(lambda-1).\n"
        "Window: longitudinal s in [center-W/2, center+W/2), W=600 um by default.\n"
        "RUN regression: ln(lambda) = gradient(s)*signed_y + baseline(s).\n"
        "Both coefficients are smoothed with scipy.ndimage.gaussian_filter1d\n"
        "at sigma=W/2 in um, using mode='reflect' (sample spacing = 1um).\n"
        "cellwise_* includes direct raw cell data and RUN-model-predicted cell values.\n"
        "side_profiles_* evaluates the RUN-smoothed model at each side's locally\n"
        "observed median y; this PROFILE evaluation is new, not part of RUN(6).py.\n"
        "Distances are per-interval start, plus optional mapped ZT0 material coords.\n"
        "RUN's final-timepoint lineage crop is preserved through Period.run().\n"
        "Side 4=Adaxial, side 3=Abaxial. Never treat cells as independent plants.\n",
        encoding="utf-8"
    )
    print(f"\nSaved CSV files to: {output_dir}")
    print("Plot: cellwise raw dots; overlay side_profiles curves (same Side and ZT).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--growth-window", type=float, default=WINDOW_UM,
                   help="Sliding longitudinal window width in um (default 600)")
    p.add_argument("--grid-step", type=float, default=25.0,
                   help="Distance step for optional side-profile CSV (default 25 um)")
    p.add_argument("--side-min-cells", type=int, default=3)
    args = p.parse_args()
    if args.growth_window <= 0 or args.grid_step <= 0 or args.side_min_cells <= 0:
        p.error("growth-window, grid-step and side-min-cells must be positive")
    out = args.output_dir or (args.data_dir / "analysis" / "cell_elongation_8h_RUNmatched")
    export(args.data_dir, out, args.growth_window, args.grid_step, args.side_min_cells)


if __name__ == "__main__":
    main()
