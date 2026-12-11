#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export local curvature change calculated EXACTLY as in RUN(6).py.

Place this file in:
    261115_SCRIPTS_MAIKA_02/PIPELINE/
with _general_analysis.py one folder above, and run this script by itself.
RUN(6).py is NOT imported or modified.

This script uses _general_analysis.Period.run() itself. Therefore it reuses:
  * Bezier-derived 3D midline + analytic curvature vector
  * Signed in-plane / out-of-plane curvature components
  * Gaussian smoothing sigma = curvature_window / 2 (= 300 coordinate units
    for RUN's curvature_window=600), mode='reflect'
  * Cell-lineage mapping s(start) -> s(end) to subtract corresponding points
  * The same cell-lineage pruning / final-frame crop as RUN(6).py

IMPORTANT: this is NOT the raw difference of unsigned curvature magnitudes.
The saved 'dkappa_in_RUN' and 'dkappa_out_RUN' are exactly the signed
curvature components returned by RUN's _general_analysis.py, per interval.
The rates are an additional division by nominal 8 h and are not directly
returned by RUN.

NOTE ABOUT SIGN: PCA-defined plane normals have arbitrary sign. RUN aligns
normal signs WITHIN each interval, but not necessarily BETWEEN all 3
intervals. As a diagnostic, we also give optional values sign-aligned to
ZT0's plane normal. These are not the raw RUN outputs. Neither series is
automatically oriented so that positive means bending toward Adaxial.

Required packages: exactly the environment used by RUN(6).py (numpy, pandas,
scipy, networkx, bezier) plus matplotlib for the plots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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

ZT_LABELS = ["ZT0–8", "ZT8–16", "ZT16–24"]
ZT_FILES = ["ZT0-8", "ZT8-16", "ZT16-24"]
RUN_TAGS = TAGS


def resolve_inputs(data_root: Path, file_list: list[str]) -> list[str]:
    paths = [data_root / rel for rel in file_list]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "These required RUN(6) inputs were not found:\n  " + "\n  ".join(missing)
            + "\nCheck --data-root and the file lists at the top of the script."
        )
    return [str(path) for path in paths]


def export_curvature(data_root: Path, output_dir: Path,
                     growth_window: float = 600.0,
                     curvature_window: float = 600.0,
                     interval_hours: float = 8.0,
                     x_axis: str = "zt0",
                     hours_per_interval: list[float] | None = None) -> None:
    data_root = data_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    duration = ([interval_hours] * 3 if hours_per_interval is None
                else list(hours_per_interval))
    if len(duration) != 3 or any(h <= 0 for h in duration):
        raise ValueError("Exactly three positive interval durations are required")
    if curvature_window <= 0 or growth_window <= 0:
        raise ValueError("--curvature-window and --growth-window must be > 0")

    # Look in the parent folder of PIPELINE for the ORIGINAL implementation.
    project = Path(__file__).resolve().parent.parent
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    try:
        import _general_analysis as ga
    except ImportError as exc:
        raise ImportError(
            f"Could not import _general_analysis.py from {project}. "
            "Use the same Python environment as RUN(6).py; keep this script "
            "inside PIPELINE/."
        ) from exc

    # NOTE: Reuses the very same ga.Period() and ga.Measures.curvature_change()
    # as RUN(6).py; there is no independently reimplemented curvature formula.
    period = ga.Period(
        resolve_inputs(data_root, BEZ),
        resolve_inputs(data_root, COORD),
        resolve_inputs(data_root, DIST),
        resolve_inputs(data_root, SIDE),
        resolve_inputs(data_root, LONG),
        resolve_inputs(data_root, PARENTS),
        growth_window=growth_window,
        curvature_window=curvature_window,
    )
    print("Running the original _general_analysis.Period ...")
    period.run()
    material_maps = period.ref_frame()  # exactly the same material frame as RUN(6)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The plane normals are computed by ga.Measures.curvature_components().
    # Reference only for diagnostic, global sign-alignment across intervals.
    first_normal = np.asarray(period.intervals[0]["midline_0"].plane_normal)
    combined = []
    signs = []
    for i, bundle in enumerate(period.intervals):
        result = bundle["result"]
        hours_i = duration[i]
        start_midline = bundle["midline_0"]
        start_s = result["s"].to_numpy(dtype=float)
        zt0_s = np.asarray(material_maps[i](start_s), dtype=float)

        # These arrays are the ORIGINAL RUN values, no re-smoothing or refitting.
        delta_in = result["dkappa_in"].to_numpy(dtype=float)
        delta_out = result["dkappa_out"].to_numpy(dtype=float)

        # +1/-1 records whether RUN's arbitrary in-plane normal flipped
        # relative to ZT0. This adjustment is an OPTIONAL derived diagnostic.
        normal = np.asarray(start_midline.plane_normal)
        sign = 1 if float(np.dot(first_normal, normal)) >= 0 else -1
        signs.append(sign)

        # Recompute only the (already smoothed) signed kappa at t0 to facilitate
        # interpretation; the curvature CHANGE above is taken from RUN output.
        start_components = ga.Measures.curvature_components(
            start_midline, curvature_window
        )
        start_kappa_in = np.asarray(start_components["kappa_in"], dtype=float)
        start_kappa_out = np.asarray(start_components["kappa_out"], dtype=float)
        if not (len(start_s) == len(delta_in) == len(start_kappa_in)):
            raise RuntimeError(f"Different array lengths in interval {i}")

        frame = pd.DataFrame({
            "Specimen": data_root.name,
            "ZT interval": ZT_LABELS[i],
            "RUN interval tag": RUN_TAGS[i],
            "Distance from base (um; interval start)": start_s,
            "Distance from base (um; ZT0 material frame)": zt0_s,
            "RUN plane-normal sign vs ZT0 (diagnostic)": sign,
            "Local in-plane curvature at interval start (um^-1)": start_kappa_in,
            "Local out-of-plane curvature at interval start (um^-1)": start_kappa_out,
            "Local curvature change in-plane (um^-1) [RUN dkappa_in]": delta_in,
            "Local curvature change out-of-plane (um^-1) [RUN dkappa_out]": delta_out,
            "Local curvature change rate in-plane (um^-1 h^-1) [derived]": delta_in / hours_i,
            "Local curvature change rate out-of-plane (um^-1 h^-1) [derived]": delta_out / hours_i,
            "In-plane change sign-aligned to ZT0 (um^-1) [derived]": sign * delta_in,
            "In-plane rate sign-aligned to ZT0 (um^-1 h^-1) [derived]": sign * delta_in / hours_i,
            "In-plane curvature at interval end, mapped (um^-1) [derived]": start_kappa_in + delta_in,
            "Out-of-plane curvature at interval end, mapped (um^-1) [derived]": start_kappa_out + delta_out,
        })

        # Important: Do not round distance or collapse rows. RUN's grid has
        # unique 's' coordinates (nominally ~1 um apart). Keep raw sampling.
        csv_path = output_dir / f"local_curvature_change_{ZT_FILES[i]}.csv"
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
        valid = np.isfinite(delta_in)
        print(f"  {ZT_LABELS[i]}: {len(frame)} positions, "
              f"{valid.sum()} finite in-plane change values, "
              f"normal vs ZT0 sign={sign:+d}; saved {csv_path.name}")
        combined.append(frame)

    together = pd.concat(combined, ignore_index=True)
    together.to_csv(output_dir / "local_curvature_change_ALL.csv", index=False,
                    encoding="utf-8-sig", float_format="%.12g")

    plot_three_panels(combined, output_dir, x_axis=x_axis)

    with (output_dir / "README_units_and_methods.txt").open("w", encoding="utf-8") as f:
        f.write(
            "LOCAL CURVATURE: computed with the original _general_analysis.Period.\n"
            "Same selected inputs as RUN(6).py, specimen=%s, growth_window=%.8g, "
            "curvature_window=%.8g.\n" % (data_root.name, growth_window, curvature_window)
        )
        f.write(
            "RUN uses analytic Bezier curvature-vector components, Gaussian "
            "sigma = curvature_window/2, lineage-based s_start -> s_end, "
            "and subtracts the matched signed components.\n"
            "s coordinates and curvature units assume input Bezier points are "
            "calibrated in micrometres. Check this in the original MGX export.\n"
            "Raw dkappa_in and dkappa_out match RUN(6).py's result columns.\n"
            "Rate columns divide curvature CHANGE by interval durations (h): "
            + ", ".join(map(str, duration)) + "\n"
        )
        f.write(
            "The ZT0-material coordinate uses RUN's ref_frame() mapping. "
            "For a strictly unique monotonic x-grid, use interval-start s; "
            "the ZT0 material mapping can show non-monotonic artifacts if the "
            "polynomial inverse mapping is imperfect.\n"
            "A PCA plane normal can flip sign across intervals. ZT0 sign-aligned "
            "columns are derived diagnostics, NOT raw RUN values. They are NOT "
            "necessarily oriented toward Adaxial (+) / Abaxial (-).\n"
            f"Per-interval sign factors vs ZT0: {signs}\n"
        )
    print(f"\nDone. Outputs are in: {output_dir}")


def plot_three_panels(frames: list[pd.DataFrame], folder: Path,
                      x_axis: str) -> None:
    import matplotlib.pyplot as plt

    x_name = ("Distance from base (um; ZT0 material frame)" if x_axis == "zt0"
              else "Distance from base (um; interval start)")
    settings = [
        ("Local curvature change in-plane (um^-1) [RUN dkappa_in]",
         "Local curvature change (µm⁻¹)", "local_curvature_change_3intervals"),
        ("Local curvature change rate in-plane (um^-1 h^-1) [derived]",
         "Local curvature change rate (µm⁻¹ h⁻¹)", "local_curvature_change_rate_3intervals"),
    ]
    for y_name, ylabel, stem in settings:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True,
                                 constrained_layout=True)
        for ax, frame, title in zip(axes, frames, ZT_LABELS):
            x = frame[x_name].to_numpy(dtype=float)
            y = frame[y_name].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            order = np.argsort(x)
            ax.plot(x[order], y[order], color="#356F9B", lw=1.8)
            ax.axhline(0, color="0.4", lw=0.8, ls="--")
            ax.set(title=title, xlabel="Distance from base (µm)")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(ylabel)
        for suffix in ("png", "svg"):
            fig.savefig(folder / f"{stem}.{suffix}", dpi=300,
                        bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Standalone RUN-matched local curvature change exporter"
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(root),
        help="Specimen DATA folder (default: root selected above)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: <data-root>/analysis/local_curvature_RUNmatched_8h",
    )
    parser.add_argument("--curvature-window", type=float, default=600.0,
                        help="Exactly as RUN(6).py (default: 600 um)")
    parser.add_argument("--growth-window", type=float, default=600.0,
                        help="For identical Period run/cropping (default: 600 um)")
    parser.add_argument("--hours", type=float, default=8.0,
                        help="Nominal interval length, used only for rates (default: 8 h)")
    parser.add_argument("--hours-per-interval", type=float, nargs=3, default=None,
                        metavar=("H0", "H1", "H2"),
                        help="Override hours for each interval separately (3 values)")
    parser.add_argument("--x-axis", choices=("interval", "zt0"), default="zt0",
                        help="Plot in tracked ZT0 material frame (RUN default), or interval-start frame")
    args = parser.parse_args()
    output = args.output_dir or (args.data_root / "analysis" / "local_curvature_RUNmatched_8h")
    export_curvature(args.data_root, output, args.growth_window,
                     args.curvature_window, args.hours, args.x_axis,
                     args.hours_per_interval)


if __name__ == "__main__":
    main()
