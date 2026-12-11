
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.chart import ScatterChart, Series, Reference
from openpyxl.styles import Font, PatternFill

import _general_analysis as ga


# ============================================================
# 1. Settings
# ============================================================

BASE = Path(
    "/Users/maika/demura-lab/data/confocal/code/"
    "260626_SCRIPTS_MAIKA_02/DATA"
)

OUTPUT = BASE / "Gradient_vs_first_Bezier_S2_S3_S4.xlsx"

GROWTH_WINDOW = 600
CURVATURE_WINDOW = 600


# ============================================================
# 2. Input files
# Original file configurations from RUN.py
# ============================================================

DATASETS = {

    "S2": {
        "folder": "251226-27_Test66_S2",

        "bez": [
            "1D_0935_curvature_3.bez",
            "1D_1735_curvature_4.bez",
            "2D_0040_curvature_2.bez",
            "2D_0920_curvature_3_extended.bez",
        ],

        "coord": [
            "260413_1D_0935_x.csv",
            "260413_1D_1735_x.csv",
            "260414_2D_0040_x.csv",
            "260723_2D_0920_x.csv",
        ],

        "dist": [
            "260413_1D_0935_y.csv",
            "260413_1D_1735_1_y.csv",
            "260414_2D_0040_y.csv",
        ],

        "side": [
            "1D_0935_1D_1735/260413_1D_0935_parents_up-down.csv",
            "1D_1735_2D_0040/260413_1D_1735_parents_up-down.csv",
            "2D_0040_2D_0920/260414_2D_0040_parents_up-down.csv",
        ],

        "stretch": [
            "260330_1D_0935_1D_1735_long.csv",
            "260414_1D_1735_2D_0040_long.csv",
            "260505_2D_0040_2D_0920_long.csv",
        ],

        "parents": [
            "260723_1D_1735_parents.csv",
            "260723_2D_0040_parents.csv",
            "260723_2D_0920_parents.csv",
        ],

        "tags": [
            "1D_0935_1D_1735",
            "1D_1735_2D_0040",
            "2D_0040_2D_0920",
        ],
    },

    "S3": {
        "folder": "251226-27_Test66_S3",

        "bez": [
            "260430_1D_0955.bez",
            "260430_1D_1755.bez",
            "260430_2D_0105.bez",
            "260325_2D_0935.bez",
        ],

        "coord": [
            "260505_1D_0955_x.csv",
            "260505_1D_1744_x.csv",
            "260505_2D_0105_x.csv",
            "260325_2D_0935_x.csv",
        ],

        "dist": [
            "260505_1D_0955_y.csv",
            "260505_1D_1744_y.csv",
            "260505_2D_0105_y.csv",
        ],

        "side": [
            "1D_0955_1D_1755/260414_1D_0955_parents_up-down.csv",
            "1D_1744_2D_0105/260414_1D_1744_parents_up-down.csv",
            "2D_0105_2D_0935/260415_2D_0105_parents_up-down.csv",
        ],

        "stretch": [
            "260505_1D_0955_1D_1755_long.csv",
            "260505_1D_1744_2D_0105_long.csv",
            "260505_2D_0105_2D_0935_long.csv",
        ],

        "parents": [
            "260430_1D_1755_parents.csv",
            "260430_2D_0105_parents.csv",
            "260325_2D_0935_parents.csv",
        ],

        "tags": [
            "1D_0955_1D_1755",
            "1D_1744_2D_0105",
            "2D_0105_2D_0935",
        ],
    },

    "S4": {
        "folder": "260116-17_Test69_S4",

        "bez": [
            "260429_1D_0950_curvature_2.bez",
            "260429_1D_1800_curvature_2.bez",
            "260429_2D_0130_curvature_2.bez",
            "260424_2D_0955_curvature_2.bez",
        ],

        "coord": [
            "260415_1D_0950_x.csv",
            "260415_1D_1800_x.csv",
            "260415_2D_0130_x.csv",
            "260723_2D_0955_x.csv",
        ],

        "dist": [
            "260415_1D_0950_y.csv",
            "260415_1D_1800_y.csv",
            "260415_2D_0130_y.csv",
        ],

        "side": [
            "1D_0950_1D_1800/260415_1D_0950_parents_up-down.csv",
            "1D_1800-2D_0130/260415_1D_1800_parents_up-down.csv",
            "2D_0130-2D_0955/260415_2D_0130_parents_up-down.csv",
        ],

        "stretch": [
            "260211_1D_0950_1D_1800_long.csv",
            "260211_1D_1800-2D_0130_long.csv",
            "260211_2D_0130-2D_0955_long.csv",
        ],

        "parents": [
            "260723_parents_1D_1800.csv",
            "260723_parents_2D_0130.csv",
            "260723_parents_2D_0955.csv",
        ],

        "tags": [
            "1D_0950_1D_1800",
            "1D_1800-2D_0130",
            "2D_0130-2D_0955",
        ],
    },
}


SUBFOLDERS = {
    "bez": "bezier/computed",
    "coord": "heatmaps/X",
    "dist": "heatmaps/Y",
    "side": "heatmaps/Draft",
    "stretch": "heatmaps/LONG",
    "parents": "parents",
}


# ============================================================
# 3. Calculate gradient and transform to first Bezier
# ============================================================

def calculate_gradient(config):

    root = BASE / config["folder"]

    paths = {
        key: [
            str(root / subfolder / filename)
            for filename in config[key]
        ]
        for key, subfolder in SUBFOLDERS.items()
    }

    # Validate file paths before calculation
    missing = [
        path
        for values in paths.values()
        for path in values
        if not Path(path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing input files:\n" + "\n".join(missing)
        )

    # Run the original analysis pipeline
    period = ga.Period(
        paths["bez"],
        paths["coord"],
        paths["dist"],
        paths["side"],
        paths["stretch"],
        paths["parents"],
        growth_window=GROWTH_WINDOW,
        curvature_window=CURVATURE_WINDOW,
    )

    period.run()

    # Map each interval to the first Bezier's material frame
    ref_maps = period.ref_frame()

    curves = []

    for i, (tag, bundle) in enumerate(
        zip(config["tags"], period.intervals)
    ):

        result = bundle["result"]

        # Original arclength at the start of this interval
        s = result["s"].to_numpy(dtype=float)

        # Position mapped to the first Bezier
        s0 = np.asarray(ref_maps[i](s), dtype=float)

        # Calculated gradient
        gradient = result["gradient"].to_numpy(dtype=float)

        # Remove missing / invalid numeric values
        valid = np.isfinite(s0) & np.isfinite(gradient)

        s0 = s0[valid]
        gradient = gradient[valid]

        # Sort for Excel line plotting
        order = np.argsort(s0)

        curves.append({
            "tag": tag,
            "s0": s0[order],
            "gradient": gradient[order],
        })

    return curves


# ============================================================
# 4. Create Excel worksheet and editable scatter chart
# ============================================================

def add_sheet(workbook, sheet_name, curves):

    ws = workbook.create_sheet(sheet_name)

    ws["A1"] = f"{sheet_name} - Growth gradient"
    ws["A1"].font = Font(size=16, bold=True)

    ws["A2"] = (
        "X: arclength on first Bezier (material frame) | "
        "Y: transverse log-strain gradient"
    )

    ws["A3"] = f"Growth window: {GROWTH_WINDOW}"

    chart = ScatterChart()
    chart.title = f"{sheet_name} - Gradient vs first Bezier"
    chart.x_axis.title = "Position on first Bezier (um)"
    chart.y_axis.title = "Gradient (1/um)"
    chart.scatterStyle = "line"
    chart.width = 23
    chart.height = 13
    chart.legend.position = "b"

    colors = ["2878B5", "DE7A39", "32936F"]

    for i, curve in enumerate(curves):

        x_col = i * 2 + 1
        y_col = x_col + 1

        tag = curve["tag"]

        ws.cell(5, x_col, f"s0 - {tag}")
        ws.cell(5, y_col, f"Gradient - {tag}")

        for col in (x_col, y_col):
            cell = ws.cell(5, col)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(
                "solid",
                fgColor=colors[i % len(colors)]
            )

        for row, (s0, grad) in enumerate(
            zip(curve["s0"], curve["gradient"]),
            start=6
        ):
            ws.cell(row, x_col, float(s0))
            ws.cell(row, y_col, float(grad))

        last_row = 5 + len(curve["s0"])

        ws.column_dimensions[
            openpyxl.utils.get_column_letter(x_col)
        ].width = 22

        ws.column_dimensions[
            openpyxl.utils.get_column_letter(y_col)
        ].width = 31

        if last_row < 6:
            continue

        x_values = Reference(
            ws,
            min_col=x_col,
            min_row=6,
            max_row=last_row
        )

        y_values = Reference(
            ws,
            min_col=y_col,
            min_row=6,
            max_row=last_row
        )

        series = Series(
            y_values,
            x_values,
            title=tag
        )

        series.marker.symbol = "none"
        series.graphicalProperties.line.solidFill = (
            colors[i % len(colors)]
        )
        series.graphicalProperties.line.width = 24000

        chart.series.append(series)

    ws.add_chart(chart, "I5")
    ws.freeze_panes = "A6"


# ============================================================
# 5. Process all datasets and save a single Excel workbook
# ============================================================

def main():

    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)

    for sheet_name, config in DATASETS.items():

        print(f"Processing {sheet_name}: {config['folder']}")

        curves = calculate_gradient(config)

        add_sheet(workbook, sheet_name, curves)

        for curve in curves:
            print(
                f"  {curve['tag']}: "
                f"{len(curve['s0'])} valid points"
            )

    workbook.save(OUTPUT)

    print("\nFinished!")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
