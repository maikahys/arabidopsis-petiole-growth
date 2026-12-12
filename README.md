# Arabidopsis petiole growth analysis

## Setup on MacBook and Mac mini

Use the same Git revision and Python environment on both Macs. The Python
analysis uses NumPy, pandas, SciPy, matplotlib, networkx, bezier and openpyxl.
If the Mac mini already has a checkout, check `git status --short --branch`
and preserve any local edits before fetching and switching to the shared
revision. For a new checkout, clone
`https://github.com/maikahys/arabidopsis-petiole-growth.git` into a code directory.

Copy `config.example.json` to `config.local.json` at the root of each checkout
and fill in that Mac's existing DATA path. Git ignores `config.local.json`.
Use the directory containing `251226-27_Test66_S2`,
`251226-27_Test66_S3`, and `260116-17_Test69_S4`. Paths can be absolute or
relative to the checkout. Set the Mac mini path after checking where its DATA
folders reside.

From the checkout root, check the configured path without writing any outputs:

```sh
PYTHONPATH=PIPELINE python3 - <<'PYCODE'
from _local_paths import get_data_root

root = get_data_root()
print(root)
for name in ("251226-27_Test66_S2", "251226-27_Test66_S3", "260116-17_Test69_S4"):
    print(name, (root / name).is_dir())
PYCODE
```

## Python entry points

| Entry point | Existing specimen selection |
| --- | --- |
| `PIPELINE/RUN.py` | Test66_S3 |
| `PIPELINE/export_gradient_excel.py` | Test66_S2, Test66_S3, Test69_S4 |
| `PIPELINE/261123_export_cell_elongation_8h_smoothed.py` | Test69_S4 |
| `PIPELINE/261123_export_local_curvature_change_RUNmatched.py` | Test69_S4 |
| `figure6_model/RUN_figure6.py` | Test69_S4 |

Run these scripts with `python3` from the checkout root. Figure 6 imports
the analysis modules from the same checkout. The cell elongation exporter's
`--data-dir` and curvature exporter's `--data-root` accept an explicit
specimen directory with the expected filenames.

## Validate against existing results

Use identical input files and Python package versions when comparing revisions.
The scripts retain their existing output locations and can replace outputs
with the same filenames. For a safe comparison, use a separate checkout and
an independent copy of the specimen tree for each run. Avoid symlinking the
specimen tree or its output directories to the originals. The two standalone
exporters also accept `--output-dir` for a fresh destination.

Compare output filenames and numeric CSV values. For Excel, compare worksheet
names and cell values since workbook metadata can change between runs. Check
the plots and preserve the report of any differences. S3 X coordinate filenames
can differ between entry points. Use the filenames each entry point already
specifies.

The MorphoGraphX preprocessing scripts in `PIPELINE/mgx/` use their original
runtime, paths and view files. The configuration above covers the Python
analysis of the existing preprocessing outputs.
