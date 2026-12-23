# Strawberry canopy volume and dry biomass estimation

This repository contains 3D point clouds, destructive measurements, and model results for 20 potted strawberry plants. It accompanies the study *3D Phenotyping for Biomass Estimation of Strawberry Plants*.

The study examines how gaps between leaves affect canopy volume estimates. A single hull can enclose empty space between widely separated leaves. The multi-cluster method divides each horizontal layer into clusters, fits a concave hull to each cluster, and removes interior holes before combining the layer volumes.

## Explore the results

Start with the [multi-cluster biomass workbook](Result/multi_cluster_concave_hole_removed/biomass/rmse/5_fold/cv_results.xlsx). Download it and open the `summary` sheet for overall performance, `per_fold` for fitted parameters and metrics, or `test_predictions` for individual plants. To inspect the parameter search, download a [fold trace](Result/multi_cluster_concave_hole_removed/biomass/rmse/5_fold/fold_1_trace.html) and open it in a browser.

### Dry biomass estimates

| Method | Mean R² | RMSE (g) | MAPE (%) | Plant-level MAE (g) | Plants with MAE > 0.5 g |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B. Layer-based convex hull](Result/single_cluster_convex/biomass/rmse/5_fold/cv_results.xlsx) | 0.81 | 1.14 | 34.22 | 0.89 | 14/20 |
| [C. Layer-based concave hull](Result/single_cluster_concave/biomass/rmse/5_fold/cv_results.xlsx) | 0.81 | 0.97 | 28.79 | 0.75 | 12/20 |
| [D. Layer-based multi-cluster concave hull](Result/multi_cluster_concave_hole_removed/biomass/rmse/5_fold/cv_results.xlsx) | **0.92** | **0.38** | **11.31** | **0.29** | **2/20** |

The study used five splits. In each split, four plants were used to tune parameters and fit the biomass model. The remaining 16 were used for testing. Each plant therefore has four test predictions, giving 80 rows per workbook.

- **Fold metrics** are averaged across the five splits. R² is the squared Pearson correlation between measured and predicted values. RMSE is root mean square error. MAPE is mean absolute percentage error.
- **Plant-level MAE** is the mean of the four absolute prediction errors for each plant. The table reports the average across 20 plants and the count exceeding 0.5 g before rounding.

[Method A, the whole-plant 3D convex hull](Result/convex_hull_volume_results.csv), is a separate baseline. Its biomass regression was fitted and evaluated on all 20 plants, so the table above compares only the three methods evaluated on held-out plants.

## Data and files

| Path | Contents |
| --- | --- |
| [pointclouds/](pointclouds/) | One reconstructed PLY point cloud per plant |
| [20250910_Indoor_Biomass_GT.xlsx](20250910_Indoor_Biomass_GT.xlsx) | Genotype, fresh biomass (g), volume (mL), dry biomass (g), and density (g/mL), in that order |
| [ParameterOptimization.py](ParameterOptimization.py) | Runs the five splits, fits a volume-to-biomass scale factor, evaluates predictions, and exports results |
| [Result/](Result/) | Saved workbooks and search traces for three hull methods and two tuning targets, plus the baseline CSV |

The filename without `.ply` must match the first column of the measurement workbook. For example, `19_35_19.ply` maps to `19_35_19`. Keep suffixes such as `_1` because they distinguish different plants. The script uses column positions to read measurements and excludes plants missing the selected target.

## Recalculate plant-level errors

The following example reads the saved results without running the optimizer. From the repository root, install `pandas` and `openpyxl` and run this Python code.

```python
from pathlib import Path
import pandas as pd

for file in sorted(Path("Result").glob("*/biomass/rmse/5_fold/cv_results.xlsx")):
    df = pd.read_excel(file, sheet_name="test_predictions")
    errors = (df["Pred Biomass (g)"] - df["Dry Biomass (g)"]).abs()
    mae = errors.groupby(df["Genotype"]).mean()
    print(file.parts[1], f"MAE = {mae.mean():.2f} g", f"above 0.5 g = {(mae > 0.5).sum()}")
```

## Run parameter optimization

> **Reproduction requirements:** The current checkout lacks two files used by the runner. Restore the original `dfs_tuner_v4.py` module and its dependencies, and supply the `dfs_trace.html` template before running a new optimization. The saved workbooks and traces can be inspected independently.

1. Place `dfs_tuner_v4.py` beside `ParameterOptimization.py` or make it importable through `PYTHONPATH`. The script expects the trace template at `../visualization/dfs_trace.html` relative to the script directory. If you keep it elsewhere, update both `TEMPLATE_HTML` assignments.
2. Install the Python packages used by the runner.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install numpy pandas scipy matplotlib openpyxl
   ```

3. In the configuration section of `ParameterOptimization.py`, replace the two machine-specific input paths with the following settings.

   ```python
   BASE_DIR = os.path.dirname(os.path.abspath(__file__))
   ROOT_DIR = os.path.join(BASE_DIR, "pointclouds")
   GT_XLSX = os.path.join(BASE_DIR, "20250910_Indoor_Biomass_GT.xlsx")
   ```

4. Choose one method and one target per run. For example, to reproduce the configuration for Method D in the table, set the following values before `OUT_DIR` is defined.

   ```python
   HULL_METHOD = HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED
   TUNE_TARGET = "biomass"
   LOSS_FN = "rmse"
   ```

5. Run the script from the repository root.

   ```bash
   python ParameterOptimization.py
   ```

### Configuration

| Setting | Default | Options or meaning |
| --- | --- | --- |
| `HULL_METHOD` | `HULL_METHOD_SINGLE_CONCAVE` | Also accepts `HULL_METHOD_SINGLE_CONVEX` and `HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED` |
| `TUNE_TARGET` | `"biomass"` | Dry biomass in grams or `"volume"` in milliliters |
| `LOSS_FN` | `"rmse"` | Also accepts `"r2"` and `"mape"` |
| `N_FOLDS`, `SEED` | `5`, `42` | Number of splits and random seed |
| `MAX_EVALS`, `PATIENCE` | `400`, `3` | Search limits |
| `SAVE_LAYER_PLOTS` | `False` | Enable to save layer images for test plants |

All three methods use voxel size and layer thickness. Method D also uses a DBSCAN neighborhood radius. The runner fits a linear biomass model through the origin using the tuning plants in each split.

### Output location

The runner writes new files to `../results/v4/<method>/<target>/<loss>/<N>_fold/` relative to the script directory. The archived results in this repository are under `Result/`. Change `OUT_DIR` before rerunning a configuration if you want to preserve earlier output.

Each run produces `cv_results.xlsx` and one `fold_N_trace.html` per split. With layer plots enabled, the runner also saves images under the fold directories.
