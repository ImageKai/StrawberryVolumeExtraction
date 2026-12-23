# StrawberryVolumeExtraction

## Data and files

| Path | Contents |
| --- | --- |
| [pointclouds/](pointclouds/) | One reconstructed PLY point cloud per plant |
| [20250910_Indoor_Biomass_GT.xlsx](20250910_Indoor_Biomass_GT.xlsx) | Genotype, fresh biomass (g), volume (mL), dry biomass (g), and density (g/mL), in that order |
| [ParameterOptimization.py](ParameterOptimization.py) | Parameter optimization and export script |
| [Result/](Result/) | Saved workbooks and search traces for three hull methods and two tuning targets, plus the baseline CSV |

The filename without `.ply` must match the first column of the measurement workbook. For example, `19_35_19.ply` maps to `19_35_19`. Keep suffixes such as `_1` because they distinguish different plants. The script uses column positions to read measurements and excludes plants missing the selected target.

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

4. Choose one method and one target per run. For example, to optimize the multi-cluster concave hull for dry biomass, set these values before `OUT_DIR` is defined.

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

### Output location

The runner writes new files to `../results/v4/<method>/<target>/<loss>/<N>_fold/` relative to the script directory. The archived results in this repository are under `Result/`. Change `OUT_DIR` before rerunning a configuration if you want to preserve earlier output.

Each run produces `cv_results.xlsx` and one `fold_N_trace.html` per split. With layer plots enabled, the runner also saves images under the fold directories.
