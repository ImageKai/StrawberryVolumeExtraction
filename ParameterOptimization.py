# -*- coding: utf-8 -*-
"""
run_tuning_v4.py

5-fold cross-validation with selectable hull method and tuning target.

Key config options
------------------
HULL_METHOD        : "multi_cluster_concave_hole_removed" | "single_cluster_convex"
                     | "single_cluster_concave"
TUNE_TARGET        : "volume" | "biomass"
SAVE_LAYER_PLOTS   : True → save per-layer PNG images for every test stem (same_scale + auto_scale)
GT_FRESH_BIOMASS_COL : 0-based column for Fresh Biomass (g) in GT_XLSX

Excel output (cv_results.xlsx)
------------------------------
per_fold         : best params + vol & bio metrics per fold
test_predictions : Genotype, Fresh Biomass (g), Volume (ml), Dry Biomass (g), g/ml,
                   Predicted Volume (ml), errors, fold-level R² / RMSE / MAPE
summary          : mean ± std of primary metrics across folds
"""

import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from typing import Dict, List, Optional, Tuple

from dfs_tuner_v4 import (
    _load_raw_pts,
    derive_initial_values,
    dfs_tune,
    voxel_downsample,
    compute_volume_ml,
    compute_density_3d,
    compute_dbscan_min_pts,
    HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED,
    HULL_METHOD_SINGLE_CONVEX,
    HULL_METHOD_SINGLE_CONCAVE
)

# ── CONFIG ────────────────────────────────────────────────────────────
ROOT_DIR = "/blue/xuwang1/shen.kai/Indoor/data/pointclouds"
GT_XLSX  = "/blue/xuwang1/shen.kai/Indoor/data/20250910_Indoor_Biomass_GT.xlsx"
# ── Hull method ────────────────────────────────────────────────────────
HULL_METHOD = HULL_METHOD_SINGLE_CONCAVE

# ── Layer plot output ─────────────────────────────────────────────────
# Saves same_scale/ and auto_scale/ PNGs per stem per fold under OUT_DIR/fold_N/layer_plots/
SAVE_LAYER_PLOTS = False

# ── Tuning target ──────────────────────────────────────────────────────
TUNE_TARGET = "biomass"   # "volume" or "biomass"

# ── Ground truth column indices (0-based) ─────────────────────────────
GT_VOLUME_COL        = 2   # Volume (ml)
GT_FRESH_BIOMASS_COL = 1   # Fresh Biomass (g)
GT_BIOMASS_COL       = 3   # Dry Biomass (g)
GT_G_PER_ML_COL      = 4   # g/ml

LOSS_FN  = "rmse"   # "r2" | "rmse" | "mape"  — tuning loss, independent of TUNE_TARGET

N_FOLDS   = 5
SEED      = 42
MAX_EVALS = 400
PATIENCE  = 3

OUT_DIR  = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results",
    "v4", HULL_METHOD, TUNE_TARGET, LOSS_FN, f"{N_FOLDS}_fold",
)
OUT_XLSX = os.path.join(OUT_DIR, "cv_results.xlsx")


# ── GT LOADERS ────────────────────────────────────────────────────────

def load_all_raw_pts(root_dir: str) -> Dict[str, np.ndarray]:
    result = {}
    for fname in sorted(os.listdir(root_dir)):
        if fname.lower().endswith(".ply"):
            stem = os.path.splitext(fname)[0]
            result[stem] = _load_raw_pts(os.path.join(root_dir, fname))
    return result


def load_ground_truth_col(xlsx_path: str, col_idx: int) -> Dict[str, float]:
    """Load one numeric GT column. col 0 = stem name."""
    df = pd.read_excel(xlsx_path)
    names  = df.iloc[:, 0].astype(str).str.strip()
    values = pd.to_numeric(df.iloc[:, col_idx], errors="coerce")
    return {
        name: float(val)
        for name, val in zip(names, values)
        if pd.notna(val) and np.isfinite(float(val))
    }



# ── METRICS ───────────────────────────────────────────────────────────

def _compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    nan = float("nan")
    if len(pred) < 2:
        return {"rmse": nan, "mape": nan, "r2": nan}
    rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))
    mape = float(np.mean(np.abs(pred - gt) / (np.abs(gt) + 1e-6)) * 100.0)
    if np.std(gt) > 0 and np.std(pred) > 0:
        r, _ = pearsonr(gt, pred)
        r2 = float(r ** 2) if np.isfinite(r) else nan
    else:
        r2 = nan
    return {"rmse": rmse, "mape": mape, "r2": r2}


def _ols_scale(pred_vol: np.ndarray, gt_bio: np.ndarray) -> Optional[float]:
    denom = float(np.dot(pred_vol, pred_vol))
    if denom <= 0:
        return None
    return float(np.dot(gt_bio, pred_vol) / denom)


def make_folds(stems: List[str], n_folds: int, seed: int) -> List[List[str]]:
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(stems))
    return [shuffled[i::n_folds] for i in range(n_folds)]


# ── TEST-SET EVALUATION ───────────────────────────────────────────────

def evaluate_test_set(
    all_raw_pts: Dict[str, np.ndarray],
    test_stems: List[str],
    gt_volume: Dict[str, float],
    gt_fresh_biomass: Dict[str, float],
    gt_biomass: Dict[str, float],
    gt_g_per_ml: Dict[str, float],
    best_params: Dict[str, float],
    tune_scale_a: Optional[float],
    hull_method: str = HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED,
    layer_plot_base_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float]]:
    """
    Predict volume for every test stem with best_params.

    Returns
    -------
    df          : per-sample DataFrame with GT columns + predictions + errors
    vol_metrics : RMSE / MAPE / R² vs gt_volume
    bio_metrics : RMSE / MAPE / R² vs gt_biomass (RMSE/MAPE using tune_scale_a)
    """
    layer_thickness = best_params["layer_thickness"]
    voxel_size      = best_params["voxel_size"]
    dbscan_eps      = best_params["dbscan_eps"]

    rows = []
    for stem in test_stems:
        plot_dir = (
            os.path.join(layer_plot_base_dir, stem)
            if layer_plot_base_dir is not None
            else None
        )

        pts_down = voxel_downsample(all_raw_pts[stem], voxel_size)
        density_3d = compute_density_3d(pts_down)
        dbscan_min_pts = compute_dbscan_min_pts(density_3d, dbscan_eps, layer_thickness)
        pred_vol = compute_volume_ml(
            pts_down, layer_thickness, dbscan_eps, dbscan_min_pts,
            hull_method=hull_method, plot_dir=plot_dir, stem_name=stem,
        )

        gt_vol      = gt_volume.get(stem, float("nan"))
        fresh_bio   = gt_fresh_biomass.get(stem, float("nan"))
        gt_bio      = gt_biomass.get(stem, float("nan"))
        g_per_ml    = gt_g_per_ml.get(stem, float("nan"))

        # Volume error
        vol_abs_err = abs(pred_vol - gt_vol) if np.isfinite(gt_vol) else float("nan")
        vol_ape     = (vol_abs_err / (abs(gt_vol) + 1e-6) * 100.0
                       if np.isfinite(gt_vol) else float("nan"))

        # Biomass prediction via tune-set OLS scale factor
        pred_bio    = tune_scale_a * pred_vol if tune_scale_a is not None else float("nan")
        bio_abs_err = (abs(pred_bio - gt_bio)
                       if (np.isfinite(pred_bio) and np.isfinite(gt_bio))
                       else float("nan"))
        bio_ape     = (bio_abs_err / (abs(gt_bio) + 1e-6) * 100.0
                       if np.isfinite(bio_abs_err) else float("nan"))

        rows.append({
            "Genotype":                 stem,
            "Fresh Biomass (g)":    fresh_bio,
            "Volume (ml)":          gt_vol,
            "Dry Biomass (g)":      gt_bio,
            "g/ml":                 g_per_ml,
            "Predicted Volume (ml)": pred_vol,
            "Abs Error Vol (ml)":   vol_abs_err,
            "APE Vol (%)":          vol_ape,
            "Pred Biomass (g)":     pred_bio,
            "Bio Abs Error (g)":    bio_abs_err,
            "Bio APE (%)":          bio_ape,
        })

    df = pd.DataFrame(rows)

    # ── Aggregate metrics ─────────────────────────────────────────────
    vol_mask = df["Volume (ml)"].apply(np.isfinite)
    vol_metrics = (
        _compute_metrics(
            df.loc[vol_mask, "Predicted Volume (ml)"].values,
            df.loc[vol_mask, "Volume (ml)"].values,
        )
        if vol_mask.sum() >= 2
        else {"rmse": float("nan"), "mape": float("nan"), "r2": float("nan")}
    )

    bio_mask = df["Dry Biomass (g)"].apply(np.isfinite)
    if bio_mask.sum() >= 2:
        pred_vols_bio = df.loc[bio_mask, "Predicted Volume (ml)"].values
        gt_bios       = df.loc[bio_mask, "Dry Biomass (g)"].values
        if np.std(pred_vols_bio) > 0 and np.std(gt_bios) > 0:
            r, _ = pearsonr(gt_bios, pred_vols_bio)
            bio_r2 = float(r ** 2) if np.isfinite(r) else float("nan")
        else:
            bio_r2 = float("nan")
        if tune_scale_a is not None:
            pred_bios_arr = tune_scale_a * pred_vols_bio
            bio_rmse = float(np.sqrt(np.mean((pred_bios_arr - gt_bios) ** 2)))
            bio_mape = float(
                np.mean(np.abs(pred_bios_arr - gt_bios) / (np.abs(gt_bios) + 1e-6)) * 100.0
            )
        else:
            bio_rmse = bio_mape = float("nan")
        bio_metrics = {"rmse": bio_rmse, "mape": bio_mape, "r2": bio_r2}
    else:
        bio_metrics = {"rmse": float("nan"), "mape": float("nan"), "r2": float("nan")}

    return df, vol_metrics, bio_metrics


# ── HTML TRACE ────────────────────────────────────────────────────────

TEMPLATE_HTML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "visualization", "dfs_trace.html"
)



def save_trace_html(
    eval_log: List[Tuple],
    fold_idx: int,
    out_dir: str,
    init_values: Dict[str, Dict[str, float]],
) -> None:
    trace = []
    for entry in eval_log:
        i_thk, i_vox, i_eps, loss, is_boundary, is_top3_improved, is_invalid = entry
        trace.append({
            "x": i_thk, "y": i_vox, "z": i_eps,
            "loss":     round(float(loss), 8),
            "improved": bool(is_top3_improved),
            "boundary": bool(is_boundary),
            "invalid":  bool(is_invalid),
        })
    meta = {
        "init_thk": init_values["layer_thickness"]["initial"],
        "step_thk": init_values["layer_thickness"]["step"],
        "init_vox": init_values["voxel_size"]["initial"],
        "step_vox": init_values["voxel_size"]["step"],
        "init_eps": init_values["dbscan_eps"]["initial"],
        "step_eps": init_values["dbscan_eps"]["step"],
    }
    with open(TEMPLATE_HTML, "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace(
        "const TRACE   = genTrace(90, 3);",
        f"const TRACE   = {json.dumps(trace, allow_nan=True)};",
    )
    html = html.replace(
        "const META    = { init_thk: 1, step_thk: 1, init_vox: 1, step_vox: 1, init_eps: 1, step_eps: 1 };",
        f"const META    = {json.dumps(meta)};",
    )
    html = html.replace(
        "DFS PARAMETER SEARCH — LIVE TRACE",
        f"DFS TRACE v4 ({HULL_METHOD} / {TUNE_TARGET}) — FOLD {fold_idx + 1}",
    )
    out_path = os.path.join(out_dir, f"fold_{fold_idx + 1}_trace.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viz] Saved → {out_path}", flush=True)


# ── HTML TRACE EXPORT ─────────────────────────────────────────────────

TEMPLATE_HTML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "visualization", "dfs_trace.html"
)


def save_trace_html(
    eval_log: List[Tuple],
    fold_idx: int,
    out_dir: str,
    init_values: Dict[str, Dict[str, float]],
) -> None:
    """7-tuple eval_log: (i_thk, i_vox, i_eps, loss, is_boundary, is_new_best, is_invalid)"""
    trace = []
    for entry in eval_log:
        i_thk, i_vox, i_eps, loss, is_boundary, is_new_best, is_invalid = entry
        trace.append({
            "x": i_thk, "y": i_vox, "z": i_eps,
            "loss":     round(float(loss), 8),
            "improved": bool(is_new_best),
            "boundary": bool(is_boundary),
            "invalid":  bool(is_invalid),
        })

    is_2d = all(e["z"] == 0 for e in trace)   # True for single-cluster methods
    meta = {
        "init_thk": init_values["layer_thickness"]["initial"],
        "step_thk": init_values["layer_thickness"]["step"],
        "init_vox": init_values["voxel_size"]["initial"],
        "step_vox": init_values["voxel_size"]["step"],
        "init_eps": init_values["dbscan_eps"]["initial"],
        "step_eps": init_values["dbscan_eps"]["step"],
        "is_2d":    is_2d,
    }

    with open(TEMPLATE_HTML, "r", encoding="utf-8") as f:
        html = f.read()

    html = html.replace(
        "const TRACE   = genTrace(90, 3);",
        f"const TRACE   = {json.dumps(trace, allow_nan=True)};",
    )
    html = html.replace(
        "const META    = { init_thk: 1, step_thk: 1, init_vox: 1, step_vox: 1, init_eps: 1, step_eps: 1 };",
        f"const META    = {json.dumps(meta)};",
    )
    html = html.replace(
        "DFS PARAMETER SEARCH — LIVE TRACE",
        f"DFS TRACE v4 ({HULL_METHOD} / {TUNE_TARGET}) — FOLD {fold_idx + 1}",
    )

    out_path = os.path.join(out_dir, f"fold_{fold_idx + 1}_trace.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viz] Saved → {out_path}", flush=True)


# ── ANIMATION ─────────────────────────────────────────────────────────

def animate_dfs(eval_log: List[Tuple], fold_idx: int, out_dir: str) -> None:
    if not eval_log:
        return
    n_frames = len(eval_log)
    xs     = [e[0] for e in eval_log]
    ys     = [e[1] for e in eval_log]
    zs     = [e[2] for e in eval_log]
    losses = [e[3] for e in eval_log]

    finite_losses = [l for l in losses if np.isfinite(l)]
    vmin = min(finite_losses) if finite_losses else 0.0
    vmax = max(finite_losses) if finite_losses else 1.0
    if vmin == vmax:
        vmax = vmin + 1e-9
    cmap = cm.RdYlGn_r

    def loss_to_colour(loss):
        if not np.isfinite(loss):
            return (0.65, 0.65, 0.65, 0.6)
        return cmap((loss - vmin) / (vmax - vmin))

    colours = [loss_to_colour(l) for l in losses]
    best_idx_at_frame, best_so_far_loss = [], []
    current_best = float("inf")
    for i, l in enumerate(losses):
        if l < current_best:
            current_best = l
            best_idx_at_frame.append(i)
        else:
            best_idx_at_frame.append(best_idx_at_frame[-1] if best_idx_at_frame else 0)
        best_so_far_loss.append(current_best if np.isfinite(current_best) else float("nan"))

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor("#0f0f1a")
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)
    for ax in [ax3d, ax2d]:
        ax.set_facecolor("#0f0f1a")
    for ax in [ax2d]:
        ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444")
        ax.spines["top"].set_visible(False);   ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#aaa")
        ax.yaxis.label.set_color("#aaa"); ax.xaxis.label.set_color("#aaa")
        ax.title.set_color("#ddd")

    ax3d.set_xlabel("Δ layer_thickness", color="#aaa", labelpad=6)
    ax3d.set_ylabel("Δ voxel_size",      color="#aaa", labelpad=6)
    ax3d.set_zlabel("Δ dbscan_eps",      color="#aaa", labelpad=6)
    ax3d.tick_params(colors="#aaa")
    ax3d.set_title(f"DFS v4 ({HULL_METHOD}) — fold {fold_idx+1}", color="#ddd", pad=10)
    ax3d.xaxis.pane.fill = ax3d.yaxis.pane.fill = ax3d.zaxis.pane.fill = False
    ax3d.xaxis.pane.set_edgecolor("#222"); ax3d.yaxis.pane.set_edgecolor("#222")
    ax3d.zaxis.pane.set_edgecolor("#222")
    pad = 1
    ax3d.set_xlim(min(xs)-pad, max(xs)+pad)
    ax3d.set_ylim(min(ys)-pad, max(ys)+pad)
    ax3d.set_zlim(min(zs)-pad, max(zs)+pad)

    ax2d.set_title("Loss vs. evaluation", color="#ddd")
    ax2d.set_xlabel("Evaluation #"); ax2d.set_ylabel(f"Loss ({LOSS_FN})")
    ax2d.set_xlim(0, n_frames)
    fo = finite_losses if finite_losses else [1.0]
    ax2d.set_ylim(max(0, min(fo)-0.05), min(2.0, max(fo)+0.1))
    ax2d.grid(True, color="#222", linewidth=0.5)
    line_loss, = ax2d.plot([], [], "o-", color="#5599ff", markersize=3, linewidth=1, label="eval loss")
    line_best, = ax2d.plot([], [], "-",  color="#44ee88", linewidth=2, label="best so far")
    eval_txt   = ax2d.text(0.02, 0.95, "", transform=ax2d.transAxes, color="#ddd", fontsize=9, va="top")
    ax2d.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="#ccc", fontsize=8, loc="upper right")

    def update(frame):
        i = frame + 1
        ax3d.cla()
        ax3d.set_facecolor("#0f0f1a")
        ax3d.set_xlabel("Δ layer_thickness", color="#aaa", labelpad=6)
        ax3d.set_ylabel("Δ voxel_size",      color="#aaa", labelpad=6)
        ax3d.set_zlabel("Δ dbscan_eps",      color="#aaa", labelpad=6)
        ax3d.tick_params(colors="#aaa")
        ax3d.set_title(f"DFS v4 ({HULL_METHOD}) — fold {fold_idx+1}", color="#ddd", pad=8)
        ax3d.xaxis.pane.fill = ax3d.yaxis.pane.fill = ax3d.zaxis.pane.fill = False
        ax3d.set_xlim(min(xs)-pad, max(xs)+pad)
        ax3d.set_ylim(min(ys)-pad, max(ys)+pad)
        ax3d.set_zlim(min(zs)-pad, max(zs)+pad)
        ax3d.scatter([0],[0],[0], s=60, c="#555", marker="o", zorder=1, depthshade=False)
        ax3d.scatter(xs[:i], ys[:i], zs[:i], c=colours[:i], s=40, depthshade=True, zorder=2)
        bi = best_idx_at_frame[frame]
        ax3d.scatter([xs[bi]],[ys[bi]],[zs[bi]], s=220, c="gold", marker="*", zorder=5, depthshade=False)
        eval_nums   = list(range(1, i+1))
        finite_mask = [np.isfinite(l) for l in losses[:i]]
        line_loss.set_data([e for e,m in zip(eval_nums,finite_mask) if m],
                           [l for l,m in zip(losses[:i],finite_mask) if m])
        line_best.set_data(list(range(1,i+1)),
                           [v if np.isfinite(v) else float("nan") for v in best_so_far_loss[:i]])
        best_val = best_so_far_loss[frame]
        eval_txt.set_text(f"eval {i}/{n_frames}   best = "
                          f"{'inf' if not np.isfinite(best_val) else f'{best_val:.4f}'}")
        return line_loss, line_best, eval_txt

    anim = FuncAnimation(fig, update, frames=n_frames, interval=300, blit=False)
    base = os.path.join(out_dir, f"fold_{fold_idx+1}_dfs")
    try:
        anim.save(base+".mp4", writer=FFMpegWriter(fps=5, bitrate=1200), dpi=110,
                  savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"[animate_dfs] Saved {base}.mp4", flush=True)
    except Exception:
        try:
            anim.save(base+".gif", writer=PillowWriter(fps=5), dpi=90,
                      savefig_kwargs={"facecolor": fig.get_facecolor()})
            print(f"[animate_dfs] Saved {base}.gif", flush=True)
        except Exception as e:
            print(f"[animate_dfs] Could not save animation: {e}", flush=True)
    plt.close(fig)


# ── MAIN ──────────────────────────────────────────────────────────────

def main():
    start_time = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(
        f"[run_tuning_v4] hull={HULL_METHOD} | tune_target={TUNE_TARGET} | "
        f"loss_fn={LOSS_FN} | save_layer_plots={SAVE_LAYER_PLOTS}",
        flush=True,
    )

    # 1. Load ground truth
    gt_volume       = load_ground_truth_col(GT_XLSX, GT_VOLUME_COL)
    gt_fresh_bio    = load_ground_truth_col(GT_XLSX, GT_FRESH_BIOMASS_COL)
    gt_biomass      = load_ground_truth_col(GT_XLSX, GT_BIOMASS_COL)
    gt_g_per_ml     = load_ground_truth_col(GT_XLSX, GT_G_PER_ML_COL)
    print(
        f"[run_tuning_v4] GT loaded — volume: {len(gt_volume)} | "
        f"fresh_bio: {len(gt_fresh_bio)} | biomass: {len(gt_biomass)} | "
        f"g_per_ml: {len(gt_g_per_ml)}",
        flush=True,
    )

    # 2. Load raw point clouds
    all_raw_pts = load_all_raw_pts(ROOT_DIR)

    # 3. Stems must have PLY + GT for selected tune target
    tune_gt = gt_volume if TUNE_TARGET == "volume" else gt_biomass
    stems   = sorted(s for s in all_raw_pts if s in tune_gt)
    print(f"[run_tuning_v4] TUNE_TARGET={TUNE_TARGET} | usable stems: {len(stems)}", flush=True)

    # 4. 5-Fold CV
    folds = make_folds(stems, N_FOLDS, SEED)

    fold_rows           = []
    all_primary_metrics = []
    all_test_rows       = []

    for fold_idx, tune_stems in enumerate(folds):
        test_stems = [s for s in stems if s not in set(tune_stems)]
        print(
            f"\n[run_tuning_v4] === Fold {fold_idx+1}/{N_FOLDS} | "
            f"tune={len(tune_stems)} test={len(test_stems)} ===",
            flush=True,
        )

        tune_ply_paths = [os.path.join(ROOT_DIR, s + ".ply") for s in tune_stems]
        init_values = derive_initial_values(tune_ply_paths)

        best_params, eval_log = dfs_tune(
            all_raw_pts         = {s: all_raw_pts[s] for s in tune_stems},
            tune_stems          = tune_stems,
            ground_truth_values = {s: tune_gt[s] for s in tune_stems},
            init_values         = init_values,
            max_evals           = MAX_EVALS,
            patience            = PATIENCE,
            loss_fn             = LOSS_FN,
            tune_target         = TUNE_TARGET,
            hull_method         = HULL_METHOD,
        )

        save_trace_html(eval_log, fold_idx, OUT_DIR, init_values)

        # OLS scale factor (g/mL) fitted on tune set
        tune_scale_a: Optional[float] = None
        if gt_biomass:
            tune_vols, tune_bios = [], []
            for stem in tune_stems:
                if stem not in gt_biomass:
                    continue
                pts_down   = voxel_downsample(all_raw_pts[stem], best_params["voxel_size"])
                density_3d = compute_density_3d(pts_down)
                min_pts    = compute_dbscan_min_pts(
                    density_3d, best_params["dbscan_eps"], best_params["layer_thickness"]
                )
                vol = compute_volume_ml(
                    pts_down, best_params["layer_thickness"],
                    best_params["dbscan_eps"], min_pts, hull_method=HULL_METHOD,
                )
                tune_vols.append(vol)
                tune_bios.append(gt_biomass[stem])
            if tune_vols:
                vol_arr = np.asarray(tune_vols)
                bio_arr = np.asarray(tune_bios)
                denom   = float(np.dot(vol_arr, vol_arr))
                if denom > 0:
                    tune_scale_a = float(np.dot(bio_arr, vol_arr) / denom)

        # Test-set evaluation
        layer_plot_dir: Optional[str] = None
        if SAVE_LAYER_PLOTS:
            layer_plot_dir = os.path.join(OUT_DIR, f"fold_{fold_idx+1}", "layer_plots")
            os.makedirs(layer_plot_dir, exist_ok=True)

        test_df, vol_metrics, bio_metrics = evaluate_test_set(
            all_raw_pts         = all_raw_pts,
            test_stems          = test_stems,
            gt_volume           = gt_volume,
            gt_fresh_biomass    = gt_fresh_bio,
            gt_biomass          = gt_biomass,
            gt_g_per_ml         = gt_g_per_ml,
            best_params         = best_params,
            tune_scale_a        = tune_scale_a,
            hull_method         = HULL_METHOD,
            layer_plot_base_dir = layer_plot_dir,
        )

        primary = vol_metrics if TUNE_TARGET == "volume" else bio_metrics

        print(
            f"[run_tuning_v4] Fold {fold_idx+1} | "
            f"vol  R²={vol_metrics['r2']:.4f}  RMSE={vol_metrics['rmse']:.4f}  "
            f"MAPE={vol_metrics['mape']:.2f}% | "
            f"bio  R²={bio_metrics['r2']:.4f}  RMSE={bio_metrics['rmse']:.4f}  "
            f"MAPE={bio_metrics['mape']:.2f}%",
            flush=True,
        )

        fold_rows.append({
            "Fold":            fold_idx + 1,
            "Hull Method":     HULL_METHOD,
            "Tune Target":     TUNE_TARGET,
            "Tune Stems":      ",".join(tune_stems),
            "Test Stems":      ",".join(test_stems),
            "layer_thickness": best_params["layer_thickness"],
            "voxel_size":      best_params["voxel_size"],
            "dbscan_eps":      best_params["dbscan_eps"],
            "tune_scale_a":    tune_scale_a if tune_scale_a is not None else float("nan"),
            "Vol R²":          vol_metrics["r2"],
            "Vol RMSE":        vol_metrics["rmse"],
            "Vol MAPE (%)":    vol_metrics["mape"],
            "Bio R²":          bio_metrics["r2"],
            "Bio RMSE (g)":    bio_metrics["rmse"],
            "Bio MAPE (%)":    bio_metrics["mape"],
        })
        all_primary_metrics.append(primary)

        for _, row in test_df.iterrows():
            all_test_rows.append({
                "Fold":                  fold_idx + 1,
                "Hull Method":           HULL_METHOD,
                "Genotype":                  row["Genotype"],
                "Fresh Biomass (g)":     row["Fresh Biomass (g)"],
                "Volume (ml)":           row["Volume (ml)"],
                "Dry Biomass (g)":       row["Dry Biomass (g)"],
                "g/ml":                  row["g/ml"],
                "Predicted Volume (ml)": row["Predicted Volume (ml)"],
                "Abs Error Vol (ml)":    row["Abs Error Vol (ml)"],
                "APE Vol (%)":           row["APE Vol (%)"],
                "Pred Biomass (g)":      row["Pred Biomass (g)"],
                "Bio Abs Error (g)":     row["Bio Abs Error (g)"],
                "Bio APE (%)":           row["Bio APE (%)"],
                "Fold R²":               vol_metrics["r2"],
                "Fold RMSE":             vol_metrics["rmse"],
                "Fold MAPE (%)":         vol_metrics["mape"],
            })

    # 5. Build DataFrames
    df_folds     = pd.DataFrame(fold_rows)
    df_test_pred = pd.DataFrame(all_test_rows)

    metric_keys  = ["rmse", "mape", "r2"]
    summary_rows = []
    for key in metric_keys:
        vals = [m[key] for m in all_primary_metrics if np.isfinite(m[key])]
        prefix = "Vol" if TUNE_TARGET == "volume" else "Bio"
        summary_rows.append({
            "Metric":      f"{prefix} {key.upper()}",
            "Hull Method": HULL_METHOD,
            "Tune Target": TUNE_TARGET,
            "Mean":        float(np.mean(vals)) if vals else float("nan"),
            "Std":         float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
        })
    df_summary = pd.DataFrame(summary_rows)

    # 6. Write Excel
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_folds.to_excel(writer,     sheet_name="per_fold",         index=False)
        df_test_pred.to_excel(writer, sheet_name="test_predictions", index=False)
        df_summary.to_excel(writer,   sheet_name="summary",          index=False)

    print(f"\n[run_tuning_v4] Results saved to {OUT_XLSX}", flush=True)
    print(df_summary.to_string(index=False), flush=True)
    elapsed = time.perf_counter() - start_time
    
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60

    print(
        f"\n[run_tuning_v5] Total runtime: "
        f"{hours:02d}:{minutes:02d}:{seconds:05.2f}",
        flush=True,
    )

if __name__ == "__main__":
    main()
