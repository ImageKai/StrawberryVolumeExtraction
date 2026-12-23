# -*- coding: utf-8 -*-
"""
dfs_tuner_v4.py

Hull methods:
  "multi_cluster_concave_hole_removed" — DBSCAN → per-cluster concave hull (holes allowed,
                                            holes removed from total area); plot: distinct colour
                                            per cluster, hole contours in blue
  "single_cluster_convex"               — all layer points → single convex hull (no DBSCAN)
  "single_cluster_concave"              — all layer points → single concave hull (no DBSCAN,
                                            no morphological closing)

For single_cluster_* the DFS is 2-D (i_thk, i_vox only; i_eps fixed at 0).
"""

import math
import os
import warnings
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import shapely
from scipy.spatial import ConvexHull
from scipy.stats import pearsonr
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from sklearn.neighbors import NearestNeighbors

# ── GPU detection ──────────────────────────────────────────────────────
try:
    import cupy as cp
    from cuml.cluster import DBSCAN as cuDBSCAN
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    _USE_GPU = True
    print("[dfs_tuner_v4] cuML detected — GPU DBSCAN + NearestNeighbors enabled.", flush=True)
except ImportError:
    _USE_GPU = False
    from sklearn.neighbors import NearestNeighbors as skNearestNeighbors
    print(
        "[dfs_tuner_v4] cuML not found — falling back to Open3D CPU DBSCAN "
        "and sklearn NearestNeighbors.",
        flush=True,
    )
# =========================================================
# HULL METHOD CONSTANTS
# =========================================================

HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED = "multi_cluster_concave_hole_removed"
HULL_METHOD_SINGLE_CONVEX                = "single_cluster_convex"
HULL_METHOD_SINGLE_CONCAVE               = "single_cluster_concave"

_SINGLE_HULL_METHODS = frozenset({HULL_METHOD_SINGLE_CONVEX, HULL_METHOD_SINGLE_CONCAVE})

# Concave hull ratio sweep
_SINGLE_CONCAVE_RATIOS = np.linspace(0.10, 0.60, 11)   # single-cluster: wider sweep
_CONCAVE_RATIOS        = np.linspace(0.05, 0.25,  9)   # per-cluster (multi): tighter sweep


# =========================================================
# GEOMETRY HELPERS
# =========================================================

def _make_pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64, copy=False))
    return pcd


def _largest_polygon(geom) -> Optional[Polygon]:
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon) and len(geom.geoms) > 0:
        return max(geom.geoms, key=lambda g: g.area)
    return None


def _best_concave_hull(pts2d: np.ndarray) -> Optional[shapely.Polygon]:
    """Per-cluster concave hull with holes allowed."""
    if pts2d.shape[0] < 3:
        return None
    mp = MultiPoint(pts2d)
    for r in _CONCAVE_RATIOS:
        try:
            poly = shapely.concave_hull(mp, ratio=float(r), allow_holes=True)
            if poly and poly.is_valid and poly.area > 0 and poly.geom_type in (
                "Polygon", "MultiPolygon"
            ):
                return poly
        except Exception:
            pass
    return None


def _single_convex_hull(pts2d: np.ndarray) -> Optional[Polygon]:
    """All layer points → single convex hull."""
    if pts2d.shape[0] < 3:
        return None
    try:
        mp = MultiPoint(pts2d)
        ch = mp.convex_hull.buffer(0)
        if ch.geom_type == "Polygon" and ch.area > 0:
            return ch
        poly = _largest_polygon(ch)
        if poly and poly.area > 0:
            return poly
    except Exception:
        pass
    return None


def _single_concave_hull(pts2d: np.ndarray) -> Optional[Polygon]:
    """All layer points → single concave hull (no holes, no morphological closing).
    Falls back to convex hull if no ratio converges."""
    if pts2d.shape[0] < 3:
        return None
    mp = MultiPoint(pts2d)
    for r in _SINGLE_CONCAVE_RATIOS:
        try:
            g = shapely.concave_hull(mp, ratio=float(r), allow_holes=False)
            if not g or g.area <= 0:
                continue
            g = g.buffer(0)   # fix self-intersections only
            poly = _largest_polygon(g)
            if poly and poly.is_valid and poly.area > 0:
                return poly
        except Exception:
            continue
    return _single_convex_hull(pts2d)


# =========================================================
# LAYER PLOT HELPERS
# =========================================================

_CLUSTER_COLORS = [
    "red", "darkorange", "limegreen", "purple",
    "deepskyblue", "magenta", "gold", "saddlebrown",
    "hotpink", "teal",
]


def _plot_poly_colored(ax, poly, hull_color: str, draw_holes: bool) -> None:
    """Draw polygon exterior(s) in hull_color; interior holes always in blue."""
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    for p in parts:
        if not hasattr(p, "exterior"):
            continue
        x, y = p.exterior.xy
        ax.plot(x, y, linewidth=1.0, color=hull_color, zorder=2)
        if draw_holes:
            for interior in p.interiors:
                hx, hy = interior.xy
                ax.plot(hx, hy, linewidth=0.8, color="blue", zorder=3)


def _save_layer_plots(
    layer_index: int,
    clusters_pts2d: List[np.ndarray],   # one array per cluster (length=1 for single)
    cluster_polys: List,                  # one shapely poly per cluster
    is_multi_cluster: bool,              # True → per-cluster colours + blue holes
    stem_name: str,
    same_dir: str,
    auto_dir: str,
    xlim_global: Tuple[float, float],
    ylim_global: Tuple[float, float],
    layer_area_m2: float,
) -> None:
    """Save same_scale/ and auto_scale/ PNG for one layer. Lazy matplotlib import."""
    import matplotlib.pyplot as plt

    fname = f"layer_{layer_index + 1:03d}.png"
    title = f"{stem_name} - Layer {layer_index + 1}: area = {layer_area_m2 * 1e4:.2f} cm²"

    for xlim, ylim, out_dir in [
        (xlim_global, ylim_global, same_dir),
        (None, None, auto_dir),
    ]:
        fig = None
        try:
            fig, ax = plt.subplots(figsize=(6, 6))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                for ci, (pts2d, poly) in enumerate(zip(clusters_pts2d, cluster_polys)):
                    hull_color = _CLUSTER_COLORS[ci % len(_CLUSTER_COLORS)] if is_multi_cluster else "red"
                    ax.scatter(pts2d[:, 0], pts2d[:, 1], s=1, c="black", zorder=1)
                    _plot_poly_colored(ax, poly, hull_color, draw_holes=is_multi_cluster)
                ax.set_title(title)
                ax.set_aspect("auto")
                ax.grid(True)
                if xlim is not None:
                    ax.set_xlim(*xlim)
                    ax.set_ylim(*ylim)
            plt.savefig(os.path.join(out_dir, fname), dpi=150)
            plt.close(fig)
            fig = None
        except Exception:
            if fig is not None:
                try:
                    plt.close(fig)
                except Exception:
                    pass


# =========================================================
# PRIVATE HELPERS FOR derive_initial_values
# =========================================================

def _load_raw_pts(ply_path: str) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(ply_path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return pts[np.isfinite(pts).all(axis=1)]


def _per_file_median_nn_dist(pts: np.ndarray) -> Optional[float]:
    if pts.shape[0] < 2:
        return None

    if _USE_GPU:
        pts_gpu = cp.asarray(pts, dtype=cp.float32)
        nbrs = cuNearestNeighbors(n_neighbors=2)
        nbrs.fit(pts_gpu)
        dists, _ = nbrs.kneighbors(pts_gpu)
        nn_dists = cp.asnumpy(dists)[:, 1]
    else:
        nbrs = skNearestNeighbors(n_neighbors=2, algorithm="auto")
        nbrs.fit(pts)
        dists, _ = nbrs.kneighbors(pts)
        nn_dists = dists[:, 1]

    positive = nn_dists[nn_dists > 0]
    if positive.size == 0:
        return None
    return float(np.median(positive))

# =========================================================
# GPU DBSCAN HELPER
# =========================================================

def _dbscan_labels(layer_pts: np.ndarray, dbscan_eps: float, dbscan_min_pts: int) -> np.ndarray:
    """Run DBSCAN on layer_pts (N×3). Returns integer label array (−1 = noise)."""
    if _USE_GPU:
        pts_gpu = cp.asarray(layer_pts, dtype=cp.float32)
        db = cuDBSCAN(eps=float(dbscan_eps), min_samples=int(dbscan_min_pts))
        db.fit(pts_gpu)
        return cp.asnumpy(db.labels_).astype(np.int64)
    else:
        labels = np.array(
            _make_pcd(layer_pts).cluster_dbscan(
                eps=float(dbscan_eps),
                min_points=int(dbscan_min_pts),
                print_progress=False,
            )
        )
        return labels.astype(np.int64)
# =========================================================
# PUBLIC: PARAMETER DERIVATION
# =========================================================

def derive_initial_values(ply_paths: List[str]) -> Dict[str, Dict[str, float]]:
    ply_files = sorted(ply_paths)
    if not ply_files:
        raise RuntimeError("ply_paths is empty.")

    print(f"[derive_initial_values] Loading {len(ply_files)} PLY files ...", flush=True)

    per_file_median_dists: List[float] = []
    for fpath in ply_files:
        pts = _load_raw_pts(fpath)
        if pts.shape[0] < 2:
            raise RuntimeError(f"PLY file has fewer than 2 valid points: {fpath}")
        d = _per_file_median_nn_dist(pts)
        if d is None or not np.isfinite(d) or d <= 0:
            raise RuntimeError(f"Could not compute a valid median NN distance for: {fpath}")
        per_file_median_dists.append(d)

    median_nn_dist = float(np.median(per_file_median_dists))
    if not np.isfinite(median_nn_dist) or median_nn_dist <= 0:
        raise RuntimeError("Median of per-file median NN distances is not valid.")

    print(
        f"[derive_initial_values] median_nn_dist = {median_nn_dist:.6g} "
        f"→ all parameters: initial = step = {median_nn_dist:.6g}",
        flush=True,
    )

    return {
        "layer_thickness": {"initial": median_nn_dist, "step": median_nn_dist},
        "voxel_size":      {"initial": median_nn_dist, "step": median_nn_dist},
        "dbscan_eps":      {"initial": median_nn_dist, "step": median_nn_dist},
    }


# =========================================================
# PUBLIC: DENSITY + MIN_PTS
# =========================================================

MIN_POINTS_WHOLE_CLOUD    = 3
MIN_POINTS_PER_LAYER      = 3
MIN_POINTS_PER_CLUSTER_XY = 3

MAX_LAYER_THICKNESS   = 0.005   # 5 mm hard upper bound for DFS search
MAX_EMPTY_LAYER_RATIO = 0.10    # any tune stem with >10% empty layers → invalid

_HULL_MAX_PTS = 50_000


def compute_density_3d(pts_down: np.ndarray) -> float:
    pts = np.asarray(pts_down, dtype=np.float64)
    n = pts.shape[0]
    if n < 4:
        return 0.0
    if n > _HULL_MAX_PTS:
        rng = np.random.default_rng(0)
        hull_pts = pts[rng.choice(n, size=_HULL_MAX_PTS, replace=False)]
    else:
        hull_pts = pts
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            hull = ConvexHull(hull_pts)
        hull_volume = float(hull.volume)
    except Exception:
        try:
            hull = ConvexHull(hull_pts, qhull_options="QJ")
            hull_volume = float(hull.volume)
        except Exception:
            return 0.0
    if not np.isfinite(hull_volume) or hull_volume <= 0:
        return 0.0
    return float(n / hull_volume)


def compute_dbscan_min_pts(
    density_3d: float,
    dbscan_eps: float,
    layer_thickness: float,
    floor: int = 2,
) -> int:
    if density_3d <= 0 or not np.isfinite(density_3d):
        return floor
    cylinder_vol = math.pi * dbscan_eps ** 2 * layer_thickness
    return int(max(floor, round(density_3d * cylinder_vol)))


# =========================================================
# PUBLIC: PREPROCESSING
# =========================================================

def voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if voxel_size <= 0:
        return pts
    pcd = _make_pcd(pts)
    pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    out = np.asarray(pcd.points, dtype=np.float64)
    if out.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return out[np.isfinite(out).all(axis=1)]


# =========================================================
# PUBLIC: VOLUME ENGINE
# =========================================================

def compute_volume_ml(
    pts_down: np.ndarray,
    layer_thickness: float,
    dbscan_eps: float,
    dbscan_min_pts: int,
    hull_method: str = HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED,
    plot_dir: Optional[str] = None,
    stem_name: str = "",
) -> float:
    """
    hull_method : controls per-layer hull strategy.
    plot_dir    : if set, saves PNGs to {plot_dir}/same_scale/ and {plot_dir}/auto_scale/.
    stem_name   : used in plot titles.

    For single_cluster_* methods dbscan_eps/dbscan_min_pts are unused (no DBSCAN is run).
    """
    try:
        pts = np.asarray(pts_down, dtype=np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]

        if pts.shape[0] < MIN_POINTS_WHOLE_CLOUD:
            return 0.0

        z_min = float(pts[:, 2].min())
        z_max = float(pts[:, 2].max())
        total_height = z_max - z_min

        if not np.isfinite([z_min, z_max]).all() or total_height <= 0:
            return 0.0
        if not np.isfinite(layer_thickness) or layer_thickness <= 0:
            return 0.0

        doing_plots = plot_dir is not None
        if doing_plots:
            same_dir = os.path.join(plot_dir, "same_scale")
            auto_dir = os.path.join(plot_dir, "auto_scale")
            os.makedirs(same_dir, exist_ok=True)
            os.makedirs(auto_dir, exist_ok=True)
            xlim_g = (float(pts[:, 0].min()), float(pts[:, 0].max()))
            ylim_g = (float(pts[:, 1].min()), float(pts[:, 1].max()))
        else:
            same_dir = auto_dir = ""
            xlim_g = ylim_g = (0.0, 1.0)

        num_layers = max(1, int(math.ceil(total_height / layer_thickness)))
        total_vol_m3 = 0.0

        for i in range(num_layers):
            z_lower = z_min + i * layer_thickness
            z_upper = min(z_lower + layer_thickness, z_max + 1e-12)

            mask = (pts[:, 2] >= z_lower) & (pts[:, 2] < z_upper)
            layer_pts = pts[mask]
            if layer_pts.shape[0] < MIN_POINTS_PER_LAYER:
                continue

            layer_area_m2 = 0.0

            if hull_method in _SINGLE_HULL_METHODS:
                # ── Single cluster: no DBSCAN, use all layer points directly ──
                pts2d = layer_pts[:, :2]
                pts2d = pts2d[np.isfinite(pts2d).all(axis=1)]
                if pts2d.shape[0] < MIN_POINTS_PER_CLUSTER_XY:
                    continue

                poly = (
                    _single_convex_hull(pts2d)
                    if hull_method == HULL_METHOD_SINGLE_CONVEX
                    else _single_concave_hull(pts2d)
                )
                if poly is None:
                    continue
                try:
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    area = float(poly.area)
                except Exception:
                    area = 0.0

                if np.isfinite(area) and area > 0:
                    layer_area_m2 = area
                    if doing_plots:
                        _save_layer_plots(
                            layer_index=i,
                            clusters_pts2d=[pts2d],
                            cluster_polys=[poly],
                            is_multi_cluster=False,
                            stem_name=stem_name,
                            same_dir=same_dir, auto_dir=auto_dir,
                            xlim_global=xlim_g, ylim_global=ylim_g,
                            layer_area_m2=area,
                        )

            else:
                # ── GPU DBSCAN ──────────────────────────────────────────────
                labels = _dbscan_labels(layer_pts, dbscan_eps, dbscan_min_pts)

                num_clusters = (
                    int(labels.max()) + 1
                    if labels.size > 0 and labels.max() >= 0
                    else 0
                )
                if num_clusters == 0:
                    continue

                plot_pts_list: list = []
                plot_polys_list: list = []

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    for cid in range(num_clusters):
                        cluster_xy = layer_pts[labels == cid][:, :2]
                        cluster_xy = cluster_xy[np.isfinite(cluster_xy).all(axis=1)]
                        if cluster_xy.shape[0] < MIN_POINTS_PER_CLUSTER_XY:
                            continue
                        poly = _best_concave_hull(cluster_xy)
                        if poly is None:
                            continue
                        try:
                            if not poly.is_valid:
                                poly = poly.buffer(0)
                            area = float(poly.area)
                        except Exception:
                            area = 0.0
                        if np.isfinite(area) and area > 0:
                            layer_area_m2 += area
                            if doing_plots:
                                plot_pts_list.append(cluster_xy)
                                plot_polys_list.append(poly)


                if doing_plots and plot_polys_list:
                    _save_layer_plots(
                        layer_index=i,
                        clusters_pts2d=plot_pts_list,
                        cluster_polys=plot_polys_list,
                        is_multi_cluster=True,
                        stem_name=stem_name,
                        same_dir=same_dir, auto_dir=auto_dir,
                        xlim_global=xlim_g, ylim_global=ylim_g,
                        layer_area_m2=layer_area_m2,
                    )

            if layer_area_m2 > 0:
                total_vol_m3 += layer_area_m2 * (z_upper - z_lower)

        return float(total_vol_m3 * 1e6)

    except Exception:
        return 0.0


# =========================================================
# PUBLIC: EVALUATE
# =========================================================

def _empty_layer_ratio(
    pts_down: np.ndarray,
    layer_thickness: float,
    min_pts: int = MIN_POINTS_PER_LAYER,
) -> float:
    """Fraction of Z-layers with fewer than `min_pts` points. 1.0 means all empty."""
    if pts_down.shape[0] < min_pts or layer_thickness <= 0:
        return 1.0
    z = pts_down[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    total_height = z_max - z_min
    if total_height <= 0:
        return 1.0
    num_layers = max(1, int(math.ceil(total_height / layer_thickness)))
    edges = z_min + np.arange(num_layers + 1) * layer_thickness
    edges[-1] = max(edges[-1], z_max + 1e-12)
    counts, _ = np.histogram(z, bins=edges)
    return float((counts < min_pts).sum()) / num_layers


def evaluate(
    all_raw_pts: Dict[str, np.ndarray],
    tune_stems: List[str],
    ground_truth_values: Dict[str, float],
    layer_thickness: float,
    voxel_size: float,
    dbscan_eps: float,
    density_cache: Dict[Tuple, float],
    loss_fn: str = "r2",
    tune_target: str = "volume",
    hull_method: str = HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED,
) -> Tuple[float, bool]:
    """Returns (loss, is_invalid). is_invalid=True when any tune stem has > MAX_EMPTY_LAYER_RATIO empty layers."""
    volumes: List[float] = []
    ground_truths: List[float] = []

    for stem in tune_stems:
        pts_down = voxel_downsample(all_raw_pts[stem], voxel_size)

        if _empty_layer_ratio(pts_down, layer_thickness) > MAX_EMPTY_LAYER_RATIO:
            return float("inf"), True

        cache_key = (stem, voxel_size)
        if cache_key not in density_cache:
            density_cache[cache_key] = compute_density_3d(pts_down)
        density_3d = density_cache[cache_key]

        dbscan_min_pts = compute_dbscan_min_pts(density_3d, dbscan_eps, layer_thickness)
        vol = compute_volume_ml(pts_down, layer_thickness, dbscan_eps, dbscan_min_pts, hull_method)
        volumes.append(vol)
        ground_truths.append(ground_truth_values[stem])

    if not all(np.isfinite(v) for v in volumes):
        return float("inf"), False

    pred = np.asarray(volumes, dtype=np.float64)
    gt   = np.asarray(ground_truths, dtype=np.float64)

    if len(pred) < 2:
        return float("inf"), False

    if tune_target == "biomass" and loss_fn in ("rmse", "mape"):
        denom = float(np.dot(pred, pred))
        if denom <= 0:
            return float("inf"), False
        a    = float(np.dot(gt, pred) / denom)
        pred = a * pred

    if loss_fn == "rmse":
        return round(float(np.sqrt(np.mean((pred - gt) ** 2))), 2), False
    if loss_fn == "mape":
        return float(np.mean(np.abs(pred - gt) / (np.abs(gt) + 1e-6)) * 100.0), False

    # Pearson r² (loss = 1 - r²)
    if np.std(gt) == 0 or np.std(pred) == 0:
        return float("inf"), False
    r, _ = pearsonr(gt, pred)
    if not np.isfinite(r):
        return float("inf"), False
    return float(1.0 - r ** 2), False


# =========================================================
# DIRECTION PRIORITY
# =========================================================

_DIR_PRIORITY_3D: Dict[Tuple[int, int, int], int] = {
    (0, 0,  1): 0, (0, 0, -1): 0,
    (1, 0,  0): 1, (-1, 0, 0): 1,
    (0,  1, 0): 2, (0, -1, 0): 2,
}
_ALL_DIRS_3D_PRIORITY_ASC: List[Tuple[int, int, int]] = sorted(
    _DIR_PRIORITY_3D.keys(), key=lambda d: _DIR_PRIORITY_3D[d]
)

_DIR_PRIORITY_2D: Dict[Tuple[int, int, int], int] = {
    (1, 0, 0): 1, (-1, 0, 0): 1,
    (0, 1, 0): 2, (0, -1, 0): 2,
}
_ALL_DIRS_2D_PRIORITY_ASC: List[Tuple[int, int, int]] = sorted(
    _DIR_PRIORITY_2D.keys(), key=lambda d: _DIR_PRIORITY_2D[d]
)


# =========================================================
# PUBLIC: DFS TUNER
# =========================================================

def dfs_tune(
    all_raw_pts: Dict[str, np.ndarray],
    tune_stems: List[str],
    ground_truth_values: Dict[str, float],
    init_values: Dict[str, Dict[str, float]],
    max_evals: int = 200,
    patience: int = 20,
    loss_fn: str = "r2",
    tune_target: str = "volume",
    hull_method: str = HULL_METHOD_MULTI_CONCAVE_HOLE_REMOVED,
) -> Tuple[Dict[str, float], List[Tuple]]:
    """
    DFS over parameter space.

    multi_cluster_concave_hole_removed → 3D search (i_thk, i_vox, i_eps)
    single_cluster_*                     → 2D search (i_thk, i_vox); i_eps fixed at 0

    Returns
    -------
    best_params : {"layer_thickness", "voxel_size", "dbscan_eps"}
    eval_log    : list of 6-tuples (i_thk, i_vox, i_eps, loss, is_boundary, is_new_best)
    """
    init_thk = init_values["layer_thickness"]["initial"]
    step_thk = init_values["layer_thickness"]["step"]
    init_vox = init_values["voxel_size"]["initial"]
    step_vox = init_values["voxel_size"]["step"]
    init_eps = init_values["dbscan_eps"]["initial"]
    step_eps = init_values["dbscan_eps"]["step"]

    is_single = hull_method in _SINGLE_HULL_METHODS
    dirs_priority_asc = _ALL_DIRS_2D_PRIORITY_ASC if is_single else _ALL_DIRS_3D_PRIORITY_ASC

    def actual_params(i_thk: int, i_vox: int, i_eps: int) -> Tuple[float, float, float]:
        return (
            init_thk + i_thk * step_thk,
            init_vox + i_vox * step_vox,
            init_eps + i_eps * step_eps,
        )

    def is_pushable(i_thk: int, i_vox: int, i_eps: int) -> bool:
        thk, vox, eps = actual_params(i_thk, i_vox, i_eps)
        return (
            thk >= 0 and thk <= MAX_LAYER_THICKNESS
            and vox >= 0
            and eps >= 0
        )

    density_cache: Dict[Tuple, float] = {}
    eval_log: List[Tuple] = []

    best_thk, best_vox, best_eps = actual_params(0, 0, 0)
    best_loss, init_invalid = evaluate(
        all_raw_pts, tune_stems, ground_truth_values,
        best_thk, best_vox, best_eps,
        density_cache, loss_fn, tune_target, hull_method,
    )
    if init_invalid:
        best_loss = float("inf")
    n_evals = 1
    eval_log.append((0, 0, 0, best_loss, False, np.isfinite(best_loss) and not init_invalid, init_invalid))

    search_dims = "2D (i_thk, i_vox)" if is_single else "3D (i_thk, i_vox, i_eps)"
    print(
        f"[dfs_tune_v4] hull={hull_method} tune_target={tune_target} "
        f"loss_fn={loss_fn} search={search_dims}\n"
        f"              Initial thk={best_thk:.6g} vox={best_vox:.6g} "
        f"eps={best_eps:.6g} | loss={best_loss:.2f}",
        flush=True,
    )

    visited: Dict[Tuple, float] = {(0, 0, 0): best_loss}

    stack: deque = deque()
    for d in dirs_priority_asc:
        nb = (d[0], d[1], d[2])
        if nb not in visited and is_pushable(*nb):
            stack.append((nb, d, 0))

    while stack:
        if n_evals >= max_evals:
            print(f"[dfs_tune_v4] Stopped: max_evals={max_evals} reached.", flush=True)
            break

        state, direction, pni = stack.pop()
        i_thk, i_vox, i_eps = state

        if state in visited:
            continue

        thk, vox, eps = actual_params(i_thk, i_vox, i_eps)

        if thk == 0 or vox == 0 or eps == 0:
            visited[state] = float("inf")
            eval_log.append((i_thk, i_vox, i_eps, float("inf"), True, False, False))
            continue

        loss, is_invalid = evaluate(
            all_raw_pts, tune_stems, ground_truth_values,
            thk, vox, eps,
            density_cache, loss_fn, tune_target, hull_method,
        )
        n_evals += 1
        visited[state] = loss

        if is_invalid:
            eval_log.append((i_thk, i_vox, i_eps, loss, False, False, True))
            continue

        is_new_best = np.isfinite(loss) and loss < best_loss
        eval_log.append((i_thk, i_vox, i_eps, loss, False, is_new_best, False))

        if is_new_best:
            best_loss = loss
            best_thk, best_vox, best_eps = thk, vox, eps
            print(
                f"[dfs_tune_v4] eval={n_evals} NEW BEST | "
                f"thk={thk:.6g} vox={vox:.6g} eps={eps:.6g} | loss={loss:.2f}",
                flush=True,
            )
            for d in dirs_priority_asc:
                if d == direction:
                    continue
                nb = (i_thk + d[0], i_vox + d[1], i_eps + d[2])
                if nb not in visited and is_pushable(*nb):
                    stack.append((nb, d, 0))
            fwd = (i_thk + direction[0], i_vox + direction[1], i_eps + direction[2])
            if fwd not in visited and is_pushable(*fwd):
                stack.append((fwd, direction, 0))
        else:
            new_pni = pni + 1
            if new_pni < patience:
                nb = (i_thk + direction[0], i_vox + direction[1], i_eps + direction[2])
                if nb not in visited and is_pushable(*nb):
                    stack.append((nb, direction, new_pni))

    print(
        f"[dfs_tune_v4] Done. evals={n_evals} | best loss={best_loss:.2f}\n"
        f"              layer_thickness={best_thk:.6g} voxel_size={best_vox:.6g} "
        f"dbscan_eps={best_eps:.6g}",
        flush=True,
    )

    return {
        "layer_thickness": best_thk,
        "voxel_size":      best_vox,
        "dbscan_eps":      best_eps,
    }, eval_log
