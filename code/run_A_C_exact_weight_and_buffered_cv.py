# -*- coding: utf-8 -*-
"""
Exact A/C robustness checks requested by the user.

A. Weight-matrix robustness:
   - KNN k=4, k=6, k=8 row-standardised weights.
   - Global Moran's I for RU, EA, UAG.
   - Bivariate Moran's I for RU against neighbouring EA.
   - Spatial error model for UAG using spreg.ML_Error and the current 15 X.

C. Buffered spatial block CV:
   - 5 km x 5 km superblocks using the requested block_id formula.
   - Randomly assign superblocks to 5 folds.
   - Test = fold blocks; buffer = directly adjacent blocks; train = remaining.
   - Random Forest for RU, EA, UAG.
   - UAG SHAP top-5 under buffered CV compared with random split SHAP top-5.

Alias used here:
   RU  = P    = PDMI_T_zscore = z(T_simple)
   EA  = D    = PDMI_O_zscore
   UAG = PDMI = EA - RU
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_BV
from libpysal.weights import KNN
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from spreg import ML_Error
except Exception as exc:  # pragma: no cover
    ML_Error = None
    ML_ERROR_IMPORT_ERROR = repr(exc)
else:
    ML_ERROR_IMPORT_ERROR = ""

try:
    import shap
except Exception:  # pragma: no cover
    shap = None


BASE_DIR = Path(r"D:\城市活力gis 相关\4.6最新数据 -claude")
PDMI_DATA = (
    BASE_DIR
    / "waiwei_gride_20260411_前置分析"
    / "claude-ols"
    / "14_pdmi_analysis_20260519"
    / "00_pdmi_data"
    / "data_with_pdmi.csv"
)
WORK_GPKG = (
    BASE_DIR
    / "waiwei_gride_20260411_前置分析"
    / "步骤1_五步诊断"
    / "04_工作底表_含PCA和Y.gpkg"
)
OUT_DIR = BASE_DIR / "robustness_A_C_exact_20260621"
ID_COL = "FID_grid_r"

X_COLS = [
    "x_edu_mean",
    "x_pop15_59",
    "x_bld_den",
    "x_road_den",
    "x_poi_mix",
    "x_log_int_den",
    "x_road_conn",
    "x_log_bus_den",
    "x_log_d_metro",
    "x_d_center",
    "x_log_srv_norm",
    "x_integr",
    "x_connect",
    "x_street_pc1",
    "x_street_pc2",
]

X_LABELS = {
    "x_edu_mean": "Educational attainment",
    "x_pop15_59": "Working-age population share",
    "x_bld_den": "Building density",
    "x_road_den": "Road density",
    "x_poi_mix": "POI functional mix",
    "x_log_int_den": "Intersection density (log)",
    "x_road_conn": "Road connectivity",
    "x_log_bus_den": "Bus-stop density (log)",
    "x_log_d_metro": "Distance to metro (log)",
    "x_d_center": "Distance to centre",
    "x_log_srv_norm": "Service accessibility (log)",
    "x_integr": "Syntax integration",
    "x_connect": "Syntax connectivity",
    "x_street_pc1": "Streetscape PC1",
    "x_street_pc2": "Streetscape PC2",
}

OUTCOMES = {
    "RU": "PDMI_T_zscore",
    "EA": "PDMI_O_zscore",
    "UAG": "PDMI",
}

RANDOM_STATE = 42
SUPERBLOCK_SIZE_M = 5000.0
N_FOLDS = 5


def ensure_out() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def z(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return (arr - np.nanmean(arr)) / np.nanstd(arr, ddof=0)


def load_data() -> gpd.GeoDataFrame:
    df = pd.read_csv(PDMI_DATA)
    geom = gpd.read_file(WORK_GPKG)[[ID_COL, "geometry"]].drop_duplicates(ID_COL)
    aligned = geom.merge(df[[ID_COL]], on=ID_COL, how="inner")
    aligned = aligned.set_index(ID_COL).loc[df[ID_COL].values].reset_index()
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=aligned.geometry.reset_index(drop=True),
        crs=geom.crs,
    )

    required = [ID_COL, "pop_sum", "ntl_mean", "T_simple", *OUTCOMES.values(), *X_COLS]
    missing = [col for col in required if col not in gdf.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    gdf.attrs["geometry_source"] = str(WORK_GPKG)
    return gdf


def verify_formula(gdf: gpd.GeoDataFrame) -> dict[str, object]:
    lp = np.log1p(gdf["pop_sum"].astype(float))
    ln = np.log1p(gdf["ntl_mean"].astype(float))
    t_simple_rebuilt = (z(lp) + z(ln)) / 2
    ru_rebuilt = z(t_simple_rebuilt)
    uag_rebuilt = gdf["PDMI_O_zscore"].to_numpy(float) - gdf["PDMI_T_zscore"].to_numpy(float)
    check = {
        "N": int(len(gdf)),
        "geometry_source": gdf.attrs.get("geometry_source", ""),
        "max_abs_Tsimple_minus_rebuilt": float(np.max(np.abs(gdf["T_simple"].to_numpy(float) - t_simple_rebuilt))),
        "max_abs_RU_minus_rebuilt_zT": float(np.max(np.abs(gdf["PDMI_T_zscore"].to_numpy(float) - ru_rebuilt))),
        "RU_mean": float(gdf["PDMI_T_zscore"].mean()),
        "RU_sd_ddof0": float(gdf["PDMI_T_zscore"].std(ddof=0)),
        "T_simple_sd_ddof0": float(gdf["T_simple"].std(ddof=0)),
        "max_abs_UAG_minus_EA_minus_RU": float(np.max(np.abs(gdf["PDMI"].to_numpy(float) - uag_rebuilt))),
    }
    (OUT_DIR / "00_formula_check_RU_EA_UAG.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return check


def centroid_xy(gdf: gpd.GeoDataFrame) -> np.ndarray:
    cent = gdf.geometry.centroid
    return np.column_stack([cent.x.to_numpy(), cent.y.to_numpy()])


def make_knn(coords: np.ndarray, k: int) -> KNN:
    w = KNN.from_array(coords, k=k)
    w.transform = "r"
    return w


def p_sig(p: float | None) -> str:
    if p is None or pd.isna(p):
        return ""
    # With 999 permutations, the smallest simulated p-value is often 0.001.
    # Treat p=0.001 as the conventional *** level for reporting.
    if p <= 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def sign_sig(coef: float, p: float | None) -> str:
    sign = "+" if coef > 0 else "-" if coef < 0 else "0"
    return f"{sign}{p_sig(p)}"


def fmt_value_p(value: float, p: float | None, digits: int = 3) -> str:
    if p is None or pd.isna(p):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f}{p_sig(p).replace('n.s.', ' n.s.')}"


def ml_error_extract(model) -> tuple[pd.DataFrame, float, float, float]:
    betas = np.asarray(model.betas).ravel()
    names = ["CONST", *X_COLS, "lambda"]
    if len(names) != len(betas):
        names = names[: len(betas)]

    z_stat = getattr(model, "z_stat", [])
    rows = []
    for idx, (name, coef) in enumerate(zip(names, betas)):
        if idx < len(z_stat):
            z_val, p_val = z_stat[idx]
            z_val = float(z_val)
            p_val = float(p_val)
        else:
            z_val, p_val = math.nan, math.nan
        rows.append(
            {
                "variable": name,
                "variable_label": X_LABELS.get(name, name),
                "coef": float(coef),
                "z": z_val,
                "p_value": p_val,
                "sig": p_sig(p_val),
                "sign_sig": sign_sig(float(coef), p_val),
            }
        )
    coef_df = pd.DataFrame(rows)
    lambda_row = coef_df.loc[coef_df["variable"].str.lower().eq("lambda")]
    lam = float(getattr(model, "lam", lambda_row["coef"].iloc[0] if not lambda_row.empty else np.nan))
    lam_p = float(lambda_row["p_value"].iloc[0]) if not lambda_row.empty else math.nan
    aic = float(getattr(model, "aic", math.nan))
    return coef_df, lam, lam_p, aic


def run_A_weight_robustness(gdf: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if ML_Error is None:
        raise ImportError(f"spreg.ML_Error unavailable: {ML_ERROR_IMPORT_ERROR}")

    coords = centroid_xy(gdf)
    x = gdf[X_COLS].to_numpy(float)
    y_uag = gdf["PDMI"].to_numpy(float)

    moran_rows = []
    bivar_rows = []
    sem_rows = []
    coef_rows = []

    for k in [4, 6, 8]:
        label = f"k={k}" if k != 8 else "k=8 (main)"
        print(f"[A] KNN-{k}: Moran + ML_Error", flush=True)
        w = make_knn(coords, k)

        for outcome, col in OUTCOMES.items():
            np.random.seed(RANDOM_STATE)
            mi = Moran(gdf[col].to_numpy(float), w, permutations=999)
            moran_rows.append(
                {
                    "weight": label,
                    "k": k,
                    "outcome": outcome,
                    "column": col,
                    "morans_i": float(mi.I),
                    "p_sim": float(mi.p_sim),
                    "z_sim": float(mi.z_sim),
                }
            )

        # Focal RU against neighbouring EA. This corresponds to RU_i and lag(EA)_i.
        np.random.seed(RANDOM_STATE)
        bv = Moran_BV(
            gdf["PDMI_T_zscore"].to_numpy(float),
            gdf["PDMI_O_zscore"].to_numpy(float),
            w,
            permutations=999,
        )
        bivar_rows.append(
            {
                "weight": label,
                "k": k,
                "pair": "RU vs lag(EA)",
                "bivariate_morans_i": float(bv.I),
                "p_sim": float(bv.p_sim),
                "z_sim": float(bv.z_sim),
            }
        )

        t0 = time.time()
        sem = ML_Error(y_uag, x, w=w, name_y="UAG", name_x=X_COLS, name_w=f"KNN-{k}")
        coef_df, lam, lam_p, aic = ml_error_extract(sem)
        sem_rows.append(
            {
                "weight": label,
                "k": k,
                "model": "ML_Error",
                "lambda": lam,
                "lambda_p": lam_p,
                "lambda_sig": p_sig(lam_p),
                "AIC": aic,
                "fit_seconds": float(time.time() - t0),
            }
        )
        coef_df.insert(0, "weight", label)
        coef_df.insert(1, "k", k)
        coef_rows.append(coef_df)

    moran_df = pd.DataFrame(moran_rows)
    bivar_df = pd.DataFrame(bivar_rows)
    sem_df = pd.DataFrame(sem_rows)
    coef_df = pd.concat(coef_rows, ignore_index=True)

    summary_rows = []
    for outcome in ["RU", "EA", "UAG"]:
        row = {"metric": f"{outcome} Moran's I (p)"}
        for k in [4, 6, 8]:
            sub = moran_df[(moran_df["outcome"].eq(outcome)) & (moran_df["k"].eq(k))].iloc[0]
            row["k=4" if k == 4 else "k=6" if k == 6 else "k=8 (main)"] = fmt_value_p(sub["morans_i"], sub["p_sim"])
        summary_rows.append(row)

    row = {"metric": "Bivariate I RU-lag(EA) (p)"}
    for k in [4, 6, 8]:
        sub = bivar_df[bivar_df["k"].eq(k)].iloc[0]
        row["k=4" if k == 4 else "k=6" if k == 6 else "k=8 (main)"] = fmt_value_p(
            sub["bivariate_morans_i"], sub["p_sim"]
        )
    summary_rows.append(row)

    row = {"metric": "Spatial error lambda (p)"}
    for k in [4, 6, 8]:
        sub = sem_df[sem_df["k"].eq(k)].iloc[0]
        row["k=4" if k == 4 else "k=6" if k == 6 else "k=8 (main)"] = fmt_value_p(
            sub["lambda"], sub["lambda_p"]
        )
    summary_rows.append(row)

    for var in X_COLS:
        row = {"metric": f"{X_LABELS[var]} sign"}
        for k in [4, 6, 8]:
            sub = coef_df[(coef_df["k"].eq(k)) & (coef_df["variable"].eq(var))].iloc[0]
            row["k=4" if k == 4 else "k=6" if k == 6 else "k=8 (main)"] = sub["sign_sig"]
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "A_weight_matrix_robustness_summary.csv", index=False, encoding="utf-8-sig")
    moran_df.to_csv(OUT_DIR / "A_global_moran_long.csv", index=False, encoding="utf-8-sig")
    bivar_df.to_csv(OUT_DIR / "A_bivariate_moran_RU_EA_long.csv", index=False, encoding="utf-8-sig")
    sem_df.to_csv(OUT_DIR / "A_sem_lambda_by_weight.csv", index=False, encoding="utf-8-sig")
    coef_df.to_csv(OUT_DIR / "A_sem_coefficients_all_15_by_weight.csv", index=False, encoding="utf-8-sig")
    return summary, moran_df, sem_df, coef_df


def rf_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        max_features=0.8,
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def shap_mean_abs(model: RandomForestRegressor, x_eval: np.ndarray) -> np.ndarray | None:
    if shap is None:
        return None
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x_eval, check_additivity=False)
    if isinstance(values, list):
        values = values[0]
    return np.abs(np.asarray(values, dtype=float)).mean(axis=0)


def make_random_70_15_15_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(RANDOM_STATE)
    perm = rng.permutation(n)
    n_train = int(np.floor(n * 0.70))
    n_valid = int(np.floor(n * 0.15))
    train_idx = np.asarray(perm[:n_train], dtype=int)
    valid_idx = np.asarray(perm[n_train : n_train + n_valid], dtype=int)
    test_idx = np.asarray(perm[n_train + n_valid :], dtype=int)
    return train_idx, valid_idx, test_idx


def assign_5km_superblocks(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    coords = centroid_xy(gdf)
    bx = np.floor(coords[:, 0] / SUPERBLOCK_SIZE_M).astype(int)
    by = np.floor(coords[:, 1] / SUPERBLOCK_SIZE_M).astype(int)
    block_id = bx * 10000 + by
    blocks = pd.DataFrame(
        {
            ID_COL: gdf[ID_COL].to_numpy(),
            "centroid_x": coords[:, 0],
            "centroid_y": coords[:, 1],
            "block_x": bx,
            "block_y": by,
            "block_id": block_id,
        }
    )
    unique = (
        blocks.groupby(["block_id", "block_x", "block_y"], as_index=False)
        .agg(n_grids=("block_id", "size"), centroid_x=("centroid_x", "mean"), centroid_y=("centroid_y", "mean"))
        .sort_values("block_id")
        .reset_index(drop=True)
    )

    rng = np.random.RandomState(RANDOM_STATE)
    shuffled_blocks = unique["block_id"].to_numpy().copy()
    rng.shuffle(shuffled_blocks)
    fold_parts = np.array_split(shuffled_blocks, N_FOLDS)
    fold_map = {}
    for fold, ids in enumerate(fold_parts, start=1):
        for bid in ids:
            fold_map[int(bid)] = fold
    unique["fold"] = unique["block_id"].map(fold_map).astype(int)
    blocks["fold"] = blocks["block_id"].map(fold_map).astype(int)

    blocks.to_csv(OUT_DIR / "C_5km_block_assignments.csv", index=False, encoding="utf-8-sig")
    unique.to_csv(OUT_DIR / "C_5km_block_distribution.csv", index=False, encoding="utf-8-sig")
    return blocks


def fold_roles(blocks: pd.DataFrame, fold: int) -> pd.Series:
    unique = blocks[["block_id", "block_x", "block_y", "fold"]].drop_duplicates().copy()
    test = unique[unique["fold"].eq(fold)]
    test_pairs = set(zip(test["block_x"].astype(int), test["block_y"].astype(int)))

    def role_for(row: pd.Series) -> str:
        bx, by = int(row["block_x"]), int(row["block_y"])
        if int(row["fold"]) == fold:
            return "test"
        for tx, ty in test_pairs:
            if max(abs(bx - int(tx)), abs(by - int(ty))) <= 1:
                return "buffer"
        return "train"

    unique["role"] = unique.apply(role_for, axis=1)
    role_map = unique.set_index("block_id")["role"]
    return blocks["block_id"].map(role_map)


def min_train_test_distance(coords: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> float:
    if len(train_idx) == 0 or len(test_idx) == 0:
        return math.nan
    tree = cKDTree(coords[train_idx])
    dist, _ = tree.query(coords[test_idx], k=1)
    return float(np.min(dist))


def run_random_split_rf(gdf: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = gdf[X_COLS].to_numpy(float)
    train_idx, valid_idx, test_idx = make_random_70_15_15_indices(len(gdf))
    train_valid_idx = np.concatenate([train_idx, valid_idx])
    perf_rows = []
    shap_rows = []

    for outcome, col in OUTCOMES.items():
        y = gdf[col].to_numpy(float)
        model = rf_model()
        model.fit(x[train_valid_idx], y[train_valid_idx])
        pred_test = model.predict(x[test_idx])
        m = metrics(y[test_idx], pred_test)
        perf_rows.append(
            {
                "outcome": outcome,
                "outcome_column": col,
                "model": "Random Forest",
                "split": "random 70/15/15; train+validation fit; held-out test",
                "test_n": int(len(test_idx)),
                "R2": m["R2"],
                "RMSE": m["RMSE"],
                "MAE": m["MAE"],
            }
        )
        if outcome == "UAG":
            ma = shap_mean_abs(model, x[test_idx])
            if ma is not None:
                for var, val in zip(X_COLS, ma):
                    shap_rows.append({"variable": var, "random_mean_abs_shap": float(val)})

    perf = pd.DataFrame(perf_rows)
    random_shap = pd.DataFrame(shap_rows)
    if not random_shap.empty:
        total = random_shap["random_mean_abs_shap"].sum()
        random_shap["random_rel_importance_pct"] = random_shap["random_mean_abs_shap"] / total * 100
        random_shap = random_shap.sort_values("random_mean_abs_shap", ascending=False).reset_index(drop=True)
        random_shap["random_rank"] = np.arange(1, len(random_shap) + 1)
    return perf, random_shap


def run_C_buffered_cv(gdf: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coords = centroid_xy(gdf)
    x = gdf[X_COLS].to_numpy(float)
    blocks = assign_5km_superblocks(gdf)

    fold_rows = []
    perf_rows = []
    shap_sum = np.zeros(len(X_COLS), dtype=float)
    shap_weight = 0

    for outcome, col in OUTCOMES.items():
        y = gdf[col].to_numpy(float)
        outcome_fold_rows = []
        for fold in range(1, N_FOLDS + 1):
            roles = fold_roles(blocks, fold)
            train_idx = np.flatnonzero(roles.eq("train").to_numpy())
            buffer_idx = np.flatnonzero(roles.eq("buffer").to_numpy())
            test_idx = np.flatnonzero(roles.eq("test").to_numpy())
            if len(train_idx) == 0 or len(test_idx) == 0:
                raise ValueError(f"Fold {fold} has empty train/test after buffering.")

            model = rf_model()
            t0 = time.time()
            model.fit(x[train_idx], y[train_idx])
            pred_train = model.predict(x[train_idx])
            pred_test = model.predict(x[test_idx])
            fit_seconds = float(time.time() - t0)
            train_m = metrics(y[train_idx], pred_train)
            test_m = metrics(y[test_idx], pred_test)
            min_dist = min_train_test_distance(coords, train_idx, test_idx)
            row = {
                "outcome": outcome,
                "outcome_column": col,
                "fold": fold,
                "train_n": int(len(train_idx)),
                "buffer_n": int(len(buffer_idx)),
                "test_n": int(len(test_idx)),
                "train_blocks": int(blocks.iloc[train_idx]["block_id"].nunique()),
                "buffer_blocks": int(blocks.iloc[buffer_idx]["block_id"].nunique()),
                "test_blocks": int(blocks.iloc[test_idx]["block_id"].nunique()),
                "min_train_test_centroid_distance_m": min_dist,
                "train_R2": train_m["R2"],
                "test_R2": test_m["R2"],
                "test_RMSE": test_m["RMSE"],
                "test_MAE": test_m["MAE"],
                "fit_seconds": fit_seconds,
            }
            fold_rows.append(row)
            outcome_fold_rows.append(row)

            if outcome == "UAG":
                ma = shap_mean_abs(model, x[test_idx])
                if ma is not None:
                    shap_sum += ma * len(test_idx)
                    shap_weight += len(test_idx)

        fold_df = pd.DataFrame(outcome_fold_rows)
        perf_rows.append(
            {
                "outcome": outcome,
                "outcome_column": col,
                "model": "Random Forest",
                "evaluation": "5-fold buffered spatial block CV; 5 km blocks; adjacent blocks excluded",
                "CV_R2_mean": float(fold_df["test_R2"].mean()),
                "CV_R2_sd": float(fold_df["test_R2"].std(ddof=1)),
                "CV_RMSE_mean": float(fold_df["test_RMSE"].mean()),
                "CV_RMSE_sd": float(fold_df["test_RMSE"].std(ddof=1)),
                "CV_MAE_mean": float(fold_df["test_MAE"].mean()),
                "CV_MAE_sd": float(fold_df["test_MAE"].std(ddof=1)),
                "train_n_mean": float(fold_df["train_n"].mean()),
                "buffer_n_mean": float(fold_df["buffer_n"].mean()),
                "test_n_mean": float(fold_df["test_n"].mean()),
                "min_train_test_centroid_distance_m_min": float(fold_df["min_train_test_centroid_distance_m"].min()),
            }
        )

    fold_table = pd.DataFrame(fold_rows)
    perf = pd.DataFrame(perf_rows)

    if shap_weight > 0:
        buffered_shap = pd.DataFrame({"variable": X_COLS, "buffered_mean_abs_shap": shap_sum / shap_weight})
        total = buffered_shap["buffered_mean_abs_shap"].sum()
        buffered_shap["buffered_rel_importance_pct"] = buffered_shap["buffered_mean_abs_shap"] / total * 100
        buffered_shap = buffered_shap.sort_values("buffered_mean_abs_shap", ascending=False).reset_index(drop=True)
        buffered_shap["buffered_rank"] = np.arange(1, len(buffered_shap) + 1)
    else:
        buffered_shap = pd.DataFrame({"status": ["SHAP unavailable"]})

    fold_table.to_csv(OUT_DIR / "C_fold_train_buffer_test_sizes.csv", index=False, encoding="utf-8-sig")
    perf.to_csv(OUT_DIR / "C_buffered_spatial_block_cv_performance.csv", index=False, encoding="utf-8-sig")
    buffered_shap.to_csv(OUT_DIR / "C_buffered_cv_UAG_shap_importance.csv", index=False, encoding="utf-8-sig")
    return perf, fold_table, buffered_shap, blocks


def build_C_outputs(random_perf: pd.DataFrame, buffered_perf: pd.DataFrame, random_shap: pd.DataFrame, buffered_shap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    perf = random_perf[["outcome", "R2"]].rename(columns={"R2": "random_split_R2"}).merge(
        buffered_perf[["outcome", "CV_R2_mean", "CV_R2_sd"]],
        on="outcome",
        how="left",
    )
    perf["R2_drop_random_minus_buffered_mean"] = perf["random_split_R2"] - perf["CV_R2_mean"]
    perf.to_csv(OUT_DIR / "C1_performance_comparison_random_vs_buffered.csv", index=False, encoding="utf-8-sig")

    if random_shap.empty or "status" in buffered_shap.columns:
        top5 = pd.DataFrame({"status": ["SHAP unavailable"]})
    else:
        r = random_shap[["variable", "random_rank", "random_rel_importance_pct"]].copy()
        b = buffered_shap[["variable", "buffered_rank", "buffered_rel_importance_pct"]].copy()
        merged = r.merge(b, on="variable", how="outer")
        rows = []
        for rank in range(1, 6):
            rr = merged[merged["random_rank"].eq(rank)].iloc[0]
            bb = merged[merged["buffered_rank"].eq(rank)].iloc[0]
            rows.append(
                {
                    "rank": rank,
                    "random_split_variable": X_LABELS.get(rr["variable"], rr["variable"]),
                    "random_split_variable_code": rr["variable"],
                    "random_split_relative_importance_pct": rr["random_rel_importance_pct"],
                    "buffered_block_cv_variable": X_LABELS.get(bb["variable"], bb["variable"]),
                    "buffered_block_cv_variable_code": bb["variable"],
                    "buffered_block_cv_relative_importance_pct": bb["buffered_rel_importance_pct"],
                }
            )
        top5 = pd.DataFrame(rows)
    top5.to_csv(OUT_DIR / "C2_UAG_SHAP_top5_random_vs_buffered.csv", index=False, encoding="utf-8-sig")
    return perf, top5


def write_report(
    formula: dict[str, object],
    a_summary: pd.DataFrame,
    c_perf: pd.DataFrame,
    c_top5: pd.DataFrame,
    fold_table: pd.DataFrame,
    blocks: pd.DataFrame,
) -> None:
    lines = []
    lines.append("# Exact A/C robustness report\n\n")
    lines.append("## Variable aliases\n\n")
    lines.append("- RU = final second-standardised physical vitality surface = `PDMI_T_zscore`.\n")
    lines.append("- EA = standardised digital/check-in activity surface = `PDMI_O_zscore`.\n")
    lines.append("- UAG = `PDMI = EA - RU`.\n\n")

    lines.append("## Formula audit\n\n")
    for key, value in formula.items():
        lines.append(f"- {key}: {value}\n")
    lines.append("\n")

    lines.append("## A. Weight-matrix robustness summary\n\n")
    lines.append(a_summary.to_markdown(index=False))
    lines.append("\n\n")

    lines.append("## C-1. Performance comparison\n\n")
    lines.append(c_perf.to_markdown(index=False, floatfmt=".4f"))
    lines.append("\n\n")

    lines.append("## C-2. UAG SHAP top-5 comparison\n\n")
    lines.append(c_top5.to_markdown(index=False, floatfmt=".2f"))
    lines.append("\n\n")

    lines.append("## Fold and block audit\n\n")
    lines.append(f"- Total grids: {len(blocks)}\n")
    lines.append(f"- Total 5 km blocks: {blocks['block_id'].nunique()}\n")
    block_sizes = blocks.groupby("block_id").size()
    lines.append(f"- 5 km block size min/median/max: {int(block_sizes.min())}/{float(block_sizes.median()):.1f}/{int(block_sizes.max())}\n")
    lines.append(f"- Fold rows: {len(fold_table)}; expected: {len(OUTCOMES) * N_FOLDS}\n")
    lines.append(f"- Train_n min/max: {int(fold_table['train_n'].min())}/{int(fold_table['train_n'].max())}\n")
    lines.append(f"- Buffer_n min/max: {int(fold_table['buffer_n'].min())}/{int(fold_table['buffer_n'].max())}\n")
    lines.append(f"- Test_n min/max: {int(fold_table['test_n'].min())}/{int(fold_table['test_n'].max())}\n")
    lines.append(
        f"- Minimum train-test centroid distance: {float(fold_table['min_train_test_centroid_distance_m'].min()):.1f} m\n\n"
    )

    lines.append("## Interpretation\n\n")
    lines.append(
        "Use the A table to support spatial-weight robustness for the descriptive spatial statistics and SEM signs. "
        "Use C as a conservative leakage check. If buffered-CV R2 is much lower than random-split R2, "
        "describe RF/SHAP/ALE as diagnostic interpretation within the observed study region rather than strong spatial transferability.\n"
    )
    (OUT_DIR / "00_exact_A_C_report.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    ensure_out()
    gdf = load_data()
    formula = verify_formula(gdf)
    a_summary, _, _, _ = run_A_weight_robustness(gdf)
    random_perf, random_shap = run_random_split_rf(gdf)
    random_perf.to_csv(OUT_DIR / "C_random_split_RF_performance_final_RU_EA_UAG.csv", index=False, encoding="utf-8-sig")
    random_shap.to_csv(OUT_DIR / "C_random_split_UAG_shap_importance.csv", index=False, encoding="utf-8-sig")
    buffered_perf, fold_table, buffered_shap, blocks = run_C_buffered_cv(gdf)
    c_perf, c_top5 = build_C_outputs(random_perf, buffered_perf, random_shap, buffered_shap)
    write_report(formula, a_summary, c_perf, c_top5, fold_table, blocks)
    print(f"Done. Outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
