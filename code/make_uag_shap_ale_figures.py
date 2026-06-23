from pathlib import Path
import json
import shutil
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd


ROOT = Path(r"D:\城市活力gis 相关\4.6最新数据 -claude")
PDMI_ROOT = ROOT / r"waiwei_gride_20260411_前置分析\claude-ols\14_pdmi_analysis_20260519"

SHAP_SOURCE_DIR = PDMI_ROOT / r"16_section47_pdmi_shap_matrix_pack_20260521"
SHAP_CSV = SHAP_SOURCE_DIR / "matrices" / "fig_4_7_pdmi_rf_shap_values_matrix.csv"
FEATURE_CSV = SHAP_SOURCE_DIR / "matrices" / "fig_4_7_pdmi_rf_standardized_feature_matrix.csv"

ALE_DIR = PDMI_ROOT / r"07_pdmi_selected_model_shap_ale\ale_curves"
TABLE_DIR = PDMI_ROOT / r"14_section44_pdmi_data_pack_20260521\tables"
DATA_FILE = PDMI_ROOT / r"00_pdmi_data\data_with_pdmi.csv"

SHAPE_TABLE = TABLE_DIR / "table_4_14_pdmi_ale_shape_typology_raw_units.csv"
SCALING_TABLE = TABLE_DIR / "table_4_14b_feature_scaling_mu_sigma.csv"

OUT_ROOT = ROOT / "paper_update_UAG_SHAP_ALE_labels_20260621"
FIG_DIR = OUT_ROOT / "figures"
SRC_DIR = OUT_ROOT / "source_data"
CHECK_DIR = OUT_ROOT / "checks"


GROUP_LABELS = {
    "G_5D": "5D built environment",
    "G_demo": "Demographic controls",
    "G_syntax": "Spatial syntax",
    "G_streetscape": "Streetscape perception",
}
GROUP_COLORS = {
    "G_5D": "#2F5D8C",
    "G_demo": "#9A6A2F",
    "G_syntax": "#3D7D4A",
    "G_streetscape": "#8A4D76",
}

# These labels are intentionally explicit: transformed variables keep the log1p mark,
# and variables with interpretable raw units carry those units in the panel title.
PANEL_LABELS = {
    "x_bld_den": "Building density (share)",
    "x_road_den": "Road density (km/km2)",
    "x_poi_mix": "POI functional mix (entropy)",
    "x_log_int_den": "Intersection density (count/grid; log1p)",
    "x_road_conn": "Road connectivity (index)",
    "x_log_bus_den": "Bus-stop density (count/grid; log1p)",
    "x_log_d_metro": "Distance to metro (km; log1p)",
    "x_d_center": "Distance to centre (km)",
    "x_log_srv_norm": "Service accessibility (index; log1p)",
    "x_integr": "Syntax integration (index)",
    "x_connect": "Syntax connectivity (index)",
    "x_street_pc1": "Streetscape PC1 (score)",
    "x_street_pc2": "Streetscape PC2 (score)",
    "x_pop15_59": "Working-age share (proportion)",
    "x_edu_mean": "Educational attainment (percentile)",
}

BEESWARM_LABELS = {
    "x_bld_den": "Building density",
    "x_integr": "Syntax integration",
    "x_road_conn": "Road connectivity",
    "x_log_srv_norm": "Service accessibility (log1p)",
    "x_pop15_59": "Working-age population share",
    "x_log_d_metro": "Distance to metro (log1p)",
    "x_edu_mean": "Educational attainment",
    "x_d_center": "Distance to centre",
    "x_street_pc1": "Streetscape PC1",
    "x_poi_mix": "POI functional mix",
    "x_connect": "Syntax connectivity",
    "x_street_pc2": "Streetscape PC2",
    "x_road_den": "Road density",
    "x_log_int_den": "Intersection density (log1p)",
    "x_log_bus_den": "Bus-stop density (log1p)",
}

KM_DISPLAY_VARIABLES = {"x_log_d_metro", "x_d_center"}
LOG1P_VARIABLES = {"x_log_int_den", "x_log_bus_den", "x_log_d_metro", "x_log_srv_norm"}

LINE_STYLES = {
    "RU": {"color": "#416D9A", "lw": 0.72, "alpha": 0.45, "label": "RU"},
    "EA": {"color": "#D98A2B", "lw": 0.72, "alpha": 0.45, "label": "EA"},
    "UAG": {"color": "#171717", "lw": 2.05, "alpha": 0.98, "label": "UAG"},
}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def setup_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "legend.frameon": False,
    })


def robust_normalize(values: np.ndarray) -> np.ndarray:
    lo = np.nanpercentile(values, 2)
    hi = np.nanpercentile(values, 98)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full_like(values, 0.5, dtype=float)
    return np.clip((values - lo) / (hi - lo), 0, 1)


def density_jitter(x: np.ndarray, rng: np.random.Generator, max_width: float = 0.34) -> np.ndarray:
    finite = np.isfinite(x)
    jitter = np.zeros_like(x, dtype=float)
    if finite.sum() == 0:
        return jitter

    x_valid = x[finite]
    q_lo, q_hi = np.nanpercentile(x_valid, [0.5, 99.5])
    if not np.isfinite(q_lo) or not np.isfinite(q_hi) or q_hi <= q_lo:
        return rng.uniform(-0.08, 0.08, size=x.shape)

    bins = np.linspace(q_lo, q_hi, 70)
    bin_id = np.digitize(np.clip(x_valid, q_lo, q_hi), bins)
    counts = pd.Series(bin_id).map(pd.Series(bin_id).value_counts()).to_numpy(dtype=float)
    counts = counts / max(counts.max(), 1.0)
    widths = max_width * np.sqrt(counts)
    jitter[finite] = rng.uniform(-widths, widths)
    return jitter


def wrap_panel_label(text: str) -> str:
    return "\n".join(textwrap.wrap(str(text), width=30, break_long_words=False))


def panel_letter(index: int) -> str:
    return chr(ord("a") + index)


def nice_ylim(values: pd.Series) -> tuple[float, float]:
    low = float(np.nanmin(values))
    high = float(np.nanmax(values))
    pad = max((high - low) * 0.14, 0.035)
    return low - pad, high + pad


def to_raw_units(z_value: pd.Series, scale_row: pd.Series) -> pd.Series:
    transform = str(scale_row["Transform_From_Raw_To_Analysis"])
    mu = float(scale_row["Analysis_Mean_mu"])
    sigma = float(scale_row["Analysis_SD_sigma"])
    analysis_value = z_value.astype(float) * sigma + mu
    if transform == "log1p":
        return np.expm1(analysis_value).clip(lower=0)
    return analysis_value


def x_for_plot(values: pd.Series, variable: str) -> pd.Series:
    values = values.astype(float)
    if variable in KM_DISPLAY_VARIABLES:
        return values / 1000.0
    return values


def threshold_for_plot(meta: pd.Series, variable: str) -> float | None:
    """Return the red reference line position in the same x-units as the panel."""
    for col in ("Derivative_threshold_raw_units", "Threshold_raw_units"):
        if col in meta.index and pd.notna(meta[col]):
            value = float(meta[col])
            if variable in KM_DISPLAY_VARIABLES:
                value = value / 1000.0
            return value
    return None


def get_ranked_variables(shape: pd.DataFrame) -> list[str]:
    return shape.sort_values("SHAP_Rank")["Variable"].tolist()


def get_t_to_ru_multiplier() -> dict:
    data = read_csv(DATA_FILE)
    info = {
        "t_simple_sd": None,
        "t_to_ru_multiplier": 1.0,
        "max_abs_uag_minus_ea_minus_ru": None,
        "note": "No vertical rescaling was applied.",
    }
    if {"T_simple", "PDMI_T_zscore", "PDMI_O_zscore", "PDMI"}.issubset(data.columns):
        t_simple_sd = float(data["T_simple"].std(ddof=1))
        info["t_simple_sd"] = t_simple_sd
        info["t_to_ru_multiplier"] = 1.0 / t_simple_sd
        info["max_abs_uag_minus_ea_minus_ru"] = float(
            np.max(np.abs(data["PDMI"] - (data["PDMI_O_zscore"] - data["PDMI_T_zscore"])))
        )
        info["note"] = "Existing T ALE curves were multiplied by 1 / SD(T_simple) to match final RU."
    return info


def load_uag_ale_curves() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shape = read_csv(SHAPE_TABLE)
    scaling = read_csv(SCALING_TABLE)
    scale_by_var = {r["Variable"]: r for _, r in scaling.iterrows()}

    frames = []
    for _, meta in shape.iterrows():
        var = meta["Variable"]
        curve = read_csv(ALE_DIR / f"{var}_PDMI.csv")
        curve["Outcome_Label"] = "UAG"
        curve["Group"] = meta["Group"]
        curve["Variable_Label"] = meta["Variable_Label"]
        curve["Panel_Label"] = PANEL_LABELS.get(var, meta["Variable_Label"])
        curve["Shape_Label"] = meta["Shape_Label"]
        curve["SHAP_Rank"] = int(meta["SHAP_Rank"])
        curve["MeanAbs_SHAP"] = float(meta["MeanAbs_SHAP"])
        curve["x_standardized"] = curve["center"].astype(float)
        curve["x_raw"] = to_raw_units(curve["x_standardized"], scale_by_var[var])
        curve["x_plot"] = x_for_plot(curve["x_raw"], var)
        curve["Log1p_Modelled"] = var in LOG1P_VARIABLES
        frames.append(curve)

    return pd.concat(frames, ignore_index=True), shape, scaling


def load_combined_ale_curves(shape: pd.DataFrame, scaling: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    scale_by_var = {r["Variable"]: r for _, r in scaling.iterrows()}
    t_info = get_t_to_ru_multiplier()
    multiplier = float(t_info["t_to_ru_multiplier"])

    frames = []
    outcome_map = [("T", "RU"), ("O", "EA"), ("PDMI", "UAG")]
    for _, meta in shape.iterrows():
        var = meta["Variable"]
        for source_key, label in outcome_map:
            curve = read_csv(ALE_DIR / f"{var}_{source_key}.csv")
            curve["Outcome_Label"] = label
            curve["Source_Outcome"] = source_key
            curve["Group"] = meta["Group"]
            curve["Variable_Label"] = meta["Variable_Label"]
            curve["Panel_Label"] = PANEL_LABELS.get(var, meta["Variable_Label"])
            curve["Shape_Label_UAG"] = meta["Shape_Label"]
            curve["SHAP_Rank_UAG"] = int(meta["SHAP_Rank"])
            curve["MeanAbs_SHAP_UAG"] = float(meta["MeanAbs_SHAP"])
            curve["x_standardized"] = curve["center"].astype(float)
            curve["x_raw"] = to_raw_units(curve["x_standardized"], scale_by_var[var])
            curve["x_plot"] = x_for_plot(curve["x_raw"], var)
            curve["ale_original"] = curve["ale"].astype(float)
            if source_key == "T":
                curve["ale"] = curve["ale_original"] * multiplier
                curve["Scale_Note"] = "T_simple ALE multiplied by 1 / SD(T_simple) to plot RU"
            else:
                curve["Scale_Note"] = "unchanged"
            curve["Log1p_Modelled"] = var in LOG1P_VARIABLES
            frames.append(curve)

    return pd.concat(frames, ignore_index=True), t_info


def save_all_formats(fig: mpl.figure.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def make_uag_shap_beeswarm() -> None:
    shap_df = read_csv(SHAP_CSV)
    feature_df = read_csv(FEATURE_CSV)
    if list(shap_df.columns) != list(feature_df.columns):
        raise ValueError("SHAP and feature matrices have different column order.")
    if len(shap_df) != len(feature_df):
        raise ValueError("SHAP and feature matrices have different row counts.")

    mean_abs = shap_df.abs().mean().sort_values(ascending=False)
    order = mean_abs.index.tolist()
    order_table = pd.DataFrame({
        "rank": np.arange(1, len(order) + 1),
        "variable": order,
        "variable_label": [BEESWARM_LABELS.get(v, v) for v in order],
        "mean_abs_shap": [mean_abs[v] for v in order],
        "relative_importance_percent": [mean_abs[v] / mean_abs.sum() * 100 for v in order],
    })
    order_table.to_csv(SRC_DIR / "Figure5_UAG_SHAP_beeswarm_variable_order.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.7, 5.45))
    rng = np.random.default_rng(20260621)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "uag_shap_low_high",
        ["#1687d9", "#7f4fd9", "#f0054f"],
    )

    y_positions = np.arange(len(order))[::-1]
    for row_idx, variable in enumerate(order):
        y0 = y_positions[row_idx]
        x = shap_df[variable].to_numpy(dtype=float)
        feature_value = feature_df[variable].to_numpy(dtype=float)
        jitter = density_jitter(x, rng)
        ax.scatter(
            x,
            y0 + jitter,
            c=robust_normalize(feature_value),
            cmap=cmap,
            s=9,
            alpha=0.76,
            linewidths=0,
            rasterized=True,
        )

    ax.axvline(0, color="#6f6f6f", linewidth=1.0, zorder=0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([BEESWARM_LABELS.get(v, v) for v in order])
    ax.set_xlabel("SHAP value for UAG")
    ax.grid(axis="y", color="#d8d8d8", linestyle=(0, (1.5, 4)), linewidth=0.65)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.8, len(order) - 0.2)
    x_abs = np.nanmax(np.abs(shap_df[order].to_numpy(dtype=float)))
    ax.set_xlim(-x_abs * 1.08, x_abs * 1.08)

    fig.text(
        0.24,
        0.975,
        "SHAP-based importance and individual-grid contributions of fifteen predictors on UAG",
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
    )
    fig.text(
        0.24,
        0.948,
        f"Random Forest, n = {len(shap_df):,} grids; features ordered by mean |SHAP|",
        ha="left",
        va="top",
        fontsize=6.8,
        color="#4d4d4d",
    )

    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=0, vmax=1), cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, pad=0.018, fraction=0.035)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Standardized feature value", rotation=270, labelpad=14)
    cbar.outline.set_visible(False)

    fig.subplots_adjust(left=0.24, right=0.86, top=0.90, bottom=0.10)
    save_all_formats(fig, FIG_DIR / "Figure5_UAG_SHAP_beeswarm_readable")
    plt.close(fig)


def plot_uag_ale(all_curves: pd.DataFrame, shape: pd.DataFrame, filename: str, shared_y: bool) -> None:
    variables = get_ranked_variables(shape)
    global_y_min, global_y_max = nice_ylim(all_curves["ale"])
    fig, axes = plt.subplots(5, 3, figsize=(7.95, 10.9), sharey=shared_y)
    axes = axes.ravel()

    for panel_index, (ax, var) in enumerate(zip(axes, variables)):
        d = all_curves.loc[all_curves["Variable"] == var].sort_values("x_plot").copy()
        meta = shape.loc[shape["Variable"] == var].iloc[0]
        color = GROUP_COLORS[str(meta["Group"])]
        y_min, y_max = (global_y_min, global_y_max) if shared_y else nice_ylim(d["ale"])

        ax.axhline(0, color="#B8B8B8", lw=0.6, zorder=0)
        ax.plot(d["x_plot"], d["ale"], color=color, lw=1.55)
        ax.scatter(d["x_plot"], d["ale"], color=color, s=7, alpha=0.75, linewidths=0)
        ax.set_ylim(y_min, y_max)

        label = wrap_panel_label(PANEL_LABELS.get(var, str(meta["Variable_Label"])))
        ax.set_title(f"({panel_letter(panel_index)}) {label}", loc="left", fontsize=6.25, fontweight="bold", pad=3)
        ax.text(
            0.02,
            0.91,
            str(meta["Shape_Label"]),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.8,
            color="#555555",
        )
        if not shared_y:
            ax.text(
                0.98,
                0.06,
                f"range={float(d['ale'].max() - d['ale'].min()):.3f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=5.6,
                color="#777777",
            )

        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(axis="y", color="#E8E8E8", lw=0.45)
        ax.tick_params(labelsize=6.0)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#444444")

    for row in range(5):
        axes[row * 3].set_ylabel("ALE contribution to predicted UAG", fontsize=6.8)

    group_handles = [
        mpl.lines.Line2D([0], [0], color=GROUP_COLORS[g], lw=2.0, label=GROUP_LABELS[g])
        for g in ["G_5D", "G_demo", "G_syntax", "G_streetscape"]
    ]
    fig.legend(
        handles=group_handles,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.992),
        fontsize=6.8,
        handlelength=1.8,
        columnspacing=1.0,
    )

    y_mode = "shared y-axis" if shared_y else "free y-axis"
    fig.supxlabel(
        "Predictor value in raw units where available; log1p variables are explicitly marked in panel titles",
        y=0.042,
        fontsize=7.0,
    )
    fig.suptitle(
        f"One-dimensional ALE profiles for all fifteen predictors of UAG ({y_mode}; ordered by UAG SHAP rank)",
        y=1.020,
        fontsize=8.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.958), h_pad=1.25, w_pad=0.95)
    save_all_formats(fig, FIG_DIR / filename)
    plt.close(fig)


def plot_uag_ale_transition_marked(all_curves: pd.DataFrame, shape: pd.DataFrame, filename: str, shared_y: bool) -> None:
    variables = get_ranked_variables(shape)
    global_y_min, global_y_max = nice_ylim(all_curves["ale"])
    fig, axes = plt.subplots(5, 3, figsize=(7.75, 9.65), sharey=shared_y)
    axes = axes.ravel()

    for panel_index, (ax, var) in enumerate(zip(axes, variables)):
        d = all_curves.loc[all_curves["Variable"] == var].sort_values("x_plot").copy()
        meta = shape.loc[shape["Variable"] == var].iloc[0]
        color = GROUP_COLORS[str(meta["Group"])]
        y_min, y_max = (global_y_min, global_y_max) if shared_y else nice_ylim(d["ale"])

        ax.axhline(0, color="#B8B8B8", lw=0.6, zorder=0)
        red_x = threshold_for_plot(meta, var)
        if red_x is not None and np.nanmin(d["x_plot"]) <= red_x <= np.nanmax(d["x_plot"]):
            ax.axvline(red_x, color="#C7362F", lw=0.75, linestyle=(0, (3.0, 2.4)), alpha=0.68, zorder=1)
            label = f"{red_x:.3g}"
            if var == "x_log_d_metro":
                label = f"{red_x:.2f} km"
            elif var == "x_d_center":
                label = f"{red_x:.2f} km"
            x_frac = (red_x - float(np.nanmin(d["x_plot"]))) / max(
                float(np.nanmax(d["x_plot"]) - np.nanmin(d["x_plot"])),
                1e-12,
            )
            x_frac = min(max(x_frac, 0.04), 0.96)
            ha = "center"
            if x_frac < 0.10:
                ha = "left"
            elif x_frac > 0.90:
                ha = "right"
            ax.text(
                red_x,
                0.035,
                label,
                transform=blended_transform_factory(ax.transData, ax.transAxes),
                ha=ha,
                va="bottom",
                fontsize=5.4,
                color="#A92822",
                rotation=0,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78),
                clip_on=True,
            )

        ax.plot(d["x_plot"], d["ale"], color=color, lw=1.55)
        ax.scatter(d["x_plot"], d["ale"], color=color, s=7, alpha=0.75, linewidths=0)
        ax.set_ylim(y_min, y_max)

        label = wrap_panel_label(PANEL_LABELS.get(var, str(meta["Variable_Label"])))
        ax.set_title(f"({panel_letter(panel_index)}) {label}", loc="left", fontsize=6.8, fontweight="bold", pad=3)
        ax.tick_params(labelsize=5.8, pad=1.0)
        ax.grid(axis="y", color="#E8E8E8", lw=0.45)

    for row in range(5):
        axes[row * 3].set_ylabel("ALE contribution to predicted UAG", fontsize=6.8)

    group_handles = [
        mpl.lines.Line2D([0], [0], color=GROUP_COLORS[g], lw=2.0, label=GROUP_LABELS[g])
        for g in ["G_5D", "G_demo", "G_syntax", "G_streetscape"]
    ]
    red_handle = mpl.lines.Line2D(
        [0], [0], color="#C7362F", lw=0.9, linestyle=(0, (3.0, 2.4)),
        label="Empirical transition/reference point"
    )
    fig.legend(
        handles=group_handles + [red_handle],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.006),
        fontsize=6.6,
        handlelength=1.8,
    )

    y_mode = "shared y-axis" if shared_y else "free y-axis"
    fig.supxlabel(
        "Predictor value in raw units where available; log1p variables are explicitly marked in panel titles",
        y=0.042,
        fontsize=7.0,
    )
    fig.suptitle(
        f"One-dimensional ALE profiles for all fifteen predictors of UAG with empirical reference lines ({y_mode})",
        y=1.006,
        fontsize=8.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.070, 1, 0.965), h_pad=1.95, w_pad=0.95)
    save_all_formats(fig, FIG_DIR / filename)
    plt.close(fig)


def plot_combined_ale(all_curves: pd.DataFrame, shape: pd.DataFrame, filename: str, shared_y: bool) -> None:
    variables = get_ranked_variables(shape)
    global_y_min, global_y_max = nice_ylim(all_curves["ale"])
    fig, axes = plt.subplots(5, 3, figsize=(7.75, 9.65), sharey=shared_y)
    axes = axes.ravel()

    for panel_index, (ax, var) in enumerate(zip(axes, variables)):
        d_var = all_curves.loc[all_curves["Variable"] == var].copy()
        meta = shape.loc[shape["Variable"] == var].iloc[0]
        y_min, y_max = (global_y_min, global_y_max) if shared_y else nice_ylim(d_var["ale"])

        ax.axhline(0, color="#B8B8B8", lw=0.6, zorder=0)
        for outcome in ["RU", "EA", "UAG"]:
            d = d_var.loc[d_var["Outcome_Label"] == outcome].sort_values("x_plot")
            style = LINE_STYLES[outcome]
            ax.plot(
                d["x_plot"],
                d["ale"],
                color=style["color"],
                lw=style["lw"],
                alpha=style["alpha"],
                label=style["label"],
                zorder=3 if outcome == "UAG" else 2,
            )

        ax.set_ylim(y_min, y_max)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(axis="y", color="#E8E8E8", lw=0.45)
        ax.tick_params(labelsize=6.0)
        label = wrap_panel_label(PANEL_LABELS.get(var, str(meta["Variable_Label"])))
        ax.set_title(f"({panel_letter(panel_index)}) {label}", loc="left", fontsize=6.8, fontweight="bold", pad=3)
        ax.text(
            0.02,
            0.91,
            f"UAG rank {int(meta['SHAP_Rank'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.6,
            color="#666666",
        )
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#444444")

    for row in range(5):
        axes[row * 3].set_ylabel("ALE contribution to predicted outcome", fontsize=6.8)

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            color=LINE_STYLES[name]["color"],
            lw=max(LINE_STYLES[name]["lw"], 1.6),
            alpha=LINE_STYLES[name]["alpha"],
            label=LINE_STYLES[name]["label"],
        )
        for name in ["RU", "EA", "UAG"]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.992),
        fontsize=7.0,
        handlelength=2.0,
        columnspacing=1.4,
    )

    y_mode = "shared y-axis" if shared_y else "free y-axis"
    fig.supxlabel(
        "Predictor value in raw units where available; log1p variables are explicitly marked in panel titles",
        y=0.042,
        fontsize=7.0,
    )
    fig.suptitle(
        f"ALE profiles for RU, EA and UAG ({y_mode}; ordered by UAG SHAP rank)",
        y=1.020,
        fontsize=8.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.958), h_pad=1.25, w_pad=0.95)
    save_all_formats(fig, FIG_DIR / filename)
    plt.close(fig)


def write_source_data(
    uag_curves: pd.DataFrame,
    combined_curves: pd.DataFrame,
    shape: pd.DataFrame,
    scaling: pd.DataFrame,
    t_info: dict,
) -> None:
    uag_cols = [
        "Outcome_Label", "Group", "Variable", "Variable_Label", "Panel_Label", "Shape_Label",
        "SHAP_Rank", "MeanAbs_SHAP", "bin", "n", "x_standardized", "x_raw", "x_plot",
        "Log1p_Modelled", "ale", "local_effect",
    ]
    combined_cols = [
        "Outcome_Label", "Source_Outcome", "Scale_Note", "Group", "Variable", "Variable_Label",
        "Panel_Label", "Shape_Label_UAG", "SHAP_Rank_UAG", "MeanAbs_SHAP_UAG",
        "bin", "n", "x_standardized", "x_raw", "x_plot", "Log1p_Modelled",
        "ale", "ale_original", "local_effect",
    ]
    uag_curves[uag_cols].to_csv(SRC_DIR / "FigureS_UAG_15panel_ALE_source_data.csv", index=False, encoding="utf-8-sig")
    combined_curves[combined_cols].to_csv(
        SRC_DIR / "FigureS_combined_RU_EA_UAG_15panel_ALE_source_data.csv",
        index=False,
        encoding="utf-8-sig",
    )
    shape.to_csv(SRC_DIR / "FigureS_UAG_ALE_shape_typology_used.csv", index=False, encoding="utf-8-sig")
    scaling.to_csv(SRC_DIR / "FigureS_UAG_ALE_scaling_used.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(SHAP_CSV, SRC_DIR / "Figure5_UAG_SHAP_values_matrix_used.csv")
    shutil.copy2(FEATURE_CSV, SRC_DIR / "Figure5_UAG_standardized_feature_matrix_used.csv")

    audit = {
        "n_grids_shap": int(read_csv(SHAP_CSV).shape[0]),
        "n_variables": int(shape["Variable"].nunique()),
        "outcome_renaming": {"P": "RU", "D": "EA", "PDMI": "UAG", "T": "RU", "O": "EA"},
        "log1p_variables_marked": sorted(LOG1P_VARIABLES),
        "km_display_variables": sorted(KM_DISPLAY_VARIABLES),
        "panel_order": get_ranked_variables(shape),
        "t_to_ru_scaling_check": t_info,
    }
    (CHECK_DIR / "Figure5_FigureS_UAG_SHAP_ALE_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    setup_mpl()

    make_uag_shap_beeswarm()
    uag_curves, shape, scaling = load_uag_ale_curves()
    combined_curves, t_info = load_combined_ale_curves(shape, scaling)
    write_source_data(uag_curves, combined_curves, shape, scaling, t_info)

    plot_uag_ale(
        uag_curves,
        shape,
        filename="FigureS_UAG_15panel_ALE_raw_units_free_y_ranked",
        shared_y=False,
    )
    plot_uag_ale(
        uag_curves,
        shape,
        filename="FigureS_UAG_15panel_ALE_raw_units_shared_y_ranked",
        shared_y=True,
    )
    plot_uag_ale_transition_marked(
        uag_curves,
        shape,
        filename="FigureS_UAG_15panel_ALE_raw_units_free_y_ranked_transition_marked_xaxislabels_clean",
        shared_y=False,
    )
    plot_uag_ale_transition_marked(
        uag_curves,
        shape,
        filename="FigureS_UAG_15panel_ALE_raw_units_shared_y_ranked_transition_marked_xaxislabels_clean",
        shared_y=True,
    )
    plot_combined_ale(
        combined_curves,
        shape,
        filename="FigureS_combined_RU_EA_UAG_15panel_ALE_raw_units_free_y_ranked",
        shared_y=False,
    )
    plot_combined_ale(
        combined_curves,
        shape,
        filename="FigureS_combined_RU_EA_UAG_15panel_ALE_raw_units_shared_y_ranked",
        shared_y=True,
    )

    print(f"Saved figures to: {FIG_DIR}")
    print(f"Saved source data to: {SRC_DIR}")
    print(f"Saved checks to: {CHECK_DIR}")


if __name__ == "__main__":
    main()
