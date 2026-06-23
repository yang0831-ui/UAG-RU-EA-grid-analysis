from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r"D:\城市活力gis 相关\4.6最新数据 -claude")
SOURCE_DIR = ROOT / "paper_update_Fig4_Fig5_TO_PDMI_20260524"
SCATTER_CSV = SOURCE_DIR / "Figure4_TO_scatter_data.csv"
SUMMARY_CSV = SOURCE_DIR / "Figure4_5_summary.csv"

OUT_ROOT = ROOT / "paper_update_Fig4_RU_EA_UAG_scatter_20260621"
FIG_DIR = OUT_ROOT / "figures"
SRC_DIR = OUT_ROOT / "source_data"
CHECK_DIR = OUT_ROOT / "checks"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.linewidth": 0.8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def save_all_formats(fig: mpl.figure.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def main() -> None:
    setup_style()
    ensure_dirs()

    df = read_csv(SCATTER_CSV)
    summary = read_csv(SUMMARY_CSV).iloc[0]

    required = ["T_z", "O_z", "PDMI"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in scatter data: {missing}")

    # Current manuscript terminology:
    # RU = final z-standardised routine-use surface, formerly labelled T_z.
    # EA = final z-standardised experiential-attention surface, formerly labelled O_z.
    # UAG = EA - RU, formerly labelled PDMI.
    ru = df["T_z"].to_numpy(dtype=float)
    ea = df["O_z"].to_numpy(dtype=float)
    uag = df["PDMI"].to_numpy(dtype=float)
    n = len(df)

    max_abs_uag_check = float(np.nanmax(np.abs(uag - (ea - ru))))
    if max_abs_uag_check > 1e-8:
        raise ValueError(f"UAG check failed: max |UAG - (EA - RU)| = {max_abs_uag_check}")

    ru_median = float(summary["T_z_median"])
    ea_median = float(summary["O_z_median"])

    lim_min = float(np.nanmin([ru.min(), ea.min()]))
    lim_max = float(np.nanmax([ru.max(), ea.max()]))
    pad = 0.12 * (lim_max - lim_min)
    lims = (lim_min - pad, lim_max + pad)

    fig, ax = plt.subplots(figsize=(6.4, 5.7))

    vmax = float(np.nanpercentile(np.abs(uag), 99))
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"]

    sc = ax.scatter(
        ru,
        ea,
        c=uag,
        cmap=cmap,
        norm=norm,
        s=12,
        alpha=0.72,
        linewidths=0,
        rasterized=True,
    )

    ax.plot(
        lims,
        lims,
        color="#262626",
        linestyle="--",
        linewidth=1.1,
        label="45-degree identity line: EA = RU",
    )

    # Dotted zero lines show the standardised origin; dash-dot lines define the median split.
    ax.axvline(0, color="#b8b8b8", linestyle=":", linewidth=0.9)
    ax.axhline(0, color="#b8b8b8", linestyle=":", linewidth=0.9)
    ax.axvline(ru_median, color="#8f8f8f", linestyle="-.", linewidth=0.9)
    ax.axhline(ea_median, color="#8f8f8f", linestyle="-.", linewidth=0.9)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("RU (z-score): routine use")
    ax.set_ylabel("EA (z-score): experiential attention")
    ax.set_title("Grid-level RU x EA scatter coloured by UAG", fontsize=10, pad=10)

    label_style = {
        "fontsize": 8.4,
        "fontweight": "bold",
        "bbox": {"boxstyle": "round,pad=0.22", "fc": "white", "ec": "none", "alpha": 0.92},
    }
    positions = {
        "RU-EA-LH": (0.03, 0.96, "left", "top", "low RU / high EA", "#2b6f95"),
        "RU-EA-HH": (0.94, 0.96, "right", "top", "high RU / high EA", "#8f174f"),
        "RU-EA-LL": (0.03, 0.08, "left", "bottom", "low RU / low EA", "#2b4f68"),
        "RU-EA-HL": (0.97, 0.04, "right", "bottom", "high RU / low EA", "#bf6b17"),
    }
    for code, (x, y, ha, va, desc, color) in positions.items():
        ax.text(
            x,
            y,
            f"{code}\n{desc}",
            transform=ax.transAxes,
            ha=ha,
            va=va,
            color=color,
            **label_style,
        )

    ax.legend(loc="upper left", frameon=False, fontsize=7, handlelength=2.8)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("UAG = EA - RU", rotation=270, labelpad=13)
    cbar.outline.set_linewidth(0.6)

    ax.text(
        0.0,
        -0.105,
        f"n = {n:,} grids. RU-EA quadrants are defined by median RU and median EA.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
        color="#4d4d4d",
    )

    fig.tight_layout()
    base = FIG_DIR / "Figure4_RU_EA_grid_scatter_UAG_labels"
    save_all_formats(fig, base)
    plt.close(fig)

    renamed = df.rename(
        columns={
            "T_z": "RU_z",
            "O_z": "EA_z",
            "PDMI": "UAG",
            "T_simple": "RU_pre_final_standardisation",
            "O_simple": "EA_z_original",
            "TO_quadrant": "RU_EA_quadrant",
        }
    ).copy()
    if "RU_EA_quadrant" in renamed.columns:
        renamed["RU_EA_quadrant"] = "RU-EA-" + renamed["RU_EA_quadrant"].astype(str)
    renamed.to_csv(SRC_DIR / "Figure4_RU_EA_scatter_data_used.csv", index=False, encoding="utf-8-sig")

    audit = {
        "source_scatter_csv": str(SCATTER_CSV),
        "source_summary_csv": str(SUMMARY_CSV),
        "n_grids": int(n),
        "axis_mapping": {"old_T_z": "RU_z", "old_O_z": "EA_z", "old_PDMI": "UAG"},
        "formula_check": "UAG = EA - RU",
        "max_abs_uag_minus_ea_minus_ru": max_abs_uag_check,
        "ru_median": ru_median,
        "ea_median": ea_median,
        "pearson_RU_EA": float(summary["pearson_Tz_Oz"]),
        "spearman_RU_EA": float(summary["spearman_Tz_Oz"]),
        "note": "Only labels were updated; source coordinates are the final standardised RU/EA values used in the previous T/O scatter.",
    }
    (CHECK_DIR / "Figure4_RU_EA_UAG_scatter_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved figures to: {FIG_DIR}")
    print(f"Saved source data to: {SRC_DIR}")
    print(f"Saved checks to: {CHECK_DIR}")


if __name__ == "__main__":
    main()
