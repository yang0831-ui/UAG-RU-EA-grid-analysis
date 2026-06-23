from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


ROOT = Path(r"D:\城市活力gis 相关\4.6最新数据 -claude")
OUT_ROOT = ROOT / "paper_update_Framework_OLS_RU_EA_UAG_20260622"
FIG_DIR = OUT_ROOT / "figures"
SRC_DIR = OUT_ROOT / "source_data"
CHECK_DIR = OUT_ROOT / "checks"

INPUT = ROOT / "auxiliary_T_O_PDMI_OLS_finalT_20260605" / "auxiliary_full_OLS_final_T_O_PDMI_coefficients_HC3.csv"

for d in (FIG_DIR, SRC_DIR, CHECK_DIR):
    d.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.5,
    "axes.linewidth": 0.7,
})


GROUP_LABEL = {
    "demo": "Demographic",
    "5D": "5D built environment",
    "syntax": "Spatial syntax",
    "street": "Streetscape",
}

GROUP_COLOR = {
    "5D built environment": "#6B8FB3",
    "Demographic": "#C9955D",
    "Spatial syntax": "#76A66F",
    "Streetscape": "#B7788A",
}

DISPLAY_ORDER = [
    "x_bld_den",
    "x_poi_mix",
    "x_road_conn",
    "x_log_d_metro",
    "x_log_srv_norm",
    "x_pop15_59",
    "x_integr",
    "x_street_pc2",
    "x_log_int_den",
    "x_road_den",
    "x_d_center",
    "x_log_bus_den",
    "x_edu_mean",
    "x_connect",
    "x_street_pc1",
]

LABEL_OVERRIDE = {
    "x_bld_den": "Building density",
    "x_poi_mix": "POI functional mix",
    "x_road_conn": "Road connectivity",
    "x_log_d_metro": "Distance to metro (log)",
    "x_log_srv_norm": "Service accessibility (log)",
    "x_pop15_59": "Working-age population share",
    "x_integr": "Space-syntax integration",
    "x_street_pc2": "Streetscape PC2",
    "x_log_int_den": "Intersection density (log)",
    "x_road_den": "Road density",
    "x_d_center": "Distance to centre",
    "x_log_bus_den": "Bus-stop density (log)",
    "x_edu_mean": "Educational attainment",
    "x_connect": "Space-syntax connectivity",
    "x_street_pc1": "Streetscape PC1",
}


def stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def signed_text(v, sig):
    return f"{v:+.3f}{sig}"


def text_color(v, vmax):
    return "white" if abs(v) > 0.58 * vmax else "#1d1d1d"


def save_all(fig, stem):
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight")


def main():
    df = pd.read_csv(INPUT, encoding="utf-8-sig")
    df["group_label"] = df["Group"].map(GROUP_LABEL).fillna(df["Group"])
    df["plot_label"] = df["Variable"].map(LABEL_OVERRIDE).fillna(df["Readable name"])

    missing = [x for x in DISPLAY_ORDER if x not in set(df["Variable"])]
    if missing:
        raise ValueError(f"Missing variables in OLS coefficient table: {missing}")

    df = df.set_index("Variable").loc[DISPLAY_ORDER].reset_index()
    values = df[["T_beta_final", "O_beta_final", "PDMI_beta"]].rename(
        columns={"T_beta_final": "RU", "O_beta_final": "EA", "PDMI_beta": "UAG"}
    )
    pvals = df[["T_p", "O_p", "PDMI_p"]].rename(
        columns={"T_p": "RU", "O_p": "EA", "PDMI_p": "UAG"}
    )
    sig = pvals.map(stars)

    export = pd.DataFrame({
        "Group": df["group_label"],
        "Variable": df["plot_label"],
        "RU_beta": values["RU"],
        "RU_p": pvals["RU"],
        "RU_sig": sig["RU"],
        "EA_beta": values["EA"],
        "EA_p": pvals["EA"],
        "EA_sig": sig["EA"],
        "UAG_beta": values["UAG"],
        "UAG_p": pvals["UAG"],
        "UAG_sig": sig["UAG"],
    })
    export.to_csv(SRC_DIR / "Figure_framework_OLS_RU_EA_UAG_coefficients_source_data.csv", index=False, encoding="utf-8-sig")

    mat = values.to_numpy()
    vmax = float(np.nanmax(np.abs(mat)))
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "soft_red_blue",
        ["#2F5D9B", "#F4F6F8", "#B12E2E"],
        N=256,
    )

    fig, ax = plt.subplots(figsize=(6.05, 6.05))
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(3))
    ax.set_xticklabels(["RU", "EA", "UAG"], fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["plot_label"], fontsize=7.2)
    ax.tick_params(axis="both", length=0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(len(df) - 0.5, -0.5)

    # Subtle tile boundaries keep the heatmap readable when inserted into a framework panel.
    for y in range(len(df) + 1):
        ax.axhline(y - 0.5, color="white", lw=0.7)
    for x in range(4):
        ax.axvline(x - 0.5, color="white", lw=0.9)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(
                j, i, signed_text(v, sig.iloc[i, j]),
                ha="center", va="center",
                fontsize=6.3, color=text_color(v, vmax),
            )

    # Group strip on the left.
    x0 = -0.68
    for i, group in enumerate(df["group_label"]):
        color = GROUP_COLOR.get(group, "#999999")
        ax.add_patch(Rectangle((x0, i - 0.42), 0.08, 0.84, transform=ax.transData,
                               clip_on=False, color=color, lw=0))

    handles = [
        Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g], label=g)
        for g in ["5D built environment", "Demographic", "Spatial syntax", "Streetscape"]
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=4, fontsize=6.6, frameon=False, handlelength=0.9, columnspacing=1.2)

    ax.set_title("OLS coefficient contrast across RU, EA and UAG", fontsize=10.5, fontweight="bold", pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Standardized OLS coefficient (β)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.8, length=2)

    note = "Predictors are z-standardised; labels show β with HC3 significance: *** p<0.001, ** p<0.01, * p<0.05."
    fig.subplots_adjust(left=0.32, right=0.86, top=0.9, bottom=0.16)
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=6.2, color="#333333")

    save_all(fig, FIG_DIR / "Figure_framework_OLS_RU_EA_UAG_coefficient_heatmap")
    plt.close(fig)

    audit = {
        "input": str(INPUT),
        "n_variables": int(len(df)),
        "columns": ["RU", "EA", "UAG"],
        "max_abs_beta": vmax,
        "old_label_PDMI_in_figure": False,
        "note": "RU uses T_beta_final from the audited final-T OLS table; EA uses O_beta_final; UAG uses PDMI_beta renamed to UAG.",
    }
    (CHECK_DIR / "Figure_framework_OLS_RU_EA_UAG_coefficient_heatmap_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
