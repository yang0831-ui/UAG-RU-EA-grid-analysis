from pathlib import Path
import json

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(r"D:\城市活力gis 相关\4.6最新数据 -claude")
OUT_ROOT = ROOT / "paper_update_Framework_OLS_conceptual_schematic_20260622"
FIG_DIR = OUT_ROOT / "figures"
CHECK_DIR = OUT_ROOT / "checks"

for d in (FIG_DIR, CHECK_DIR):
    d.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
})


def save_all(fig, stem):
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight")


def main():
    rng = np.random.default_rng(20260622)
    x = np.linspace(-2.2, 2.2, 58)
    y_hat = 0.45 + 0.72 * x
    y = y_hat + rng.normal(0, 0.55, size=len(x))

    fig, ax = plt.subplots(figsize=(4.25, 3.0))
    ax.set_facecolor("#fbfbfa")

    # Draw residuals for a subset to show the OLS minimisation object without clutter.
    residual_idx = np.arange(4, len(x), 8)
    for i in residual_idx:
        ax.plot([x[i], x[i]], [y_hat[i], y[i]], color="#9AA4AF", lw=0.8, alpha=0.75, zorder=1)

    ax.scatter(
        x, y,
        s=18,
        color="#496F9E",
        edgecolor="white",
        linewidth=0.35,
        alpha=0.86,
        zorder=2,
    )
    ax.plot(x, y_hat, color="#B3312D", lw=2.0, zorder=3)

    # Slope arrow and residual label.
    ax.annotate(
        r"$\beta$",
        xy=(1.55, 0.45 + 0.72 * 1.55),
        xytext=(0.65, 0.45 + 0.72 * 0.65 + 0.55),
        arrowprops=dict(arrowstyle="->", color="#B3312D", lw=1.0),
        color="#B3312D",
        fontsize=12,
        fontweight="bold",
    )
    i = residual_idx[2]
    ax.text(x[i] + 0.08, (y[i] + y_hat[i]) / 2, r"$\epsilon_i$", color="#5F6973", fontsize=10, va="center")

    ax.text(
        0.02, 0.95,
        "OLS",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=15,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        0.02, 0.84,
        "estimate average linear association",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=7.4,
        color="#333333",
    )

    ax.text(
        0.98, 0.08,
        r"$Y_i=\beta_0+X_i\beta+\epsilon_i$",
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=8.2,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D5D9DE", linewidth=0.7),
    )

    ax.set_xlabel("Predictor space (X)", fontsize=8.5)
    ax.set_ylabel("Outcome (RU / EA / UAG)", fontsize=8.5)
    ax.tick_params(labelsize=7, length=3)
    ax.grid(True, color="#E6E8EB", lw=0.5, zorder=0)

    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(min(y.min(), y_hat.min()) - 0.55, max(y.max(), y_hat.max()) + 0.45)

    fig.text(
        0.5, 0.005,
        "Conceptual schematic only; empirical OLS coefficients are reported separately.",
        ha="center", va="bottom", fontsize=6.4, color="#555555",
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.22)

    save_all(fig, FIG_DIR / "Figure_framework_OLS_conceptual_scatter")
    plt.close(fig)

    audit = {
        "figure_type": "conceptual schematic",
        "uses_empirical_data": False,
        "intended_use": "framework icon/panel representing the OLS layer",
        "exports": ["png", "pdf", "svg", "tiff"],
    }
    (CHECK_DIR / "Figure_framework_OLS_conceptual_scatter_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
