import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter
import Parameters as p

PARAMS = ["A_plus", "tau_plus", "A_minus", "tau_minus", "B"]
LABELS_PAR = {
    "A_plus": r"$A_+$",
    "tau_plus": r"$\tau_+$",
    "A_minus": r"$A_-$",
    "tau_minus": r"$\tau_-$",
    "B": r"$B$",
}
STEPS_PAR = {
    "A_plus": 40,
    "tau_plus": 4,
    "A_minus": 40,
    "tau_minus": 6,
    "B": 0.1,
}
FMTS_PAR = {
    "A_plus": "%.0f",
    "tau_plus": "%.1f",
    "A_minus": "%.0f",
    "tau_minus": "%.1f",
    "B": "%.1f",
}

PULLS = ["pull_A_plus", "pull_tau_plus", "pull_A_minus", "pull_tau_minus", "pull_B", "pull_R"]
LABELS_PULL = {
    "pull_A_plus": r"Pull $A_+$",
    "pull_tau_plus": r"Pull $\tau_+$",
    "pull_A_minus": r"Pull $A_-$",
    "pull_tau_minus": r"Pull $\tau_-$",
    "pull_B": r"Pull $B$",
    "pull_R": r"Pull $R$",
}
STEPS_PULL = {col: 2 for col in PULLS}
FMTS_PULL = {col: "%.0f" for col in PULLS}


def corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return np.nan
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def plot_lower(x, y, true_vals=None, **kwargs):
    ax = plt.gca()
    ax.scatter(x, y, s=10, alpha=0.35, color="#084A8D", edgecolors="none")
    ax.axvline(true_vals[x.name], color="#E74C3C", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axhline(true_vals[y.name], color="#E74C3C", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.grid(alpha=0.2)


def plot_diag(x, true_vals=None, **kwargs):
    ax = plt.gca()
    ax.hist(x, bins=30, color="#2E86C1", alpha=0.75, histtype="stepfilled")
    ax.axvline(true_vals[x.name], color="#E74C3C", linestyle="--", linewidth=1.2)


def plot_upper_corr(x, y, **kwargs):
    ax = plt.gca()
    r = corr(x, y)
    if np.isfinite(r):
        ax.set_facecolor(plt.get_cmap("coolwarm")((r + 1) / 2))
        text_color = "white" if abs(r) > 0.6 else "black"
    else:
        text_color = "black"
    ax.text(
        0.5, 0.5, rf"$\rho = {r:.2f}$",
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=12, fontweight="bold",
        color=text_color,
    )
    ax.tick_params(which="both", length=0)


def set_centered_ticks(grid, cols, true_vals, steps, fmts, n_side=2, labelsize=8):
    for j, col in enumerate(cols):
        v0 = true_vals[col]
        step = steps[col]
        ticks = [v0 + k * step for k in range(-n_side, n_side + 1)]
        lim = (v0 - (n_side + 0.6) * step, v0 + (n_side + 0.6) * step)

        ax_x = grid.axes[-1, j]
        ax_x.set_xticks(ticks)
        ax_x.set_xlim(lim)
        ax_x.xaxis.set_major_formatter(FormatStrFormatter(fmts[col]))
        ax_x.tick_params(axis="x", labelsize=labelsize, length=3)

        if j > 0:
            ax_y = grid.axes[j, 0]
            ax_y.set_yticks(ticks)
            ax_y.set_ylim(lim)
            ax_y.yaxis.set_major_formatter(FormatStrFormatter(fmts[col]))
            ax_y.tick_params(axis="y", labelsize=labelsize, length=3)


def main(csv_path=p.CSV_FIT_RESULTS, true_values=p.true_values, out_dir=p.OUTPUT_CORRELATIONS_DIR,):
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        sys.exit(f"Error: CSV file '{csv_path}' not found. Run fit and analysis first.")

    df_results = pd.read_csv(csv_path)
    missing_cols = [col for col in PULLS if col not in df_results.columns]
    if missing_cols:
        sys.exit(
            f"Error: missing pull columns {missing_cols} in '{csv_path}'. "
            "Please run Analysis.py before Correlations.py."
        )

    ok = df_results[df_results["fit_ok"] == True]
    true_vals = {
        **true_values,
        **{col: 0.0 for col in PULLS},
    }

    print("Generating correlation plots...")

    # 1. Corner plot of fitted parameters
    cpar = sns.PairGrid(ok[PARAMS], height=2.5)
    cpar.map_lower(plot_lower, true_vals=true_vals)
    cpar.map_diag(plot_diag, true_vals=true_vals)
    cpar.map_upper(plot_upper_corr)

    for ax in cpar.axes[-1, :]:
        ax.set_xlabel(LABELS_PAR[ax.get_xlabel()], fontsize=12)
    for ax in cpar.axes[:, 0]:
        ax.set_ylabel(LABELS_PAR[ax.get_ylabel()], fontsize=12)

    set_centered_ticks(cpar, PARAMS, true_vals, STEPS_PAR, FMTS_PAR, n_side=2)
    cpar.axes[0, 0].set_yticks([])
    cpar.figure.subplots_adjust(top=0.92)
    cpar.figure.suptitle("Corner plot and correlations (fitted parameters)", fontsize=14)
    cpar.savefig(out_dir / "corner_plot_full_parameters.pdf", dpi=300, bbox_inches="tight")
    plt.close(cpar.fig)

    # 2. Corner plot of pull values (5 fit parameters)
    cp = sns.PairGrid(ok[PULLS[:-1]], height=2.5)
    cp.map_lower(plot_lower, true_vals=true_vals)
    cp.map_diag(plot_diag, true_vals=true_vals)
    cp.map_upper(plot_upper_corr)

    for ax in cp.axes[-1, :]:
        ax.set_xlabel(LABELS_PULL[ax.get_xlabel()], fontsize=12)
    for ax in cp.axes[:, 0]:
        ax.set_ylabel(LABELS_PULL[ax.get_ylabel()], fontsize=12)

    set_centered_ticks(cp, PULLS[:-1], true_vals, STEPS_PULL, FMTS_PULL, n_side=2)
    cp.axes[0, 0].set_yticks([])
    cp.figure.subplots_adjust(top=0.92)
    cp.figure.suptitle("Corner plot and correlations (Pull values)", fontsize=14)
    cp.savefig(out_dir / "corner_plot_full_pull.pdf", dpi=300, bbox_inches="tight")
    plt.close(cp.fig)

    # 3. Correlation between each Pull and chi2_red
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    for ax, col in zip(axes.ravel(), PULLS):
        y = ok[col]
        r = corr(ok["chi2_red"], y)

        ax.scatter(ok["chi2_red"], y, s=15, alpha=0.45, color="#084A8D", edgecolors="none")
        ax.axvline(1.0, color="#E74C3C", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axhline(0.0, color="#E74C3C", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xlabel(r"$\chi^2 / \mathrm{ndof}$", fontsize=11)
        ax.set_ylabel(LABELS_PULL[col], fontsize=11)
        ax.grid(alpha=0.25)
        ax.text(
            0.05, 0.88, rf"$\rho = {r:.2f}$",
            transform=ax.transAxes,
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    fig.suptitle(r"Correlation between $\chi^2 / \mathrm{ndof}$ and Pulls", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "pull_chi_correlation.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation between pull squared and chi2_red
    pull_squared = sum(ok[name] ** 2 for name in PULLS[:-1])
    thresholds = np.asarray((1, 5, 10, 15, 20, 25, 30, 35, 40), dtype=int)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12), sharex=True)

    for N, ax in zip(thresholds, axes.ravel()):
        mask = pull_squared < N
        chi_cut = ok["chi2_red"][mask]
        p2_cut = pull_squared[mask]
        rho_pull2_chi = corr(chi_cut, p2_cut)

        ax.scatter(chi_cut, p2_cut, s=15, alpha=0.45, color="#084A8D", edgecolors="none")
        ax.axvline(1.0, color="#E74C3C", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(rf"$\mathrm{{Pull}}^2 < {N}$", fontsize=12)
        ax.set_xlabel(r"$\chi^2 / \mathrm{ndof}$", fontsize=11)
        ax.set_ylabel(r"Pull$^2$", fontsize=11)
        ax.grid(alpha=0.25)
        ax.text(
            0.05, 0.85,
            rf"$\rho = {rho_pull2_chi:.2f}$" + f"\nN = {len(chi_cut)}",
            transform=ax.transAxes,
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    fig.suptitle(r"Correlation between $\chi^2 / \mathrm{ndof}$ and $\mathrm{Pull}^2$", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "pull_squared_chi_correlation.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Correlation between each Pull and Pull R
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for ax, col in zip(axes_flat, PULLS[:-1]):
        y = ok[col]
        r = corr(ok["pull_R"], y)

        ax.scatter(ok["pull_R"], y, s=15, alpha=0.45, color="#084A8D", edgecolors="none")
        ax.set_xlabel(r"Pull $R$", fontsize=11)
        ax.set_ylabel(LABELS_PULL[col], fontsize=11)
        ax.grid(alpha=0.25)
        ax.text(
            0.05, 0.88, rf"$\rho = {r:.2f}$",
            transform=ax.transAxes,
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    axes_flat[-1].axis("off")
    fig.suptitle(r"Correlation between Pull $R$ and Pulls Parameters", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "pull_R_correlation.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Correlation plots saved!")


if __name__ == "__main__":
    main()