"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import Parameters as p

ROOT=Path(__file__).resolve().parent.parent.parent
csv_path = p.OUTPUT_PAR_MATRIX_DIR / "log" / "par_matrix_summary.csv"
print(f"Reading CSV file: {csv_path}")
df=pd.read_csv(csv_path, index_col=0)
print(df)

columns = df.columns
#print(f"Columns in CSV: {columns}")
fixed_params ={
    "tau_plus_fixed": np.unique(df[columns[1]].values),
    "tau_minus_fixed": np.unique(df[columns[2]].values),
    "R_fixed": np.unique(df[columns[3]].values),
    "B_day_fixed": np.unique(df[columns[4]].values),
    "days_fixed": np.unique(df[columns[6]].values),
}
#print(f"Fixed parameters: {fixed_params}")

#----------------------------------------------------------
# Plot bias 
#----------------------------------------------------------
tau_p_val = fixed_params["tau_plus_fixed"][0]
days_val = 12

filtered = df[(df["tau_plus_true"] == tau_p_val) & (df["days"] == days_val)]

tau_m_vals = np.sort(filtered["tau_minus_true"].unique())
r_vals = np.sort(filtered["R_true"].unique())

fig, axes = plt.subplots(1, len(tau_m_vals), figsize=(5 * len(tau_m_vals), 5), sharey=True)
if len(tau_m_vals) == 1:
    axes = [axes]

for ax, tau_m in zip(axes, tau_m_vals):
    sub_tm = filtered[filtered["tau_minus_true"] == tau_m]
    for r_val in r_vals:
        sub = sub_tm[sub_tm["R_true"] == r_val].sort_values("B_day_true")
        y_diff = sub["mean_tau_plus"] - sub["tau_plus_true"]
        y_err = sub["mean_err_tau_plus"] / np.sqrt(sub["n_fit_ok"])
        ax.errorbar(sub["B_day_true"], y_diff, yerr=y_err, marker="o", capsize=3, label=f"R={r_val:.2f}",)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"tau_minus_true = {tau_m:.2f}")
    ax.set_xlabel("B_day_true")
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel("mean_tau_plus - tau_plus_true")
axes[-1].legend(title="R_true", bbox_to_anchor=(1.05, 1), loc="upper left")
fig.suptitle(f"Bias on tau_plus (tau_plus_true={tau_p_val:.2f}, days={days_val})")
#plt.tight_layout()

#----------------------------------------------------------
# Heatmap of Bias
#----------------------------------------------------------
sub_tp = df[df["tau_plus_true"] == tau_p_val].copy()
sub_tp["bias_tau_plus"] = sub_tp["mean_tau_plus"] - sub_tp["tau_plus_true"]

days_vals = np.sort(sub_tp["days"].unique())
tau_m_vals = np.sort(sub_tp["tau_minus_true"].unique())
r_vals = np.sort(sub_tp["R_true"].unique())
b_vals = np.sort(sub_tp["B_day_true"].unique())

vmax = np.max(np.abs(sub_tp["bias_tau_plus"]))

fig_hm, axes_hm = plt.subplots(len(days_vals), len(tau_m_vals), figsize=(3.2 * len(tau_m_vals), 2.8 * len(days_vals)), sharex=True, sharey=True,)

for i, d_val in enumerate(days_vals):
    for j, tm_val in enumerate(tau_m_vals):
        ax = axes_hm[i, j]
        cell = sub_tp[(sub_tp["days"] == d_val) & (sub_tp["tau_minus_true"] == tm_val)]
        piv = cell.pivot(index="R_true", columns="B_day_true", values="bias_tau_plus")
        piv = piv.reindex(index=r_vals, columns=b_vals)

        im = ax.imshow(piv.values, cmap="coolwarm", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto",)

        for r_idx in range(len(r_vals)):
            for b_idx in range(len(b_vals)):
                val = piv.values[r_idx, b_idx]
                ax.text(b_idx, r_idx, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")

        if i == 0:
            ax.set_title(f"tau_minus={tm_val:.2f}", fontsize=9)
        if j == 0:
            ax.set_ylabel(f"days={d_val}\nR_true", fontsize=8)
        if i == len(days_vals) - 1:
            ax.set_xlabel("B_day_true", fontsize=8)

        ax.set_xticks(range(len(b_vals)))
        ax.set_xticklabels([f"{b:.2f}" for b in b_vals], fontsize=7)
        ax.set_yticks(range(len(r_vals)))
        ax.set_yticklabels([f"{r:.2f}" for r in r_vals], fontsize=7)

fig_hm.suptitle(f"Bias (mean_tau_plus - tau_plus_true) for tau_plus_true={tau_p_val:.2f}", fontsize=12)
fig_hm.colorbar(im, ax=axes_hm.ravel().tolist(), shrink=0.8, label="mean_tau_plus - tau_plus_true")

#-----------------------------------------------------------------
# Heatmap of code efficiency
#-----------------------------------------------------------------
sub_eff = df[df["tau_plus_true"] == tau_p_val].copy()

days_vals = np.sort(sub_eff["days"].unique())
tau_m_vals = np.sort(sub_eff["tau_minus_true"].unique())
r_vals = np.sort(sub_eff["R_true"].unique())
b_vals = np.sort(sub_eff["B_day_true"].unique())

vmin_eff = sub_eff["pct_conv_range_phy"].min()
vmax_eff = 100.0
text_thresh = vmin_eff + 0.45 * (vmax_eff - vmin_eff)

fig_eff, axes_eff = plt.subplots(len(days_vals), len(tau_m_vals), figsize=(3.2 * len(tau_m_vals), 2.8 * len(days_vals)), sharex=True, sharey=True,)

for i, d_val in enumerate(days_vals):
    for j, tm_val in enumerate(tau_m_vals):
        ax = axes_eff[i, j]
        cell = sub_eff[(sub_eff["days"] == d_val) & (sub_eff["tau_minus_true"] == tm_val)]
        piv = cell.pivot(index="R_true", columns="B_day_true", values="pct_conv_range_phy")
        piv = piv.reindex(index=r_vals, columns=b_vals)

        im_eff = ax.imshow(piv.values, cmap="plasma", vmin=vmin_eff, vmax=vmax_eff, origin="lower", aspect="auto",)

        for r_idx in range(len(r_vals)):
            for b_idx in range(len(b_vals)):
                val = piv.values[r_idx, b_idx]
                txt_color = "white" if val < text_thresh else "black"
                ax.text(b_idx, r_idx, f"{val:.1f}%", ha="center", va="center", fontsize=7, color=txt_color)

        if i == 0:
            ax.set_title(f"tau_minus={tm_val:.2f}", fontsize=9)
        if j == 0:
            ax.set_ylabel(f"days={d_val}\nR_true", fontsize=8)
        if i == len(days_vals) - 1:
            ax.set_xlabel("B_day_true", fontsize=8)

        ax.set_xticks(range(len(b_vals)))
        ax.set_xticklabels([f"{b:.2f}" for b in b_vals], fontsize=7)
        ax.set_yticks(range(len(r_vals)))
        ax.set_yticklabels([f"{r:.2f}" for r in r_vals], fontsize=7)

fig_eff.suptitle(f"Code efficiency (pct_conv_range_phy) for tau_plus_true={tau_p_val:.2f}", fontsize=12)
fig_eff.colorbar(im_eff, ax=axes_eff.ravel().tolist(), shrink=0.8, label="Code efficiency (%)")

#--------------------------------------------------------------------------
# Histograms of tau_plus for different days values, for a fixed tau_plus_true, tau_minus_true, R_true, B_day_true
#--------------------------------------------------------------------------
merged_path = p.OUTPUT_PAR_MATRIX_DIR / "log" / "merged_fit_results.pkl"
print(f"Reading merged results: {merged_path}")
df_all = pd.read_pickle(merged_path)

param = "tau_plus"           # Can be changed to "tau_minus" or "R"
true_col = f"{param}_true"
true_val = np.sort(df_all[true_col].unique())[0]

mask = (df_all[true_col] == true_val) & (df_all["conv_phy"] == True)

# Optional: uncomment to isolate a single (tau_minus_true, R_true, B_day_true) combination
#mask &= (
#     (df_all["tau_minus_true"] == np.sort(df_all["tau_minus_true"].unique())[0])
#     & (df_all["R_true"] == np.sort(df_all["R_true"].unique())[0])
#     & (df_all["B_day_true"] == np.sort(df_all["B_day_true"].unique())[0])
# )

sub = df_all.loc[mask, ["days", param]]
days_vals = np.sort(sub["days"].unique())

lo, hi = np.percentile(sub[param].to_numpy(), [0.5, 99.5])
bins = np.linspace(lo, hi, 80)

fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(days_vals)))

for d_val, col in zip(days_vals, colors):
    vals = sub.loc[sub["days"] == d_val, param].to_numpy()
    mean_v = np.mean(vals)
    std_v = np.std(vals, ddof=1)
    lbl = f"days={d_val} (mean={mean_v:.2f}, std={std_v:.2f}, N={len(vals)})"
    ax.hist(vals, bins=bins, density=True, alpha=0.25, color=col)
    ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.8, color=col, label=lbl)

ax.axvline(true_val, color="red", linestyle="--", linewidth=1.8, label=f"True {param} = {true_val:.2f}")
ax.set_xlabel(param)
ax.set_ylabel("Probability density")
ax.set_title(f"Distribution of {param} vs days ({true_col} = {true_val:.2f}, conv_phy=True)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import Parameters as p

# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------
SAVE_PLOTS = True
SHOW_PLOTS = False  # Set True only if you want interactive windows for every figure
DAYS_FOR_ERRORBAR = 12
PHY_PARAMS = ["tau_plus", "tau_minus", "R"]

# For each physical parameter, define how to map the remaining 3 true parameters:
# col_param: columns of subplots | row_inner: Y-axis in heatmap / curves in errorbar | col_inner: X-axis
PLOT_CONFIG = {
    "tau_plus": {
        "col_param": "tau_minus_true",
        "row_inner": "R_true",
        "col_inner": "B_day_true",
        "bias_fmt": ".2f",
        "hist_fmt": ".2f",
    },
    "tau_minus": {
        "col_param": "tau_plus_true",
        "row_inner": "R_true",
        "col_inner": "B_day_true",
        "bias_fmt": ".2f",
        "hist_fmt": ".2f",
    },
    "R": {
        "col_param": "tau_plus_true",
        "row_inner": "tau_minus_true",
        "col_inner": "B_day_true",
        "bias_fmt": ".4f",
        "hist_fmt": ".3f",
    },
}

OUT_DIR = p.OUTPUT_PAR_MATRIX_DIR / "final_plots"


def finalize_fig(fig, save_path=None):
    if SAVE_PLOTS and save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


# ----------------------------------------------------------
# 1. Histograms vs days (ALL true values in ONE canvas per parameter)
# ----------------------------------------------------------

def plot_histograms_all_true_vals(df_all, param, save_dir, fixed_other=None, tag="all"):
    true_col = f"{param}_true"
    true_vals = np.sort(df_all[true_col].unique())
    days_vals = np.sort(df_all["days"].unique())
    hfmt = PLOT_CONFIG[param]["hist_fmt"]

    # Base filter: physical convergence + optional fixed values for the other true parameters
    base_mask = (df_all["conv_phy"] == True).to_numpy(dtype=bool, copy=True)
    fixed_desc = []
    if fixed_other:
        for col, val in fixed_other.items():
            if col == true_col:
                continue
            base_mask &= np.isclose(df_all[col].to_numpy(dtype=float), val, rtol=1e-5, atol=1e-6)
            fixed_desc.append(f"{col}={val:.2f}")

    ncols = 3 if len(true_vals) > 4 else 2
    nrows = math.ceil(len(true_vals) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(days_vals)))

    for ax, t_val in zip(axes, true_vals):
        mask = base_mask & (df_all[true_col].to_numpy() == t_val)
        sub = df_all.loc[mask, ["days", param]]

        vals_all = sub[param].to_numpy()
        lo, hi = vals_all.min(), vals_all.max()
        bins = np.linspace(lo, hi, 100 if not fixed_other else 40)

        for d_val, col in zip(days_vals, colors):
            vals = sub.loc[sub["days"] == d_val, param].to_numpy()
            lbl = f"days={d_val} (mu={np.mean(vals):{hfmt}}, std={np.std(vals, ddof=1):{hfmt}}, N={len(vals)})"
            ax.hist(vals, bins=bins, density=False, alpha=0.22, color=col)
            ax.hist(vals, bins=bins, density=False, histtype="step", linewidth=1.6, color=col, label=lbl)

        ax.axvline(t_val, color="red", linestyle="--", linewidth=1.6, label=f"True={t_val:{hfmt}}")
        ax.set_title(f"{true_col} = {t_val:{hfmt}}")
        ax.set_xlabel(param)
        ax.set_ylabel("Probability density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for ax in axes[len(true_vals):]:
        ax.set_visible(False)

    subtitle = ", ".join(fixed_desc) if fixed_desc else "all combinations"
    fig.suptitle(f"Distribution of {param} vs days ({subtitle}, conv_phy=True)", fontsize=13)
    fig.tight_layout()
    finalize_fig(fig, save_dir / f"hist_{param}_vs_days_{tag}.png")


# ----------------------------------------------------------
# 2. Bias errorbar plot (fixed days)
# ----------------------------------------------------------


def plot_bias_errorbar(df, param, days_val, save_dir):
    true_col = f"{param}_true"
    mean_col = f"mean_{param}"
    err_col = f"mean_err_{param}"
    cfg = PLOT_CONFIG[param]

    filtered_days = df[df["days"] == days_val]
    true_vals = np.sort(filtered_days[true_col].unique())
    col_vals = np.sort(filtered_days[cfg["col_param"]].unique())
    curve_vals = np.sort(filtered_days[cfg["row_inner"]].unique())

    fig, axes = plt.subplots(len(true_vals),len(col_vals),figsize=(3.4 * len(col_vals), 2.7 * len(true_vals)),sharex=True,sharey=True,)

    for i, t_val in enumerate(true_vals):
        sub_t = filtered_days[filtered_days[true_col] == t_val]
        for j, c_val in enumerate(col_vals):
            ax = axes[i, j]
            sub_c = sub_t[sub_t[cfg["col_param"]] == c_val]
            for r_val in curve_vals:
                sub = sub_c[sub_c[cfg["row_inner"]] == r_val].sort_values(cfg["col_inner"])
                y_diff = sub[mean_col] - sub[true_col]
                y_err = sub[err_col] / np.sqrt(sub["n_fit_ok"])
                ax.errorbar(sub[cfg["col_inner"]], y_diff, yerr=y_err,marker="o", markersize=4, capsize=2.5, label=f"{r_val:.2f}",)
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
            ax.grid(True, alpha=0.3)

            if i == 0:
                ax.set_title(f"{cfg['col_param']} = {c_val:.2f}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{true_col}={t_val:.2f}\nBias", fontsize=8)
            if i == len(true_vals) - 1:
                ax.set_xlabel(cfg["col_inner"], fontsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title=cfg["row_inner"], loc="center right", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Bias on {param} ({mean_col} - {true_col}, days={days_val})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 0.93, 0.96])
    finalize_fig(fig, save_dir / f"bias_errbar_{param}_all_days{days_val}.png")


# ----------------------------------------------------------
# 3. Bias heatmap grid (days x col_param, inner: row_inner x col_inner)
# ----------------------------------------------------------
def plot_bias_heatmaps(df, param, save_dir):
    true_col = f"{param}_true"
    mean_col = f"mean_{param}"
    cfg = PLOT_CONFIG[param]
    bfmt = cfg["bias_fmt"]

    for t_val in np.sort(df[true_col].unique()):
        sub = df[df[true_col] == t_val].copy()
        sub["bias"] = sub[mean_col] - sub[true_col]

        days_vals = np.sort(sub["days"].unique())
        col_vals = np.sort(sub[cfg["col_param"]].unique())
        row_in_vals = np.sort(sub[cfg["row_inner"]].unique())
        col_in_vals = np.sort(sub[cfg["col_inner"]].unique())

        vmax = np.max(np.abs(sub["bias"]))

        fig, axes = plt.subplots(len(days_vals), len(col_vals),figsize=(3.2 * len(col_vals), 2.8 * len(days_vals)),sharex=True, sharey=True,)

        for i, d_val in enumerate(days_vals):
            for j, c_val in enumerate(col_vals):
                ax = axes[i, j]
                cell = sub[(sub["days"] == d_val) & (sub[cfg["col_param"]] == c_val)]
                piv = cell.pivot(index=cfg["row_inner"], columns=cfg["col_inner"], values="bias")
                piv = piv.reindex(index=row_in_vals, columns=col_in_vals)

                im = ax.imshow(piv.values, cmap="coolwarm", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")

                for r_idx in range(len(row_in_vals)):
                    for c_idx in range(len(col_in_vals)):
                        val = piv.values[r_idx, c_idx]
                        ax.text(c_idx, r_idx, f"{val:{bfmt}}", ha="center", va="center", fontsize=6.5, color="black")

                if i == 0:
                    ax.set_title(f"{cfg['col_param']}={c_val:.2f}", fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"days={d_val}\n{cfg['row_inner']}", fontsize=8)
                if i == len(days_vals) - 1:
                    ax.set_xlabel(cfg["col_inner"], fontsize=8)

                ax.set_xticks(range(len(col_in_vals)))
                ax.set_xticklabels([f"{x:.2f}" for x in col_in_vals], fontsize=7)
                ax.set_yticks(range(len(row_in_vals)))
                ax.set_yticklabels([f"{y:.2f}" for y in row_in_vals], fontsize=7)

        fig.suptitle(f"Bias ({mean_col} - {true_col}) for {true_col}={t_val:.2f}", fontsize=12)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=f"{mean_col} - {true_col}")
        finalize_fig(fig, save_dir / f"heatmap_bias_{param}_{t_val:.2f}.png")


# ----------------------------------------------------------
# 4. Code efficiency heatmap grid (global, loop once over tau_plus_true)
# ----------------------------------------------------------

def plot_code_efficiency_heatmaps(df, save_dir):
    vmin_eff = df["pct_conv_range_phy"].min()
    vmax_eff = 100.0
    text_thresh = vmin_eff + 0.45 * (vmax_eff - vmin_eff)

    for tp_val in np.sort(df["tau_plus_true"].unique()):
        sub = df[df["tau_plus_true"] == tp_val]
        days_vals = np.sort(sub["days"].unique())
        tm_vals = np.sort(sub["tau_minus_true"].unique())
        r_vals = np.sort(sub["R_true"].unique())
        b_vals = np.sort(sub["B_day_true"].unique())

        fig, axes = plt.subplots(len(days_vals), len(tm_vals),figsize=(3.2 * len(tm_vals), 2.8 * len(days_vals)),sharex=True, sharey=True,)

        for i, d_val in enumerate(days_vals):
            for j, tm_val in enumerate(tm_vals):
                ax = axes[i, j]
                cell = sub[(sub["days"] == d_val) & (sub["tau_minus_true"] == tm_val)]
                piv = cell.pivot(index="R_true", columns="B_day_true", values="pct_conv_range_phy")
                piv = piv.reindex(index=r_vals, columns=b_vals)

                im = ax.imshow(piv.values, cmap="plasma", vmin=vmin_eff, vmax=vmax_eff, origin="lower", aspect="auto")

                for r_idx in range(len(r_vals)):
                    for b_idx in range(len(b_vals)):
                        val = piv.values[r_idx, b_idx]
                        txt_color = "white" if val < text_thresh else "black"
                        ax.text(b_idx, r_idx, f"{val:.1f}%", ha="center", va="center", fontsize=7, color=txt_color)

                if i == 0:
                    ax.set_title(f"tau_minus={tm_val:.2f}", fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"days={d_val}\nR_true", fontsize=8)
                if i == len(days_vals) - 1:
                    ax.set_xlabel("B_day_true", fontsize=8)

                ax.set_xticks(range(len(b_vals)))
                ax.set_xticklabels([f"{b:.2f}" for b in b_vals], fontsize=7)
                ax.set_yticks(range(len(r_vals)))
                ax.set_yticklabels([f"{r:.2f}" for r in r_vals], fontsize=7)

        fig.suptitle(f"Code efficiency (pct_conv_range_phy) for tau_plus_true={tp_val:.2f}", fontsize=12)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Code efficiency (%)")
        finalize_fig(fig, save_dir / f"heatmap_code_eff_tau_plus_{tp_val:.2f}.png")


# ----------------------------------------------------------
# 5. Pull mu and pull sigma heatmap grids (fixed scale)
# ----------------------------------------------------------
def plot_pull_heatmaps(df, param, save_dir, kind="mu"):
    """Plot pull_mu (centered at 0) or pull_sigma (centered at 1) heatmaps with fixed scale."""
    true_col = f"{param}_true"
    val_col = f"pull_{kind}_{param}"
    cfg = PLOT_CONFIG[param]

    if kind == "mu":
        vmin, vmax = -0.30, 0.30
        label = f"pull_mu_{param} (ideal = 0)"
    elif kind == "sigma":
        vmin, vmax = 0.70, 1.30
        label = f"pull_sigma_{param} (ideal = 1)"
    else:
        raise ValueError("kind must be 'mu' or 'sigma'")

    for t_val in np.sort(df[true_col].unique()):
        sub = df[df[true_col] == t_val]

        days_vals = np.sort(sub["days"].unique())
        col_vals = np.sort(sub[cfg["col_param"]].unique())
        row_in_vals = np.sort(sub[cfg["row_inner"]].unique())
        col_in_vals = np.sort(sub[cfg["col_inner"]].unique())

        fig, axes = plt.subplots(len(days_vals), len(col_vals),figsize=(3.2 * len(col_vals), 2.8 * len(days_vals)), sharex=True, sharey=True,)

        for i, d_val in enumerate(days_vals):
            for j, c_val in enumerate(col_vals):
                ax = axes[i, j]
                cell = sub[(sub["days"] == d_val) & (sub[cfg["col_param"]] == c_val)]
                piv = cell.pivot(index=cfg["row_inner"], columns=cfg["col_inner"], values=val_col)
                piv = piv.reindex(index=row_in_vals, columns=col_in_vals)

                im = ax.imshow(piv.values, cmap="coolwarm", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")

                for r_idx in range(len(row_in_vals)):
                    for c_idx in range(len(col_in_vals)):
                        val = piv.values[r_idx, c_idx]
                        ax.text(c_idx, r_idx, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")

                if i == 0:
                    ax.set_title(f"{cfg['col_param']}={c_val:.2f}", fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"days={d_val}\n{cfg['row_inner']}", fontsize=8)
                if i == len(days_vals) - 1:
                    ax.set_xlabel(cfg["col_inner"], fontsize=8)

                ax.set_xticks(range(len(col_in_vals)))
                ax.set_xticklabels([f"{x:.2f}" for x in col_in_vals], fontsize=7)
                ax.set_yticks(range(len(row_in_vals)))
                ax.set_yticklabels([f"{y:.2f}" for y in row_in_vals], fontsize=7)

        fig.suptitle(f"Pull {kind} of {param} for {true_col}={t_val:.2f}", fontsize=12)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=label)
        finalize_fig(fig, save_dir / f"heatmap_pull_{kind}_{param}_{t_val:.2f}.png")


# ----------------------------------------------------------
# Main execution
# ----------------------------------------------------------

if __name__ == "__main__":
    summary_csv = p.OUTPUT_PAR_MATRIX_DIR / "log" / "par_matrix_summary.csv"
    merged_pkl = p.OUTPUT_PAR_MATRIX_DIR / "log" / "merged_fit_results.pkl"

    print(f"Reading summary CSV: {summary_csv}")
    df_summary = pd.read_csv(summary_csv, index_col=0)

    print(f"Reading merged pickle: {merged_pkl}")
    df_merged = pd.read_pickle(merged_pkl)

    plot_code_efficiency_heatmaps(df_summary, OUT_DIR / "code_efficiency")

    nominal_fixed = {
        "tau_plus_true": p.TAU_PLUS,
        "tau_minus_true": p.TAU_MINUS,
        "R_true": p.R,
        "B_day_true": p.B_DAY,
    }

    for param in PHY_PARAMS:
        param_dir = OUT_DIR / param
        print(f"Generating plots for parameter: {param}")
        plot_histograms_all_true_vals(df_merged, param, param_dir)
        plot_histograms_all_true_vals(df_merged, param, param_dir, fixed_other=nominal_fixed, tag="nominal")
        plot_bias_errorbar(df_summary, param, DAYS_FOR_ERRORBAR, param_dir)
        plot_bias_heatmaps(df_summary, param, param_dir)
        plot_pull_heatmaps(df_summary, param, param_dir / "pull_mu", kind="mu")
        plot_pull_heatmaps(df_summary, param, param_dir / "pull_sigma", kind="sigma")

    print("All plots generated successfully.")