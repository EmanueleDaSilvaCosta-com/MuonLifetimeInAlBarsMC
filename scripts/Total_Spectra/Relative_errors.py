import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import Total_spectra_func as tS
import Parameters as p

BASE_PARAMS = {
    "tau_plus": p.TAU_PLUS,     # 2200 / cal[0]
    "tau_minus": p.TAU_MINUS,   # 900 / cal[0]
    "R": p.R,                   # 1.3
    "days": p.DAYS,             # 14
}

SCANS = {
    "days": {
        "points": np.arange(7, 18, 2),
        "dense": np.linspace(7, 17, 50),
        "title": "Relative Errors vs Days",
        "xlabel": "Days",
        "fmt": "%.0f",
    },
    "tau_plus": {
        "points": np.arange(1900, 2301, 100) / p.cal[0],
        "dense": np.linspace(1900, 2300, 50) / p.cal[0],
        "title": "Relative Errors vs Tau Plus",
        "xlabel": r"$\tau_+$ [ch]",
        "fmt": "%.0f",
    },
    "tau_minus": {
        "points": np.arange(700, 1301, 100) / p.cal[0],
        "dense": np.linspace(700, 1300, 50) / p.cal[0],
        "title": "Relative Errors vs Tau Minus",
        "xlabel": r"$\tau_-$ [ch]",
        "fmt": "%.0f",
    },
    "R": {
        "points": np.linspace(1.3, 1.9, 7),
        "dense": np.linspace(1.3, 1.9, 50),
        "title": "Relative Errors vs R",
        "xlabel": r"$R$",
        "fmt": "%.1f",
    },
}

PLOT_SPECS = (
    ("tau_plus", r"Relative Error (%) $\tau_+$", "blue"),
    ("tau_minus", r"Relative Error (%) $\tau_-$", "orange"),
    ("R", r"Relative Error (%) $R$", "green"),
    ("A_plus", r"Relative Error (%) $A_+$", "red"),
    ("A_minus", r"Relative Error (%) $A_-$", "purple"),
    ("B", r"Relative Error (%) $B$", "brown"),
)


def compute_fisher_point(tau_plus, tau_minus, R, days):
    ntot = p.NTOT_DAY * days
    B = p.B_DAY * days
    A_plus, A_minus = p.A_Values(ntot, p.NO_CHANNELS, tau_plus, tau_minus, B, R)
    rel_err = tS.fisher_relative_errors(A_plus, tau_plus, A_minus, tau_minus, B, n_channels=p.NO_CHANNELS, ch_min=p.ch_min,)
    return A_plus, A_minus, B, rel_err


def print_row_summary(row, days, tau_plus, tau_minus, R, A_plus, A_minus, B, rel_err):
    print(
        "=" * 100,
        f"{row}: Days={days:g} | tau_plus={tau_plus:.2f} | tau_minus={tau_minus:.2f} | "
        f"R={R:.2f} | A_plus={A_plus:.2f} | A_minus={A_minus:.2f} | B={B:.2f}",
        "=" * 100,
        "Relative errors:",
        "-" * 66,
        f"{'tau_plus':>10} {'tau_minus':>11} {'R':>10} {'A_plus':>10} {'A_minus':>10} {'B':>10}",
        "-" * 66,
        f"{100*rel_err['tau_plus']:>9.2f}% {100*rel_err['tau_minus']:>10.2f}% "
        f"{100*rel_err['R']:>9.2f}% {100*rel_err['A_plus']:>9.2f}% "
        f"{100*rel_err['A_minus']:>9.2f}% {100*rel_err['B']:>9.2f}%",
        "-" * 66 + "\n",
        sep="\n",
    )


def legend_fixed_params(varying_name):
    lines = []
    if varying_name != "days":
        days = BASE_PARAMS["days"]
        lines.append(rf"$\mathrm{{Days}} = {days:g}$")
        lines.append(rf"$N_{{\mathrm{{tot}}}} = {int(round(p.NTOT_DAY * days))}$")
        lines.append(rf"$B = {p.B_DAY * days:.2f}$")
    if varying_name != "tau_plus":
        tp = BASE_PARAMS["tau_plus"]
        lines.append(rf"$\tau_+ = {tp:.2f}\ \mathrm{{ch}}\ ({tp * p.cal[0]:.0f}\ \mathrm{{ns}})$")
    if varying_name != "tau_minus":
        tm = BASE_PARAMS["tau_minus"]
        lines.append(rf"$\tau_- = {tm:.2f}\ \mathrm{{ch}}\ ({tm * p.cal[0]:.0f}\ \mathrm{{ns}})$")
    if varying_name != "R":
        lines.append(rf"$R = {BASE_PARAMS['R']:.2f}$")
    return lines


def main():
    for name, cfg in SCANS.items():
        print(
            f"\n\033[1;36m{'=' * 100}\n"
            f"{f'{name.upper()} ANALYSIS':^100}\n"
            f"{'=' * 100}\033[0m\n"
        )

        x_pts = cfg["points"]
        x_dense = cfg["dense"]

        err_pts = {key: [] for key, _, _ in PLOT_SPECS}
        err_dense = {key: [] for key, _, _ in PLOT_SPECS}

        for idx, val in enumerate(x_pts, start=1):
            par = {**BASE_PARAMS, name: val}
            A_plus, A_minus, B, rel_err = compute_fisher_point(par["tau_plus"], par["tau_minus"], par["R"], par["days"])
            print_row_summary(f"row{idx}", par["days"], par["tau_plus"], par["tau_minus"], par["R"], A_plus, A_minus, B, rel_err,)
            for key in err_pts:
                err_pts[key].append(100.0 * rel_err[key])

        for val in x_dense:
            par = {**BASE_PARAMS, name: val}
            _, _, _, rel_err = compute_fisher_point(par["tau_plus"], par["tau_minus"], par["R"], par["days"])
            for key in err_dense:
                err_dense[key].append(100.0 * rel_err[key])

        fixed_lines = legend_fixed_params(name)
        has_replaced_panel = any(key == name for key, _, _ in PLOT_SPECS) 

        fig, axs = plt.subplots(2, 3, figsize=(11, 8) if not has_replaced_panel else (11, 8),)
        fig.suptitle(cfg["title"], fontsize=15, y=0.98)

        if not has_replaced_panel:
            fig.text(
                0.5, 0.91,
                "Fixed parameters:   " + "   |   ".join(fixed_lines),
                ha="center", va="top",
                fontsize=12,
                bbox=dict(
                    boxstyle="round,pad=0.6",
                    facecolor="#E7ECEC",
                    edgecolor="#000000",
                    linewidth=1.2,
                ),
            )

        for ax, (key, ylabel, color) in zip(axs.flat, PLOT_SPECS):
            if key == name:
                ax.axis("off")
                info_text = "Fixed parameters\n\n" + "\n".join(fixed_lines)
                ax.text(
                    0.5, 0.5, info_text,
                    transform=ax.transAxes,
                    ha="center", va="center",
                    fontsize=11,
                    linespacing=1.8,
                    bbox=dict(
                        boxstyle="round,pad=0.8",
                        facecolor="#E7ECEC",
                        edgecolor="#000000",
                        linewidth=1.2,
                    ),
                )
                continue

            #ax.plot(x_dense, err_dense[key], color=color, linewidth=1.8, alpha=0.85)
            ax.scatter(x_pts, err_pts[key], color=color, s=35, zorder=3)
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(ylabel)
            ax.set_xticks(x_pts)
            ax.xaxis.set_major_formatter(FormatStrFormatter(cfg["fmt"]))
            ax.tick_params(axis="x", labelsize=10)
            ax.grid(alpha=0.25)

        fig.tight_layout(rect=[0, 0, 1, 0.90 if not has_replaced_panel else 0.95])
        fig.savefig(p.OUTPUT_ANALYSIS_DIR / f"relative_errors_{name}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()