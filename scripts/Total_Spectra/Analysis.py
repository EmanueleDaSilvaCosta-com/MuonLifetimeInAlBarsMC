import sys
from pathlib import Path
import numpy as np
import pandas as pd
import Total_spectra_func as tS
import Parameters as p


# def main(csv_path=p.CSV_FIT_RESULTS, true_values=p.true_values, out_dir=p.OUTPUT_ANALYSIS_DIR, dist_dir=p.OUTPUT_DISTRIBUTIONS_DIR, pull_dir=p.OUTPUT_PULL_DIR, pull_cut=3.0, save_plot=False):
#     csv_path = Path(csv_path)
#     out_dir = Path(out_dir)
#     dist_dir = Path(dist_dir)
#     pull_dir = Path(pull_dir)
#
#     for directory in (out_dir, dist_dir, pull_dir):
#         directory.mkdir(parents=True, exist_ok=True)
#
#     print(f"\n===== RUNNING ANALYSIS ON '{csv_path.name}' =====")
#     if not csv_path.exists():
#         sys.exit(f"Error: CSV file '{csv_path}' not found. Please run the fit first.")
#
#     df_results = pd.read_csv(csv_path)
#     tS.print_fit_summary(df_results, true_values, p.parameter_names, n_channels=p.NO_CHANNELS, ch_min=p.ch_min,)
#
#     print("Plotting distribution and pull plots...")
#     pull_stats = {}
#     for name in p.parameter_names:
#         tS.plot_distributions(df_results[name], df_results[f"err_{name}"], true_values[name], dist_dir, save=save_plot, name=f"{name}_distribution",)
#         pull_values, _, _, mu, err_mu, sigma, err_sigma = tS.pull(df_results[name], df_results[f"err_{name}"], true_values[name], pull_dir, save=save_plot, name=f"{name}_pull",)
#         df_results[f"pull_{name}"] = pull_values
#         pull_stats[name] = (mu, err_mu, sigma, err_sigma)
#     tS.print_pull_summary(pull_stats, df_results, true_values)
#     tS.plot_pull_summary(pull_stats, true_values, out_dir, save=save_plot)
#     df_results.to_csv(csv_path, index=False)
#     print("Distribution and pull plots saved!")
#
#     print("\nPlotting reduced chi-square...")
#     ndof = (p.NO_CHANNELS - p.ch_min) - 5
#     tS.plot_chi2_red(df_results["chi2_red"], ndof, out_dir, name="fit_analysis", show=False, save=save_plot,)
#     print("Reduced chi-square plots saved!\n")
#
#     n_converged, pct_converged = tS.convergence_rate(df_results, true_values, p.NO_SPECTRA, pull_cut=pull_cut)
#
#     print("\nFit analysis complete!\n")
#
#     return n_converged, pct_converged


def main(csv_path=p.CSV_FIT_RESULTS, true_values=p.true_values, out_dir=p.OUTPUT_ANALYSIS_DIR, dist_dir=p.OUTPUT_DISTRIBUTIONS_DIR, pull_dir=p.OUTPUT_PULL_DIR, pull_cut=3.0, save_plot=False):
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    dist_dir = Path(dist_dir)
    pull_dir = Path(pull_dir)

    if save_plot:
        for directory in (out_dir, dist_dir, pull_dir):
            directory.mkdir(parents=True, exist_ok=True)

    print(f"\n===== RUNNING ANALYSIS ON '{csv_path.name}' =====")
    if not csv_path.exists():
        sys.exit(f"Error: CSV file '{csv_path}' not found. Please run the fit first.")

    df_results = pd.read_csv(csv_path)
    tS.print_fit_summary(df_results, true_values, p.parameter_names, n_channels=p.NO_CHANNELS, ch_min=p.ch_min)

    print("Computing pull statistics" + (" and saving plots..." if save_plot else " (skipping plots)..."))
    pull_stats = {}
    for name in p.parameter_names:
        if save_plot:
            tS.plot_distributions(df_results[name], df_results[f"err_{name}"], true_values[name], dist_dir, save=save_plot, name=f"{name}_distribution")
        pull_values, _, _, mu, err_mu, sigma, err_sigma = tS.pull(df_results[name], df_results[f"err_{name}"], true_values[name], pull_dir, save=save_plot, name=f"{name}_pull")
        df_results[f"pull_{name}"] = pull_values
        pull_stats[name] = (mu, err_mu, sigma, err_sigma)

    tS.print_pull_summary(pull_stats, df_results, true_values)
    if save_plot:
        tS.plot_pull_summary(pull_stats, true_values, out_dir, save=save_plot)
    df_results.to_csv(csv_path, index=False)

    if save_plot:
        print("\nPlotting reduced chi-square...")
        ndof = (p.NO_CHANNELS - p.ch_min) - 5
        tS.plot_chi2_red(df_results["chi2_red"], ndof, out_dir, name="fit_analysis", show=False, save=save_plot)
        print("Plots saved!\n")

    conv_stats = tS.convergence_rate(
        df_results,
        true_values,
        n_total=p.NO_SPECTRA,
        pull_cut=pull_cut,
        n_channels=p.NO_CHANNELS,
        ch_min=p.ch_min,
    )

    ok = df_results[df_results["fit_ok"] == True] if "fit_ok" in df_results else df_results
    summary_row = dict(conv_stats)
    for name in p.parameter_names:
        vals = ok[name].to_numpy(dtype=float)
        errs = ok[f"err_{name}"].to_numpy(dtype=float)
        valid_vals = vals[np.isfinite(vals)]
        valid_errs = errs[np.isfinite(errs)]

        mu, err_mu, sigma, err_sigma = pull_stats[name]
        summary_row[f"mean_{name}"] = float(np.mean(valid_vals)) if valid_vals.size > 0 else np.nan
        summary_row[f"mean_err_{name}"] = float(np.mean(valid_errs)) if valid_errs.size > 0 else np.nan
        summary_row[f"pull_mu_{name}"] = mu
        summary_row[f"pull_err_mu_{name}"] = err_mu
        summary_row[f"pull_sigma_{name}"] = sigma
        summary_row[f"pull_err_sigma_{name}"] = err_sigma
        summary_row[f"chi2_red_{name}"] = float(np.mean(ok["chi2_red"])) if "chi2_red" in ok else np.nan

    print("\nFit analysis complete!\n")

    return summary_row

if __name__ == "__main__": main() 