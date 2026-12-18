import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import Parameters as p
import Total_spectra_func as tS
import Gen_spectra
import Analysis

# row = [tau_plus, tau_minus, R, Days]
par_matrix = {
    "row1": [1900 / p.cal[0], 700 / p.cal[0], 1.3, 10],
    "row2": [2100 / p.cal[0], 1000 / p.cal[0], 1.8, 17],
    #"row3": [2300 / p.cal[0], 1300 / p.cal[0], 1.5, 12],
    #"row4": [2000 / p.cal[0], 1600 / p.cal[0], 1.0, 14],
    #"row5": [2200 / p.cal[0], 900 / p.cal[0], 1.3, 14],
}

tau_plus_values =np.arange(2000 / p.cal[0], 2401 / p.cal[0], 100/p.cal[0])
tau_minus_values = np.arange(700 / p.cal[0], 1101 / p.cal[0], 100/p.cal[0])
R_values = np.arange(1.0, 2.1, 0.3)
days_values = np.arange(6, 25, 6)
B_days = np.arange(0.15, 0.46, 0.1)

'''tau_plus_values =np.arange(2100 / p.cal[0], 2201 / p.cal[0], 100/p.cal[0])
tau_minus_values = np.arange(800 / p.cal[0], 901 / p.cal[0], 100/p.cal[0])
R_values = np.arange(1.3, 1.7, 0.3)
days_values = np.arange(11, 18, 6)
B_days = np.arange(0.35, 0.46, 0.1)'''

#print(len(tau_plus_values), len(tau_minus_values), len(R_values), len(days_values), len(B_days))

grid_par = []
for tau_plus in tau_plus_values:
    for tau_minus in tau_minus_values:
        for R in R_values:
            for days in days_values:
                for B in B_days:
                    grid_par.append((tau_plus, tau_minus, R, B, days))
grid_par = np.asarray(grid_par)

#print(grid_par)
#print(len(grid_par))

''' def main(generate=True, run_fit=True, run_analysis=True):
#     for idx, (tau_plus, tau_minus, R, B, days) in enumerate(grid_par):
#         row = f"row_{idx}"
#         data_dir = p.DATA_PAR_MATRIX_DIR / row
#         out_dir = p.OUTPUT_PAR_MATRIX_DIR / row
#         log_dir = p.OUTPUT_PAR_MATRIX_DIR / "log" / row
#         log_dist_dir = log_dir / "Distributions"
#         log_pull_dir = log_dir / "Pull"
#         data_dir.mkdir(parents=True, exist_ok=True)
#         out_dir.mkdir(parents=True, exist_ok=True)
#         log_dir.mkdir(parents=True, exist_ok=True)
#         log_dist_dir.mkdir(parents=True, exist_ok=True)
#         log_pull_dir.mkdir(parents=True, exist_ok=True)
#
#         ntot = p.NTOT_DAY * days
#         B = p.B_DAY * days
#         A_plus, A_minus = p.A_Values(ntot, p.NO_CHANNELS, tau_plus, tau_minus, B, R)
#
#         print("===== RUNNING SIMULATION AND ANALYSIS FOR THE PARAMETER MATRIX =====")
#         sep = "=" * 72
#         print("\n" + sep)
#         print(f"SIMULATION PARAMETERS  |  {row}")
#         print("-" * 72)
#         print(f"{'A_plus':>10} {'tau_plus':>10} {'A_minus':>10} {'tau_minus':>11} {'B':>8} {'R':>8} {'Days':>8}")
#         print("-" * 72)
#         print(f"{A_plus:>10.2f} {tau_plus:>10.2f} {A_minus:>10.2f} {tau_minus:>11.2f} {B:>8.2f} {R:>8.2f} {int(days):>8d}")
#         print(sep)
#
#         if generate and not (data_dir / "GEN_SPECTRA" / "total_spectra.npy").exists():
#             Gen_spectra.main(tau_plus, A_plus, tau_minus, A_minus, B, data_dir)
#
#         if run_fit:
#             total_path = data_dir / "GEN_SPECTRA" / "total_spectra.npy"
#             total_spectra = np.load(total_path)
#             row_cuts = {
#                 "cut_baseline": [7.0 * tau_plus],
#                 "cut_plus": [4.0 * tau_minus],
#                 "cut_minus": [0.0],
#             }
#             tS.fit_spectra(total_spectra, p.ch_min, p.ch_max, cut=None, csv_path=out_dir / "fit_results.csv", corr_path=None, first_plot_path=p.OUTPUT_FIRST_FIT_DIR / "first_fit", title=f"Two exponentials + baseline ({row})", save_first_plot=False)
#
#         if run_analysis:
#             row_true_values = {
#                 "A_plus": A_plus,
#                 "tau_plus": tau_plus,
#                 "A_minus": A_minus,
#                 "tau_minus": tau_minus,
#                 "B": B,
#                 "R": R,
#             }
#             if idx%50 == 0:
#                 save_plot = True
#             else:
#                 save_plot = False
#             Analysis.main(csv_path=out_dir / "fit_results.csv", true_values=row_true_values, out_dir=log_dir, dist_dir=log_dist_dir, pull_dir=log_pull_dir, save_plot=save_plot,)
'''

def _flush_summary(buffer, csv_path):
    if not buffer:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    pd.DataFrame(buffer).to_csv(csv_path, mode="a", header=not file_exists, index=False)
    print(f"Appended {len(buffer)} rows to {csv_path}")
    buffer.clear()


# def main(generate=True, run_fit=True, run_analysis=True, save_every=50, plot_every=200):
def main(generate=True, run_fit=True, run_analysis=True, save_every=10, plot_every=200, n_jobs=4):
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 2)
    log_root = p.OUTPUT_PAR_MATRIX_DIR / "log"
    log_root.mkdir(parents=True, exist_ok=True)
    summary_csv = log_root / "par_matrix_summary.csv"
    summary_buffer = []

    done_rows = set()
    if summary_csv.exists() and summary_csv.stat().st_size > 0:
        existing_df = pd.read_csv(summary_csv, usecols=["row_idx"])
        done_rows = set(existing_df["row_idx"].dropna().astype(int))
        print(f"Resuming: found {len(done_rows)} completed rows in {summary_csv}. Skipping them.")

    try:
        for idx, (tau_plus, tau_minus, R, B_day, days) in enumerate(grid_par):
            if idx in done_rows:
                continue

            row = f"row_{idx}"
            # data_dir = p.DATA_PAR_MATRIX_DIR
            data_dir = Path(tempfile.gettempdir()) / "MuonMC_Par_matrices"
            out_dir = p.OUTPUT_PAR_MATRIX_DIR / "Rows"
            log_dir = log_root / row
            log_dist_dir = log_dir / "Distributions"
            log_pull_dir = log_dir / "Pull"
            data_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            save_plot = (plot_every > 0) and (idx % plot_every == 0)
            if save_plot:
                log_dir.mkdir(parents=True, exist_ok=True)
                log_dist_dir.mkdir(parents=True, exist_ok=True)
                log_pull_dir.mkdir(parents=True, exist_ok=True)

            ntot = p.NTOT_DAY * days
            B = B_day * days
            A_plus, A_minus = p.A_Values(ntot, p.NO_CHANNELS, tau_plus, tau_minus, B, R)

            print("===== RUNNING SIMULATION AND ANALYSIS FOR THE PARAMETER MATRIX =====")
            sep = "=" * 72
            print("\n" + sep)
            print(f"SIMULATION PARAMETERS  |  {row}")
            print("-" * 72)
            print(f"{'A_plus':>10} {'tau_plus':>10} {'A_minus':>10} {'tau_minus':>11} {'B':>8} {'R':>8} {'Days':>8}")
            print("-" * 72)
            print(f"{A_plus:>10.2f} {tau_plus:>10.2f} {A_minus:>10.2f} {tau_minus:>11.2f} {B:>8.2f} {R:>8.2f} {int(days):>8d}")
            print(sep)

            if generate: #and not (data_dir / "GEN_SPECTRA" / "total_spectra.npy").exists():
                Gen_spectra.main(tau_plus, A_plus, tau_minus, A_minus, B, data_dir)

            if run_fit:
                total_path = data_dir / "GEN_SPECTRA" / "total_spectra.npy"
                total_spectra = np.load(total_path)
                try:
                    tS.fit_spectra(
                        total_spectra,
                        p.ch_min,
                        p.ch_max,
                        cut=None,
                        csv_path=out_dir / f"fit_results_{row}.csv",
                        corr_path=None,
                        first_plot_path=p.OUTPUT_FIRST_FIT_DIR / "first_fit",
                        title=f"Two exponentials + baseline ({row})",
                        save_first_plot=False,
                        n_jobs=n_jobs,
                    )
                except BrokenProcessPool:
                    print(f"Warning: BrokenProcessPool on {row}. Retrying with n_jobs=1...")
                    tS.fit_spectra(
                        total_spectra,
                        p.ch_min,
                        p.ch_max,
                        cut=None,
                        csv_path=out_dir / f"fit_results_{row}.csv",
                        corr_path=None,
                        first_plot_path=p.OUTPUT_FIRST_FIT_DIR / "first_fit",
                        title=f"Two exponentials + baseline ({row})",
                        save_first_plot=False,
                        n_jobs=1,
                    )

            if run_analysis:
                row_true_values = {
                    "A_plus": A_plus,
                    "tau_plus": tau_plus,
                    "A_minus": A_minus,
                    "tau_minus": tau_minus,
                    "B": B,
                    "R": R,
                }
                analysis_summary = Analysis.main(
                    csv_path=out_dir / f"fit_results_{row}.csv",
                    true_values=row_true_values,
                    out_dir=log_dir,
                    dist_dir=log_dist_dir,
                    pull_dir=log_pull_dir,
                    save_plot=save_plot,
                )

                summary_buffer.append({
                    "row_idx": idx,
                    "row": row,
                    "tau_plus_true": tau_plus,
                    "tau_minus_true": tau_minus,
                    "R_true": R,
                    "B_day_true": B_day,
                    "B_true": B,
                    "days": int(days),
                    "A_plus_true": A_plus,
                    "A_minus_true": A_minus,
                    **analysis_summary,
                })

                if len(summary_buffer) >= save_every:
                    _flush_summary(summary_buffer, summary_csv)
    finally:
        _flush_summary(summary_buffer, summary_csv)



if __name__ == "__main__":
    main()
