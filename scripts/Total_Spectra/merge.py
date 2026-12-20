import numpy as np
import pandas as pd
import Parameters as p
import Total_spectra_func as tS


def merge_all_rows(pull_cut=tS.SIGMA_CUT, k_fisher=tS.K_FISHER, save_path=None,):
    log_dir = p.OUTPUT_PAR_MATRIX_DIR / "log"
    rows_dir = p.OUTPUT_PAR_MATRIX_DIR / "Rows"
    summary_csv = log_dir / "par_matrix_summary.csv"

    if save_path is None:
        save_path = log_dir / "merged_fit_results.pkl"

    print(f"Reading summary: {summary_csv}")
    summary = pd.read_csv(summary_csv)

    keep_cols = [
        "spectrum",
        "fit_ok",
        "A_plus", "err_A_plus", "pull_A_plus",
        "tau_plus", "err_tau_plus", "pull_tau_plus",
        "A_minus", "err_A_minus", "pull_A_minus",
        "tau_minus", "err_tau_minus", "pull_tau_minus",
        "B", "err_B", "pull_B",
        "R", "err_R", "pull_R",
        "chi2_red",
    ]

    chunks = []
    for row in summary.itertuples(index=False):
        row_idx = int(row.row_idx)
        row_file = rows_dir / f"fit_results_row_{row_idx}.csv"
        if not row_file.exists():
            print(f"Warning: missing file {row_file}")
            continue

        df_row = pd.read_csv(row_file, usecols=keep_cols)

        fisher_rel = tS.fisher_relative_errors(row.A_plus_true, row.tau_plus_true, row.A_minus_true, row.tau_minus_true, row.B_true, n_channels=p.NO_CHANNELS, ch_min=p.ch_min,)

        conv_phy = df_row["fit_ok"].fillna(False).to_numpy(dtype=bool, copy=True)
        for name in tS.PHY_PARAMS:
            vals = df_row[name].to_numpy(dtype=float)
            errs = df_row[f"err_{name}"].to_numpy(dtype=float)
            pulls = df_row[f"pull_{name}"].to_numpy(dtype=float)

            valid = np.isfinite(vals) & np.isfinite(errs) & (errs > 0) & np.isfinite(pulls) & (vals != 0)
            rel_err = np.full(len(df_row), np.inf, dtype=float)
            rel_err[valid] = errs[valid] / np.abs(vals[valid])

            conv_phy &= valid & (np.abs(pulls) < pull_cut) & (rel_err < k_fisher * fisher_rel[name])

        df_row["conv_phy"] = conv_phy
        df_row["row_idx"] = row_idx
        df_row["tau_plus_true"] = row.tau_plus_true
        df_row["tau_minus_true"] = row.tau_minus_true
        df_row["R_true"] = row.R_true
        df_row["B_day_true"] = row.B_day_true
        df_row["B_true"] = row.B_true
        df_row["days"] = row.days
        df_row["A_plus_true"] = row.A_plus_true
        df_row["A_minus_true"] = row.A_minus_true
        df_row["n_converged_phys"] = row.n_conv_range_phy
        df_row["pct_converged_phys"] = row.pct_conv_range_phy

        for name in tS.PHY_PARAMS:
            df_row[f"fisher_rel_{name}"] = fisher_rel[name]

        chunks.append(df_row)

    merged = pd.concat(chunks, ignore_index=True)
    merged.to_pickle(save_path)
    print(f"Merged {len(chunks)} combinations ({len(merged)} rows) saved to: {save_path}")
    return merged


if __name__ == "__main__":
    merge_all_rows()