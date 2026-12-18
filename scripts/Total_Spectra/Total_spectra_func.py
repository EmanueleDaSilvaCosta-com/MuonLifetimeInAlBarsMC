from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2, norm


# ------ MODELS & JACOBIANS ------

def gaussian(x, A, mu, sigma):
    return A * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def exponential(x, A, tau):
    return A * np.exp(-x / tau)


def _exponential_jac(x, A, tau):
    e = np.exp(-x / tau)
    return np.column_stack((e, A * (x / (tau * tau)) * e))


def exponential_w_Baseline(x, A, tau, B):
    return A * np.exp(-x / tau) + B


def _exponential_w_Baseline_jac(x, A, tau, B):
    e = np.exp(-x / tau)
    return np.column_stack((e, A * (x / (tau * tau)) * e, np.ones_like(x)))


def double_exponential(x, A_plus, tau_plus, A_minus, tau_minus, B):
    return A_plus * np.exp(-x / tau_plus) + A_minus * np.exp(-x / tau_minus) + B


def _double_exponential_jac(x, A_plus, tau_plus, A_minus, tau_minus, B):
    ep = np.exp(-x / tau_plus)
    em = np.exp(-x / tau_minus)
    return np.column_stack((
        ep,
        A_plus * (x / (tau_plus * tau_plus)) * ep,
        em,
        A_minus * (x / (tau_minus * tau_minus)) * em,
        np.ones_like(x),
    ))


# ------ HELPERS ------

def _estimate_single_expo(x_roi, y_roi, B0):
    y_exp = y_roi - B0
    valid = y_exp > 0
    if np.count_nonzero(valid) < 2:
        raise ValueError("Not enough positive bins for initial single-exponential estimate.")
    slope, intercept = np.polyfit(x_roi[valid], np.log(y_exp[valid]), 1)
    tau_init = -1.0 / slope if slope < 0 else 0.1 * (x_roi[-1] - x_roi[0])
    A_init = np.exp(intercept) if slope < 0 else max(float(np.max(y_exp)), 1.0)

    popt, _ = curve_fit(exponential_w_Baseline, x_roi, y_roi, p0=[A_init, max(tau_init, 1.0), B0], sigma=np.sqrt(np.maximum(y_roi, 1.0)), absolute_sigma=True, bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]), jac=_exponential_w_Baseline_jac, maxfev=10000,)
    return popt


def _make_empty_row(spec_idx, cut_b, cut_p, cut_m, error_msg=""):
    return {
        "spectrum": spec_idx,
        "cut_baseline": cut_b,
        "cut_plus": cut_p,
        "cut_minus": cut_m,
        "fit_ok": False,
        "error_msg": error_msg,
        "A_plus": np.nan, "err_A_plus": np.nan,
        "tau_plus": np.nan, "err_tau_plus": np.nan,
        "A_minus": np.nan, "err_A_minus": np.nan,
        "tau_minus": np.nan, "err_tau_minus": np.nan,
        "B": np.nan, "err_B": np.nan,
        "R": np.nan, "err_R": np.nan,
        "chi2_red": np.nan,
        "p0_A_plus": np.nan, "p0_tau_plus": np.nan,
        "p0_A_minus": np.nan, "p0_tau_minus": np.nan,
        "p0_B": np.nan,
    }


def _finalize_figure(fig, filepath=None, show=False, save=True, dpi=300, tight_layout_rect=None):
    if not fig.get_constrained_layout():
        fig.tight_layout(rect=tight_layout_rect)
    if save and filepath is not None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filepath, dpi=dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)


def _closest_cut(series, target):
    unique_vals = np.asarray(series.unique(), dtype=float)
    return float(unique_vals[np.argmin(np.abs(unique_vals - target))])

# ------ FIT ------

def _fit_Baseline(x_roi, y_roi, ch_min, cut_B=None):
    if cut_B is not None:
        baseline_start = max(ch_min, cut_B)
        tail = y_roi[x_roi >= baseline_start]
    else:
        tail = y_roi[int(0.9 * len(y_roi)):]

    if tail.size == 0:
        tail = y_roi[int(0.9 * len(y_roi)):]
    return max(float(np.mean(tail)), 1e-6)


def _fit_Expo_plus_Baseline(x_roi, y_roi, B0, cut_plus):
    expo_baseline_start = cut_plus
    mask = x_roi >= expo_baseline_start
    x_cut = x_roi[mask]
    y_cut = y_roi[mask]

    y_exp = y_cut - B0
    valid = (y_exp > 0) & (x_cut > expo_baseline_start)
    if np.count_nonzero(valid) < 2:
        raise ValueError("Not enough positive bins for expo_plus fit.")

    slope, intercept = np.polyfit(x_cut[valid], np.log(y_exp[valid]), 1)
    if slope >= 0:
        raise ValueError("The selected range does not have a decreasing exponential slope.")

    popt_in = [np.exp(intercept), -1.0 / slope, B0]
    sigma_in = np.sqrt(np.maximum(y_cut, 1.0))
    bounds = ([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf])

    popt, pcov = curve_fit(exponential_w_Baseline, x_cut, y_cut, p0=popt_in, sigma=sigma_in, absolute_sigma=True, bounds=bounds, jac=_exponential_w_Baseline_jac, maxfev=10000,)
    for _ in range(3):
        sigma = np.sqrt(np.maximum(exponential_w_Baseline(x_cut, *popt), 1.0))
        popt, pcov = curve_fit(exponential_w_Baseline, x_cut, y_cut, p0=popt, sigma=sigma, absolute_sigma=True, bounds=bounds, jac=_exponential_w_Baseline_jac, maxfev=10000,)

    return popt, pcov


def _p0_Expo_minus(x_roi, y_roi, popt_plus, cut_minus):
    A_plus_0, tau_plus_0, B_0 = popt_plus

    expo_minus_start = cut_minus
    mask = x_roi >= expo_minus_start
    x_cut = x_roi[mask]
    y_cut = y_roi[mask]

    y_exp = y_cut - exponential_w_Baseline(x_cut, A_plus_0, tau_plus_0, B_0)
    valid = (y_exp > 0) & (x_cut > expo_minus_start) & (x_cut < tau_plus_0 * 10.0)
    if np.count_nonzero(valid) < 2:
        raise ValueError("The selected range contains fewer than two positive bins.")

    slope, intercept = np.polyfit(x_cut[valid], np.log(y_exp[valid]), 1)
    if slope >= 0:
        raise ValueError("The selected range does not have a decreasing exponential slope.")

    #popt_in = [np.exp(intercept), -1.0 / slope]
    #sigma_in = np.sqrt(np.maximum(y_exp, 1.0))
    #bounds = ([0.0, 1e-3], [np.inf, np.inf])

    #popt, pcov = curve_fit(exponential, x_cut, y_exp, p0=popt_in, sigma=sigma_in, absolute_sigma=True, bounds=bounds, jac=_exponential_jac, maxfev=10000,)
    #for _ in range(3):
        #sigma = np.sqrt(np.maximum(exponential(x_cut, *popt), 1.0))
        #popt, pcov = curve_fit(exponential, x_cut, y_exp, p0=popt, sigma=sigma, absolute_sigma=True, bounds=bounds, jac=_exponential_jac, maxfev=10000,)

    popt = [np.exp(intercept), -1.0 / slope]
    pcov = np.full((2, 2), np.nan)  # Placeholder covariance matrix since we are not fitting here
    return popt, pcov


def _plot_first_fit(first_fit, ch_min, ch_max, output_path, title):
    channels, counts, popt, pcov, chi2_red = first_fit
    errors = np.sqrt(np.diag(pcov))
    x_fit = np.linspace(ch_min, ch_max, 600)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(channels, counts, where="mid", color="#084A8D", linewidth=1, label="Spectrum")
    ax.plot(
        x_fit,
        double_exponential(x_fit, *popt),
        color="#E74C3C",
        linewidth=2,
        label=(
            rf"Total fit: $\tau_+={popt[1]:.2f}\pm{errors[1]:.2f}$ ch, "
            rf"$\tau_-={popt[3]:.2f}\pm{errors[3]:.2f}$ ch"
            "\n"
            rf"$A_+={popt[0]:.2f}\pm{errors[0]:.2f}$, "
            rf"$A_-={popt[2]:.2f}\pm{errors[2]:.2f}$, "
            rf"$B={popt[4]:.2f}\pm{errors[4]:.2f}$"
            "\n"
            rf"$\chi^2/\mathrm{{ndof}}={chi2_red:.2f}$"
        ),
    )
    ax.plot(x_fit, popt[0] * np.exp(-x_fit / popt[1]), "--", label="Long component")
    ax.plot(x_fit, popt[2] * np.exp(-x_fit / popt[3]), "--", label="Short component")
    ax.axvline(ch_min, color="gray", linestyle=":", label=f"ch_min = {ch_min}")
    ax.axvline(ch_max, color="gray", linestyle=":", label=f"ch_max = {ch_max}")
    ax.set_xlim(0, ch_max)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    _finalize_figure(fig, output_path, show=False, save=True, dpi=300)


def plot_first_fit_from_df(df_results, spectra, ch_min, ch_max, output_path, title):
    valid = df_results[df_results["fit_ok"] == True]
    row = valid.iloc[0]

    spec_idx = int(row["spectrum"])
    counts = np.maximum(np.asarray(spectra[spec_idx], dtype=float), 0)
    channels = np.arange(len(counts), dtype=float) + 0.5

    popt = [row["A_plus"], row["tau_plus"], row["A_minus"], row["tau_minus"], row["B"]]
    errors = [row["err_A_plus"], row["err_tau_plus"], row["err_A_minus"], row["err_tau_minus"], row["err_B"]]
    pcov_diag = np.diag(np.square(errors))
    chi2_red = float(row["chi2_red"])

    _plot_first_fit((channels, counts, popt, pcov_diag, chi2_red), ch_min, ch_max, output_path, title)


def _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut=None, collect_corr=False, collect_first_fit=False):
    counts = np.maximum(np.asarray(data, dtype=float), 0)
    channels = np.arange(len(counts), dtype=float) + 0.5

    roi = (channels >= ch_min) & (channels < ch_max)
    x_roi = channels[roi]
    y_roi = counts[roi]
    if len(x_roi) <= 5:
        raise ValueError("The selected range must contain more than five bins.")

    eps = 1e-6
    ndof = len(x_roi) - 5
    rows = []
    corr_list = [] if collect_corr else None
    first_valid_fit = None

    auto_mode = cut is None
    single_expo = None
    if auto_mode:
        cut_b_auto = ch_min + 0.85 * (ch_max - ch_min)
        try:
            B_auto = _fit_Baseline(x_roi, y_roi, ch_min, cut_B=cut_b_auto)
            single_expo = _estimate_single_expo(x_roi, y_roi, B_auto)
            #METTI CICLO DIABLA YOGI
            cut_p_auto = float(np.clip(ch_min + 1.8 * single_expo[1], ch_min + 10.0, cut_b_auto - 10.0))
        except Exception:
            cut_p_auto = ch_min + 0.15 * (ch_max - ch_min)

        cut = {
            "cut_baseline": [cut_b_auto],
            "cut_plus": [cut_p_auto],
            "cut_minus": [ch_min],
        }

    for cut_b in cut["cut_baseline"]:
        B0 = _fit_Baseline(x_roi, y_roi, ch_min, cut_B=cut_b)

        for cut_p in cut["cut_plus"]:
            try:
                popt_plus, _ = _fit_Expo_plus_Baseline(x_roi, y_roi, B0, cut_plus=cut_p)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as err:
                if auto_mode and single_expo is not None:
                    popt_plus = None
                else:
                    for cut_m in cut["cut_minus"]:
                        rows.append(_make_empty_row(spec_idx, cut_b, cut_p, cut_m, f"expo_plus: {err}"))
                        if collect_corr:
                            corr_list.append(np.full((5, 5), np.nan))
                    continue

            for cut_m in cut["cut_minus"]:
                try:
                    p0_raw = None
                    if popt_plus is not None:
                        try:
                            popt_minus, _ = _p0_Expo_minus(x_roi, y_roi, popt_plus, cut_minus=cut_m)
                            if popt_plus[1] > popt_minus[1]:
                                p0_raw = [popt_plus[0], popt_plus[1], popt_minus[0], popt_minus[1], popt_plus[2]]
                            elif not auto_mode:
                                raise ValueError("Pre-fit inverted components (tau_plus <= tau_minus).")
                        except (RuntimeError, ValueError, np.linalg.LinAlgError):
                            if not auto_mode:
                                raise

                    if p0_raw is None:
                        if single_expo is None:
                            raise ValueError("Pre-fit failed and no single-exponential fallback available.")
                        A_eff, tau_eff, B_eff = single_expo
                        p0_raw = [0.5 * A_eff, 1.3 * tau_eff, 0.5 * A_eff, 0.5 * tau_eff, B_eff]

                    tau_max = max(ch_max * 10.0, p0_raw[1] * 2.0, p0_raw[3] * 2.0)
                    lower_bounds = [0.0, 1e-3, 0.0, 1e-3, 0.0]
                    upper_bounds = [np.inf, tau_max, np.inf, tau_max, np.inf]
                    p0 = np.clip(p0_raw, np.asarray(lower_bounds) + eps, np.asarray(upper_bounds) - eps)
                    sigma = np.sqrt(np.maximum(y_roi, 1.0))

                    for _ in range(4):
                        popt, pcov = curve_fit(double_exponential, x_roi, y_roi, p0=p0, sigma=sigma, absolute_sigma=True, bounds=(lower_bounds, upper_bounds), jac=_double_exponential_jac, maxfev=30000,)
                        y_model = double_exponential(x_roi, *popt)
                        chi2_red = float(np.sum(((y_roi - y_model) / sigma) ** 2) / ndof)
                        sigma = np.sqrt(np.maximum(y_model, 1.0))
                        p0 = popt

                    if popt[1] < popt[3]:
                        idx = [2, 3, 0, 1, 4]
                        popt = popt[idx]
                        pcov = pcov[np.ix_(idx, idx)]

                    errors = np.sqrt(np.diag(pcov))
                    if not np.all(np.isfinite(popt)) or not np.all(np.isfinite(errors)) or np.any(errors <= 0):
                        raise ValueError("Invalid non-finite or zero parameter errors.")

                    denom_02 = errors[0] * errors[2]
                    rho = pcov[0, 2] / denom_02 if (denom_02 > 0 and np.isfinite(denom_02)) else np.nan

                    if collect_corr:
                        denom = np.outer(errors, errors)
                        corr_mat = np.full_like(pcov, np.nan, dtype=float)
                        np.divide(pcov, denom, out=corr_mat, where=(denom > 0) & np.isfinite(denom))
                        corr_list.append(corr_mat)

                    if popt[0] > 0 and popt[2] > 0:
                        R = popt[0] / popt[2]
                        rel_var_R = ((errors[0] / popt[0]) ** 2 + (errors[2] / popt[2]) ** 2 - 2.0 * rho * (errors[0] / popt[0]) * (errors[2] / popt[2]))
                        err_R = R * np.sqrt(max(rel_var_R, 0.0))
                    else:
                        R = np.nan
                        err_R = np.nan

                    rows.append({
                        "spectrum": spec_idx,
                        "cut_baseline": cut_b,
                        "cut_plus": cut_p,
                        "cut_minus": cut_m,
                        "fit_ok": True,
                        "error_msg": "",
                        "A_plus": popt[0], "err_A_plus": errors[0],
                        "tau_plus": popt[1], "err_tau_plus": errors[1],
                        "A_minus": popt[2], "err_A_minus": errors[2],
                        "tau_minus": popt[3], "err_tau_minus": errors[3],
                        "B": popt[4], "err_B": errors[4],
                        "R": R, "err_R": err_R,
                        "chi2_red": chi2_red,
                        "p0_A_plus": p0_raw[0], "p0_tau_plus": p0_raw[1],
                        "p0_A_minus": p0_raw[2], "p0_tau_minus": p0_raw[3],
                        "p0_B": p0_raw[4],
                    })

                    if collect_first_fit and first_valid_fit is None:
                        first_valid_fit = (channels, counts, popt, pcov, chi2_red)

                except (RuntimeError, ValueError, np.linalg.LinAlgError) as err:
                    rows.append(_make_empty_row(spec_idx, cut_b, cut_p, cut_m, f"total_fit: {err}"))
                    if collect_corr:
                        corr_list.append(np.full((5, 5), np.nan))

    return rows, corr_list, first_valid_fit


def _fit_worker(args):
    data, spec_idx, ch_min, ch_max, cut, collect_corr, collect_first_fit = args
    return _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut, collect_corr=collect_corr, collect_first_fit=collect_first_fit,)


def fit_spectra(spectra, ch_min, ch_max, cut=None, csv_path=None, corr_path=None, first_plot_path=None, title="", save_first_plot=False, n_jobs=-1, return_df=False,):
    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[0] == 0:
        raise ValueError("spectra must be a non-empty 2D array.")
    if ch_min < 0 or ch_max <= ch_min or ch_max > spectra.shape[1]:
        raise ValueError("The channel range must satisfy 0 <= ch_min < ch_max <= no_channels.")

    collect_corr = corr_path is not None
    collect_first_fit = save_first_plot and (first_plot_path is not None)
    stream_csv = (csv_path is not None) and (not return_df)

    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows_buffer = []
    all_corr = [] if collect_corr else None
    first_fit = None
    header_written = False
    total_rows = 0

    n_spectra = spectra.shape[0]
    log_step = max(1, n_spectra // 20)
    max_workers = os.cpu_count() if (n_jobs is None or n_jobs < 1) else n_jobs

    def _flush_buffer():
        nonlocal header_written, total_rows
        if not rows_buffer:
            return
        pd.DataFrame(rows_buffer).to_csv(csv_path, mode="w" if not header_written else "a", header=not header_written, index=False,)
        header_written = True
        total_rows += len(rows_buffer)
        rows_buffer.clear()

    if max_workers == 1 or n_spectra == 1:
        for spec_idx, data in enumerate(spectra):
            rows, spec_corrs, spec_first_fit = _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut, collect_corr=collect_corr, collect_first_fit=collect_first_fit and (first_fit is None),)
            rows_buffer.extend(rows)
            if collect_corr:
                all_corr.extend(spec_corrs)
            if first_fit is None and spec_first_fit is not None:
                first_fit = spec_first_fit
            if (spec_idx + 1) % log_step == 0 or (spec_idx + 1) == n_spectra:
                if stream_csv:
                    _flush_buffer()
                print(f"Processed {spec_idx + 1}/{n_spectra} spectra...")
    else:
        tasks = (
            (spectra[i], i, ch_min, ch_max, cut, collect_corr, collect_first_fit)
            for i in range(n_spectra)
        )
        chunksize = max(1, n_spectra // (max_workers * 4))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for done_idx, (rows, spec_corrs, spec_first_fit) in enumerate(executor.map(_fit_worker, tasks, chunksize=chunksize), start=1):
                rows_buffer.extend(rows)
                if collect_corr:
                    all_corr.extend(spec_corrs)
                if first_fit is None and spec_first_fit is not None:
                    first_fit = spec_first_fit
                if done_idx % log_step == 0 or done_idx == n_spectra:
                    if stream_csv:
                        _flush_buffer()
                    print(f"Processed {done_idx}/{n_spectra} spectra...")

    if first_fit is not None and collect_first_fit:
        _plot_first_fit(first_fit, ch_min, ch_max, first_plot_path, title)

    df = None
    if stream_csv:
        _flush_buffer()
        print(f"Saved {total_rows} rows to {csv_path}")
    else:
        df = pd.DataFrame(rows_buffer)
        if csv_path is not None:
            df.to_csv(csv_path, index=False)
            print(f"Saved {len(df)} rows to {csv_path}")

    if collect_corr:
        corr_path = Path(corr_path)
        corr_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(corr_path, np.asarray(all_corr, dtype=float))
        print(f"Saved {len(all_corr)} correlation matrices to {corr_path}")

    return df, first_fit


'''def _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut=None):
    counts = np.maximum(np.asarray(data, dtype=float), 0)
    channels = np.arange(len(counts), dtype=float) + 0.5

    roi = (channels >= ch_min) & (channels < ch_max)
    x_roi = channels[roi]
    y_roi = counts[roi]
    if len(x_roi) <= 5:
        raise ValueError("The selected range must contain more than five bins.")

    eps = 1e-6
    ndof = len(x_roi) - 5
    rows = []
    corr_list = []
    first_valid_fit = None

    auto_mode = cut is None
    single_expo = None
    if auto_mode:
        cut_b_auto = ch_min + 0.85 * (ch_max - ch_min)
        try:
            B_auto = _fit_Baseline(x_roi, y_roi, ch_min, cut_B=cut_b_auto)
            single_expo = _estimate_single_expo(x_roi, y_roi, B_auto)
            cut_p_auto = float(np.clip(ch_min + 1.8 * single_expo[1], ch_min + 10.0, cut_b_auto - 10.0))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            cut_p_auto = ch_min + 0.15 * (ch_max - ch_min)

        cut = {
            "cut_baseline": [cut_b_auto],
            "cut_plus": [cut_p_auto],
            "cut_minus": [ch_min],
        }

    for cut_b in cut["cut_baseline"]:
        B0 = _fit_Baseline(x_roi, y_roi, ch_min, cut_B=cut_b)

        for cut_p in cut["cut_plus"]:
            try:
                popt_plus, _ = _fit_Expo_plus_Baseline(x_roi, y_roi, B0, cut_plus=cut_p)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as err:
                if auto_mode and single_expo is not None:
                    popt_plus = None
                else:
                    for cut_m in cut["cut_minus"]:
                        rows.append(_make_empty_row(spec_idx, cut_b, cut_p, cut_m, f"expo_plus: {err}"))
                        corr_list.append(np.full((5, 5), np.nan))
                    continue

            for cut_m in cut["cut_minus"]:
                try:
                    p0_raw = None
                    if popt_plus is not None:
                        try:
                            popt_minus, _ = _p0_Expo_minus(x_roi, y_roi, popt_plus, cut_minus=cut_m)
                            if popt_plus[1] > popt_minus[1]:
                                p0_raw = [popt_plus[0], popt_plus[1], popt_minus[0], popt_minus[1], popt_plus[2]]
                            elif not auto_mode:
                                raise ValueError("Pre-fit inverted components (tau_plus <= tau_minus).")
                        except (RuntimeError, ValueError, np.linalg.LinAlgError):
                            if not auto_mode:
                                raise

                    if p0_raw is None:
                        if single_expo is None:
                            raise ValueError("Pre-fit failed and no single-exponential fallback available.")
                        A_eff, tau_eff, B_eff = single_expo
                        p0_raw = [0.5 * A_eff, 1.3 * tau_eff, 0.5 * A_eff, 0.5 * tau_eff, B_eff]

                    tau_max = max(ch_max * 10.0, p0_raw[1] * 2.0, p0_raw[3] * 2.0)
                    lower_bounds = [0.0, 1e-3, 0.0, 1e-3, 0.0]
                    upper_bounds = [np.inf, tau_max, np.inf, tau_max, np.inf]
                    p0 = np.clip(p0_raw, np.asarray(lower_bounds) + eps, np.asarray(upper_bounds) - eps)
                    sigma = np.sqrt(np.maximum(y_roi, 1.0))

                    for _ in range(4):
                        popt, pcov = curve_fit(double_exponential, x_roi, y_roi, p0=p0, sigma=sigma, absolute_sigma=True, bounds=(lower_bounds, upper_bounds), jac=_double_exponential_jac, maxfev=30000,)
                        y_model = double_exponential(x_roi, *popt)
                        chi2_red = float(np.sum(((y_roi - y_model) / sigma) ** 2) / ndof)
                        sigma = np.sqrt(np.maximum(y_model, 1.0))
                        p0 = popt

                    if popt[1] < popt[3]:
                        idx = [2, 3, 0, 1, 4]
                        popt = popt[idx]
                        pcov = pcov[np.ix_(idx, idx)]

                    errors = np.sqrt(np.diag(pcov))
                    if not np.all(np.isfinite(popt)) or not np.all(np.isfinite(errors)) or np.any(errors <= 0):
                        raise ValueError("Invalid non-finite or zero parameter errors.")

                    denom = np.outer(errors, errors)
                    corr_mat = np.full_like(pcov, np.nan, dtype=float)
                    np.divide(pcov, denom, out=corr_mat, where=(denom > 0) & np.isfinite(denom))
                    corr_list.append(corr_mat)

                    rho = corr_mat[0, 2]
                    if popt[0] > 0 and popt[2] > 0:
                        R = popt[0] / popt[2]
                        rel_var_R = ((errors[0] / popt[0]) ** 2 + (errors[2] / popt[2]) ** 2 - 2.0 * rho * (errors[0] / popt[0]) * (errors[2] / popt[2]))
                        err_R = R * np.sqrt(max(rel_var_R, 0.0))
                    else:
                        R = np.nan
                        err_R = np.nan

                    rows.append({
                        "spectrum": spec_idx,
                        "cut_baseline": cut_b,
                        "cut_plus": cut_p,
                        "cut_minus": cut_m,
                        "fit_ok": True,
                        "error_msg": "",
                        "A_plus": popt[0], "err_A_plus": errors[0],
                        "tau_plus": popt[1], "err_tau_plus": errors[1],
                        "A_minus": popt[2], "err_A_minus": errors[2],
                        "tau_minus": popt[3], "err_tau_minus": errors[3],
                        "B": popt[4], "err_B": errors[4],
                        "R": R, "err_R": err_R,
                        "chi2_red": chi2_red,
                        "p0_A_plus": p0_raw[0], "p0_tau_plus": p0_raw[1],
                        "p0_A_minus": p0_raw[2], "p0_tau_minus": p0_raw[3],
                        "p0_B": p0_raw[4],
                    })

                    if first_valid_fit is None:
                        first_valid_fit = (channels, counts, popt, pcov, chi2_red)

                except (RuntimeError, ValueError, np.linalg.LinAlgError) as err:
                    rows.append(_make_empty_row(spec_idx, cut_b, cut_p, cut_m, f"total_fit: {err}"))
                    corr_list.append(np.full((5, 5), np.nan))

    return rows, corr_list, first_valid_fit


def _fit_worker(args):
    data, spec_idx, ch_min, ch_max, cut = args
    return _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut)


def fit_spectra(spectra, ch_min, ch_max, cut=None, csv_path=None, corr_path=None, first_plot_path=None, title="", save_first_plot=False, n_jobs=-1,):
    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[0] == 0:
        raise ValueError("spectra must be a non-empty 2D array.")
    if ch_min < 0 or ch_max <= ch_min or ch_max > spectra.shape[1]:
        raise ValueError("The channel range must satisfy 0 <= ch_min < ch_max <= no_channels.")

    all_rows = []
    all_corr = []
    first_fit = None
    n_spectra = spectra.shape[0]
    log_step = max(1, n_spectra // 20)

    max_workers = os.cpu_count() if (n_jobs is None or n_jobs < 1) else n_jobs

    if max_workers == 1 or n_spectra == 1:
        for spec_idx, data in enumerate(spectra):
            rows, spec_corrs, spec_first_fit = _fit_total_spectrum(data, spec_idx, ch_min, ch_max, cut)
            all_rows.extend(rows)
            all_corr.extend(spec_corrs)
            if first_fit is None and spec_first_fit is not None:
                first_fit = spec_first_fit
            if (spec_idx + 1) % log_step == 0 or (spec_idx + 1) == n_spectra:
                print(f"Processed {spec_idx + 1}/{n_spectra} spectra...")
    else:
        tasks = [
            (spectra[i], i, ch_min, ch_max, cut)
            for i in range(n_spectra)
        ]
        chunksize = max(1, n_spectra // (max_workers * 4))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for done_idx, (rows, spec_corrs, spec_first_fit) in enumerate(executor.map(_fit_worker, tasks, chunksize=chunksize), start=1):
                all_rows.extend(rows)
                all_corr.extend(spec_corrs)
                if first_fit is None and spec_first_fit is not None:
                    first_fit = spec_first_fit
                if done_idx % log_step == 0 or done_idx == n_spectra:
                    print(f"Processed {done_idx}/{n_spectra} spectra...")

    if first_fit is not None and first_plot_path is not None and save_first_plot:
        _plot_first_fit(first_fit, ch_min, ch_max, first_plot_path, title)

    df = pd.DataFrame(all_rows)

    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"Saved {len(df)} rows to {csv_path}")

    if corr_path is not None:
        corr_path = Path(corr_path)
        corr_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(corr_path, np.asarray(all_corr, dtype=float))
        print(f"Saved {len(all_corr)} correlation matrices to {corr_path}")

    return df, first_fit

'''

# ------ ANALYSIS AND PLOT ------

def _fit_pull_gaussian(valid_pulls, bin_edges, mu, sigma):
    counts, _ = np.histogram(valid_pulls, bins=bin_edges)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    populated = counts > 0

    try:
        popt, pcov = curve_fit(gaussian, centers[populated], counts[populated], p0=[max(counts), mu, max(sigma, 1e-3)], sigma=np.sqrt(counts[populated]), absolute_sigma=True, bounds=([0.0, -np.inf, 1e-6], [np.inf, np.inf, np.inf]), maxfev=10000,)
        return popt, pcov, np.sqrt(np.diag(pcov)), True
    except (RuntimeError, ValueError):
        return np.full(3, np.nan), np.full((3, 3), np.nan), np.full(3, np.nan), False


def plot_distributions(x, err_x, x_true, output_dr, show=False, save=True, name="x"):
    if not save and not show:
        return
    x = np.asarray(x, dtype=float)
    err_x = np.asarray(err_x, dtype=float)
    valid_x = np.isfinite(x)
    valid_err = np.isfinite(err_x) & (err_x >= 0)
    if not np.any(valid_x) or not np.any(valid_err):
        raise ValueError(f"Cannot plot distributions for {name}: no finite fitted values.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].hist(x[valid_x], bins=30, color="#084A8D", histtype="stepfilled", alpha=0.8)
    axes[0].axvline(x_true, color="black", linestyle="--", label=f"True = {x_true:g}")
    axes[0].set_xlabel(f"Fitted {name}")
    axes[0].set_ylabel("Counts")
    axes[0].set_title(f"Fitted {name} distribution")
    axes[0].legend()

    axes[1].hist(err_x[valid_err], bins=30, color="#E67E22", histtype="stepfilled", alpha=0.8)
    axes[1].set_xlabel(f"Uncertainty on {name}")
    axes[1].set_ylabel("Counts")
    axes[1].set_title(f"{name} uncertainty distribution")

    for ax in axes:
        ax.grid(alpha=0.25)

    filepath = Path(output_dr) / f"{name}_Distributions_{x_true:.0f}.pdf"
    _finalize_figure(fig, filepath=filepath, show=show, save=save)


def pull(values, uncertainties, true_value, output_dr, show=False, save=True, name="x"):
    values = np.asarray(values, dtype=float)
    uncertainties = np.asarray(uncertainties, dtype=float)
    valid = np.isfinite(values) & np.isfinite(uncertainties) & (uncertainties > 0)
    if np.count_nonzero(valid) < 2:
        raise ValueError(f"At least two valid fitted spectra are required for {name} pulls.")

    pull_values = np.full(values.shape, np.nan, dtype=float)
    pull_values[valid] = (values[valid] - true_value) / uncertainties[valid]
    valid_pulls = pull_values[valid]

    n = valid_pulls.size
    mu = float(np.mean(valid_pulls))
    sigma = float(np.std(valid_pulls, ddof=1))
    err_mu = sigma / np.sqrt(n)
    err_sigma = sigma / np.sqrt(2.0 * (n - 1))

    if not save and not show:
        return pull_values, np.full(3, np.nan), np.full((3, 3), np.nan), mu, err_mu, sigma, err_sigma

    bin_edges = np.histogram_bin_edges(valid_pulls, bins=30)
    popt, pcov, fit_errors, fit_ok = _fit_pull_gaussian(valid_pulls, bin_edges, mu, sigma)
    if not fit_ok:
        print(f"Gaussian pull fit failed for {name}; reporting unbinned statistics.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(valid_pulls, bins=bin_edges, color="#2E86C1", histtype="stepfilled", alpha=0.7, label="Pull")
    if fit_ok:
        x_fit = np.linspace(bin_edges[0], bin_edges[-1], 300)
        ax.plot(x_fit, gaussian(x_fit, *popt), color="#E74C3C", linewidth=2,
            label=(
                rf"Gaussian: $\mu={popt[1]:.2f}\pm{fit_errors[1]:.2f}$, "
                rf"$\sigma={popt[2]:.2f}\pm{fit_errors[2]:.2f}$"
            ),
        )
    ax.plot([], [], " ", label=rf"Unbinned: $\mu={mu:.2f}\pm{err_mu:.2f}$, $\sigma={sigma:.2f}\pm{err_sigma:.2f}$")
    ax.set_xlabel("Pull")
    ax.set_ylabel("Counts")
    ax.set_title(f"Pull distribution for {name} = {true_value:g}")
    ax.grid(alpha=0.25)
    ax.legend()

    filepath = Path(output_dr) / f"Pull_Plot_{name}_{true_value:.1f}.pdf"
    _finalize_figure(fig, filepath=filepath, show=show, save=save)

    return pull_values, popt, pcov, mu, err_mu, sigma, err_sigma


def plot_pull_summary(pull_stats, true_values, output_dr, show=False, save=True, name="pull_summary"):
    if not save and not show:
        return
    labels_map = {
        "A_plus": r"$A_+$",
        "tau_plus": r"$\tau_+$",
        "A_minus": r"$A_-$",
        "tau_minus": r"$\tau_-$",
        "B": r"$B$",
        "R": r"$R$",
    }

    colors = plt.get_cmap("tab10").colors
    names = list(pull_stats.keys())
    x = np.arange(len(names))
    tick_labels = [labels_map.get(n, n) for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for i, param in enumerate(names):
        mu, err_mu, sigma, err_sigma = pull_stats[param]
        c = colors[i % 10]
        lbl = tick_labels[i]

        t_mu = abs(mu) / err_mu if (np.isfinite(mu) and np.isfinite(err_mu) and err_mu > 0) else np.nan
        t_sigma = abs(sigma - 1.0) / err_sigma if (np.isfinite(sigma) and np.isfinite(err_sigma) and err_sigma > 0) else np.nan

        axes[0].errorbar(i, mu, yerr=err_mu, fmt="o", color=c, capsize=4, markersize=6, label=rf"{lbl}: $\rho = {t_mu:.2f}$")
        axes[1].errorbar(i, sigma, yerr=err_sigma, fmt="o", color=c, capsize=4, markersize=6, label=rf"{lbl}: $\rho = {t_sigma:.2f}$")

    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="Expected = 0")
    axes[0].set_ylabel(r"Pull mean $\mu$")
    axes[0].set_title(r"Pull mean ($\mu \pm \sigma_\mu$)")
    axes[0].legend(title=r"Compat. with 0 ($|\mu|/\sigma_\mu$)", fontsize=8, title_fontsize=8.5, ncol=2)

    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Expected = 1")
    axes[1].set_ylabel(r"Pull width $\sigma$")
    axes[1].set_title(r"Pull width ($\sigma \pm \sigma_\sigma$)")
    axes[1].legend(title=r"Compat. with 1 ($|\sigma - 1|/\sigma_\sigma$)", fontsize=8, title_fontsize=8.5, ncol=2)

    fig.suptitle("Pull Summary", y=0.97, fontsize=14, fontweight="bold")
    label = " | ".join(rf"{labels_map[k]}: {true_values[k]:.2f}" for k in labels_map)
    fig.text(
        0.5, 0.90,
        f"Fixed parameters: {label}",
        ha="center", va="top",
        fontsize=11,
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#E7ECEC",
            edgecolor="#000000",
            linewidth=1.2,
        ),
    )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=11)
        ax.grid(alpha=0.25)

    filepath = Path(output_dr) / f"{name}.pdf"
    _finalize_figure(fig, filepath=filepath, show=show, save=save, tight_layout_rect=(0, 0, 1, 0.92))


def plot_chi2_red(chi2_red, ndof, output_dr, name="", show=False, save=True):
    if not save and not show:
        return
    chi2_red = np.asarray(chi2_red, dtype=float)
    chi2_red = chi2_red[np.isfinite(chi2_red)]
    if chi2_red.size == 0:
        raise ValueError("Cannot plot reduced chi-square: no finite values.")

    mean_val = float(np.mean(chi2_red))
    std_val = float(np.std(chi2_red, ddof=1)) if chi2_red.size > 1 else 0.0

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(chi2_red, bins=30, color="#27AE60", histtype="stepfilled", alpha=0.75, label="Fits")
    ax.axvline(1.0, color="black", linestyle="--", label="Expected = 1.0")
    ax.plot([], [], " ", label=f"Mean = {mean_val:.3f}; std = {std_val:.3f}; expected std = {np.sqrt(2.0 / ndof):.3f}")
    ax.set_xlabel(r"$\chi^2 / \mathrm{ndof}$")
    ax.set_ylabel("Counts")
    ax.set_title(f"Reduced chi-square distribution {name}".strip())
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    filepath = Path(output_dr) / f"Chi2_red_{name}.pdf"
    _finalize_figure(fig, filepath=filepath, show=show, save=save)


def convergence_rate(results, true_values, n_total=None, pull_cut=None, k_fisher=None, n_channels=2048, ch_min=0):
    if pull_cut is None:
        pull_cut = SIGMA_CUT
    if k_fisher is None:
        k_fisher = K_FISHER
    if n_total is None:
        n_total = len(results)

    g_ok = results[results["fit_ok"] == True] if "fit_ok" in results else results
    n_fit_ok = len(g_ok)

    err_rel_teo = fisher_relative_errors(true_values["A_plus"], true_values["tau_plus"], true_values["A_minus"], true_values["tau_minus"], true_values["B"], n_channels=n_channels, ch_min=ch_min,)

    conv_range_par = np.ones(n_fit_ok, dtype=bool)
    conv_range_phy = np.ones(n_fit_ok, dtype=bool)

    for name, true_val in true_values.items():
        vals = np.asarray(g_ok[name], dtype=float)
        errs = np.asarray(g_ok[f"err_{name}"], dtype=float)
        valid = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)

        pulls = np.full(n_fit_ok, np.nan, dtype=float)
        pulls[valid] = (vals[valid] - true_val) / errs[valid]

        rel_err = np.full(n_fit_ok, np.inf, dtype=float)
        nonzero = valid & (vals != 0)
        rel_err[nonzero] = errs[nonzero] / np.abs(vals[nonzero])

        in_range = valid & (np.abs(pulls) < pull_cut) & (rel_err < k_fisher * err_rel_teo[name])

        if name != "R":
            conv_range_par &= in_range

        if name in PHY_PARAMS:
            conv_range_phy &= in_range

    n_conv_range_par = int(np.sum(conv_range_par))
    n_conv_range_phy = int(np.sum(conv_range_phy))

    scale = 100.0 / n_total if n_total > 0 else 0.0
    stats = {
        "n_total": int(n_total),
        "n_fit_ok": int(n_fit_ok),
        "fit_ok_pct": n_fit_ok * scale,
        "n_conv_range_par": n_conv_range_par,
        "pct_conv_range_par": n_conv_range_par * scale,
        "n_conv_range_phy": n_conv_range_phy,
        "pct_conv_range_phy": n_conv_range_phy * scale,
    }

    print("=" * 50)
    print(f"Convergence summary (|pull| < {pull_cut}, rel_err < {k_fisher}*Fisher):")
    print("-" * 50)
    print(f"  Fit converged      : {n_fit_ok}/{n_total} ({stats['fit_ok_pct']:.1f}%)")
    print(f"  Criteria range_par : {n_conv_range_par}/{n_total} ({stats['pct_conv_range_par']:.1f}%)")
    print(f"  Criteria range_phy : {n_conv_range_phy}/{n_total} ({stats['pct_conv_range_phy']:.1f}%)")
    print("=" * 50)

    return stats


def print_fit_summary(df_results, true_values, parameter_names, n_channels=2048, ch_min=0):
    n_total = len(df_results)
    ok = df_results[df_results["fit_ok"] == True]
    n_ok = len(ok)
    ok_pct = 100.0 * n_ok / n_total if n_total > 0 else 0.0

    fisher_rel = fisher_relative_errors(
        true_values["A_plus"],
        true_values["tau_plus"],
        true_values["A_minus"],
        true_values["tau_minus"],
        true_values["B"],
        n_channels=n_channels,
        ch_min=ch_min,
    )

    sep = "=" * 82
    print("\n" + sep)
    print(f"FIT SUMMARY  |  Fit ok: {n_ok}/{n_total} ({ok_pct:.1f}%)")

    cut_parts = []
    for col, label in (("cut_baseline", "cut_B"), ("cut_plus", "cut_p"), ("cut_minus", "cut_m")):
        if col in df_results.columns:
            vals = df_results[col].dropna()
            if vals.nunique() == 1:
                cut_parts.append(f" {label}={vals.iloc[0]:.1f}")
            elif len(vals) > 0:
                cut_parts.append(f" {label}={vals.mean():.1f} ± {vals.std(ddof=1):.1f}")
    if cut_parts:
        print("Cuts [ch]:   |  " + "  |  ".join(cut_parts))

    if n_ok > 0:
        chi2_vals = ok["chi2_red"].dropna()
        if len(chi2_vals) > 0:
            print(f"chi2 / ndof: |  {chi2_vals.mean():.3f} ± {chi2_vals.std(ddof=1):.3f}")

    print("-" * 82)
    print(f"{'Param':<12} {'True':>10} {'Mean fit':>12} {'Std fit':>10} {'Mean err':>10} {'Fisher':>10} {'FitBias %':>10}")
    print("-" * 82)

    for name in parameter_names:
        true_val = true_values[name]
        fisher_err = fisher_rel[name] * abs(true_val) if name in fisher_rel else np.nan
        vals = ok[name].dropna()
        errs = ok[f"err_{name}"].dropna()

        if len(vals) > 0:
            mean_val = vals.mean()
            std_val = vals.std(ddof=1) if len(vals) > 1 else 0.0
            mean_err = errs.mean() if len(errs) > 0 else np.nan
            bias_pct = 100.0 * (mean_val - true_val) / true_val if true_val != 0 else np.nan
            print(
                f"{name:<12} {true_val:>10.3f} {mean_val:>12.3f} "
                f"{std_val:>10.3f} {mean_err:>10.3f} {fisher_err:>10.3f} {bias_pct:>+9.2f}%"
            )
        else:
            print(
                f"{name:<12} {true_val:>10.3f} {'nan':>12} "
                f"{'nan':>10} {'nan':>10} {fisher_err:>10.3f} {'nan':>10}"
            )

    print(sep + "\n")


def print_pull_summary(pull_stats, df_results, true_values):
    ok = df_results[df_results["fit_ok"] == True] if "fit_ok" in df_results else df_results

    sep = "=" * 92
    print("\n" + sep)
    print("PULL SUMMARY")
    print("-" * 92)
    print(
        f"{'Param':<10} {'Pull mu ± err':>18} {'ρ(mu=0)':>10} "
        f"{'Pull sig ± err':>18} {'ρ(sig=1)':>10} {'Bias/σ %':>10} {'FitBias%':>10}"
    )
    print("-" * 92)

    for name, (mu, err_mu, sigma, err_sigma) in pull_stats.items():
        rho_mu = abs(mu) / err_mu if (np.isfinite(mu) and np.isfinite(err_mu) and err_mu > 0) else np.nan
        rho_sig = abs(sigma - 1.0) / err_sigma if (np.isfinite(sigma) and np.isfinite(err_sigma) and err_sigma > 0) else np.nan

        true_val = true_values[name]
        vals = ok[name].dropna()
        errs = ok[f"err_{name}"].dropna()

        if len(vals) > 0 and len(errs) > 0 and true_val != 0:
            fit_bias_pct = 100.0 * (vals.mean() - true_val) / true_val
            #pull_bias_pct = 100.0 * (mu * errs.mean()) / true_val
            pull_bias_pct = 100.0 * mu
        else:
            fit_bias_pct = np.nan
            pull_bias_pct = np.nan

        mu_str = f"{mu:+.3f} ± {err_mu:.3f}" if np.isfinite(mu) else "nan"
        sig_str = f"{sigma:.3f} ± {err_sigma:.3f}" if np.isfinite(sigma) else "nan"

        print(
            f"{name:<10} {mu_str:>18} {rho_mu:>10.2f} "
            f"{sig_str:>18} {rho_sig:>10.2f} {pull_bias_pct:>+9.2f}% {fit_bias_pct:>+9.2f}%"
        )

    print(sep + "\n")

# ------ HEATMAPS & GRID TUNING ------

PERCENTILE = 0.99
PULL_SQUARED_CUT_PAR = float(chi2.ppf(PERCENTILE, df=5))
PULL_SQUARED_CUT_PHY = float(chi2.ppf(PERCENTILE, df=3))
SIGMA_CUT = 3
CE = float(norm.cdf(SIGMA_CUT) - norm.cdf(-SIGMA_CUT))
K_FISHER = 1.5
PHY_PARAMS = ("R", "tau_plus", "tau_minus")


def fisher_relative_errors(A_p, tau_p, A_m, tau_m, B, n_channels=2048, ch_min=0):
    x = np.arange(ch_min, n_channels, dtype=float) + 0.5
    y_true = double_exponential(x, A_p, tau_p, A_m, tau_m, B)
    w = 1.0 / np.maximum(y_true, 1.0)

    J = _double_exponential_jac(x, A_p, tau_p, A_m, tau_m, B)
    C = np.linalg.inv((J.T * w) @ J)
    sigma_teo = np.sqrt(np.diag(C))

    R_val = A_p / A_m
    rel_var_R = (sigma_teo[0] / A_p) ** 2 + (sigma_teo[2] / A_m) ** 2 - 2.0 * C[0, 2] / (A_p * A_m)
    sigma_R = R_val * np.sqrt(max(rel_var_R, 0.0))

    return {
        "A_plus": sigma_teo[0] / A_p,
        "tau_plus": sigma_teo[1] / tau_p,
        "A_minus": sigma_teo[2] / A_m,
        "tau_minus": sigma_teo[3] / tau_m,
        "R": sigma_R / R_val,
        "B": sigma_teo[4] / B,
    }


def compute_grid_pull_summary(df, true_values, tau_plus, tau_minus, save_csv_path=None, pull_cut=SIGMA_CUT):
    err_rel_teo = fisher_relative_errors(
        true_values["A_plus"],
        true_values["tau_plus"],
        true_values["A_minus"],
        true_values["tau_minus"],
        true_values["B"],
    )
    rows = []

    for (cut_b, cut_p, cut_m), group in df.groupby(["cut_baseline", "cut_plus", "cut_minus"]):
        n_total = len(group)
        g_ok = group[group["fit_ok"] == True]
        n_ok = len(g_ok)

        conv_range_par = np.ones(n_ok, dtype=bool)
        conv_range_phy = np.ones(n_ok, dtype=bool)
        pull_sq_par = np.zeros(n_ok, dtype=float)
        pull_sq_phy = np.zeros(n_ok, dtype=float)
        valid_sq_par = np.ones(n_ok, dtype=bool)
        valid_sq_phy = np.ones(n_ok, dtype=bool)
        pull_stats = {}

        for name, true_val in true_values.items():
            vals = g_ok[name].to_numpy(dtype=float)
            errs = g_ok[f"err_{name}"].to_numpy(dtype=float)
            valid = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)

            pulls = np.full(n_ok, np.nan, dtype=float)
            pulls[valid] = (vals[valid] - true_val) / errs[valid]

            rel_err = np.full(n_ok, np.inf, dtype=float)
            nonzero = valid & (vals != 0)
            rel_err[nonzero] = errs[nonzero] / np.abs(vals[nonzero])

            in_range = valid & (np.abs(pulls) < pull_cut) & (rel_err < K_FISHER * err_rel_teo[name])

            if name != "R":
                conv_range_par &= in_range
                valid_sq_par &= valid
                pull_sq_par[valid] += pulls[valid] ** 2

            if name in PHY_PARAMS:
                conv_range_phy &= in_range
                valid_sq_phy &= valid
                pull_sq_phy[valid] += pulls[valid] ** 2

            valid_pulls = pulls[valid]
            if valid_pulls.size >= 2:
                n = valid_pulls.size
                mu = float(np.mean(valid_pulls))
                sig = float(np.std(valid_pulls, ddof=1))
                err_mu = sig / np.sqrt(n)
                err_sig = sig / np.sqrt(2.0 * (n - 1))
            else:
                mu = sig = err_mu = err_sig = np.nan

            pull_stats[f"mu_{name}"] = mu
            pull_stats[f"err_mu_{name}"] = err_mu
            pull_stats[f"sigma_{name}"] = sig
            pull_stats[f"err_sigma_{name}"] = err_sig

        n_conv_range_par = int(np.sum(conv_range_par))
        n_conv_range_phy = int(np.sum(conv_range_phy))
        n_conv_sq_par = int(np.sum(valid_sq_par & (pull_sq_par < PULL_SQUARED_CUT_PAR)))
        n_conv_sq_phy = int(np.sum(valid_sq_phy & (pull_sq_phy < PULL_SQUARED_CUT_PHY)))
        scale = 100.0 / n_total if n_total > 0 else 0.0

        row = {
            "cut_baseline": int(cut_b),
            "cut_plus": int(cut_p),
            "cut_minus": int(cut_m),
            "n_tau_baseline": int(round(cut_b / tau_plus)),
            "n_tau_plus": int(round(cut_p / tau_plus)),
            "n_tau_minus": int(round(cut_m / tau_minus)),
            "n_total": n_total,
            "n_ok": n_ok,
            "fit_ok_rate": n_ok * scale,
            "n_converged_cr_range_par": n_conv_range_par,
            "n_converged_cr_range_phy": n_conv_range_phy,
            "n_converged_cr_squared_par": n_conv_sq_par,
            "n_converged_cr_squared_phy": n_conv_sq_phy,
            "converged_rate_range_par": n_conv_range_par * scale,
            "converged_rate_range_phy": n_conv_range_phy * scale,
            "converged_rate_squared_par": n_conv_sq_par * scale,
            "converged_rate_squared_phy": n_conv_sq_phy * scale,
            "chi2_red_mean": float(g_ok["chi2_red"].mean()) if n_ok > 0 else np.nan,
            **pull_stats,
        }
        rows.append(row)

    summary_df = pd.DataFrame(rows).sort_values(["n_tau_plus", "n_tau_minus", "n_tau_baseline"]).reset_index(drop=True)

    if save_csv_path is not None:
        save_csv_path = Path(save_csv_path)
        save_csv_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(save_csv_path, index=False)

    return summary_df


def _draw_heatmap_panel(ax, pivot_df, title, cmap, vmin, vmax, fmt=".2f"):
    data = pivot_df.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")

    ax.set_xticks(np.arange(len(pivot_df.columns)))
    ax.set_xticklabels([f"{val:.0f}" for val in pivot_df.columns], fontsize=8)
    ax.set_yticks(np.arange(len(pivot_df.index)))
    ax.set_yticklabels([f"{val:.0f}" for val in pivot_df.index], fontsize=8)
    ax.set_xlabel("Expo plus cut [ch]")
    ax.set_ylabel("Expo minus cut [ch]")
    ax.set_title(title, fontsize=10)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isfinite(val):
                text = "nan"
            elif abs(val) >= 101:
                s = f"{val:+.1e}"
                text = f"{s[0]}e{int(s.split('e')[1])}"
            else:
                text = format(val, fmt)
            ax.text(j, i, text, ha="center", va="center", color="black", fontsize=8)

    return im


def _plot_convergence_heatmaps(plot_df, cut_baseline_vals, range_col, squared_col, squared_cut, ce_exp_power, suptitle, filepath, show=False, save=True,):
    n_rows = len(cut_baseline_vals)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 7 * n_rows), squeeze=False, layout="constrained")
    bbox = dict(boxstyle="round", facecolor="white", alpha=0.9)

    for row_idx, cb in enumerate(cut_baseline_vals):
        sub = plot_df[np.isclose(plot_df["cut_baseline"], cb)]

        piv_range = sub.pivot(index="cut_minus", columns="cut_plus", values=range_col)
        im = _draw_heatmap_panel(
            axes[row_idx, 0],
            piv_range,
            title=rf"Convergence rate (pull range $< {SIGMA_CUT}$, $\mathrm{{cut}}_B = {cb:.0f}$ ch)",
            cmap="plasma",
            vmin=0.0,
            vmax=100.0,
            fmt=".1f",
        )
        axes[row_idx, 0].text(
            0.1, 0.99, f"CE expected = {CE ** ce_exp_power * 100:.1f}%",
            ha="center", va="bottom", fontsize=12, transform=axes[row_idx, 0].transAxes, bbox=bbox,
        )

        piv_sq = sub.pivot(index="cut_minus", columns="cut_plus", values=squared_col)
        im = _draw_heatmap_panel(
            axes[row_idx, 1],
            piv_sq,
            title=rf"Convergence rate (pull squared $< {squared_cut:.0f}$, $\mathrm{{cut}}_B = {cb:.0f}$ ch)",
            cmap="plasma",
            vmin=0.0,
            vmax=100.0,
            fmt=".1f",
        )
        axes[row_idx, 1].text(
            0.1, 0.99, f"CE expected = {PERCENTILE * 100:.1f}%",
            ha="center", va="bottom", fontsize=12, transform=axes[row_idx, 1].transAxes, bbox=bbox,
        )

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Convergence rate (%)")
    fig.suptitle(suptitle)
    _finalize_figure(fig, filepath=filepath, show=show, save=save)


def plot_pull_heatmaps(summary_df, parameter_names, output_dir, fixed_cuts=None, show=False, save=True):
    output_dir = Path(output_dir)

    if fixed_cuts is not None and "cut_baseline" in fixed_cuts:
        cb_val = _closest_cut(summary_df["cut_baseline"], fixed_cuts["cut_baseline"])
        plot_df = summary_df[np.isclose(summary_df["cut_baseline"], cb_val)]
        suffix = f"_cutB_{cb_val:.0f}ch"
    else:
        plot_df = summary_df
        suffix = ""

    cut_baseline_vals = sorted(plot_df["cut_baseline"].unique())
    n_cols = len(cut_baseline_vals)

    # 1. Fit success rate
    fig, axes = plt.subplots(1, n_cols, figsize=(max(5.0 * n_cols, 7), 4), squeeze=False, layout="constrained")
    for col, cb in enumerate(cut_baseline_vals):
        sub = plot_df[np.isclose(plot_df["cut_baseline"], cb)]
        pivot = sub.pivot(index="cut_minus", columns="cut_plus", values="fit_ok_rate")
        im = _draw_heatmap_panel(
            axes[0, col], pivot, title=rf"$\mathrm{{cut}}_B = {cb:.0f}$ ch",
            cmap="plasma", vmin=0.0, vmax=100.0, fmt=".1f",
        )
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Fit success rate (%)")
    fig.suptitle("Fit convergence rate across cut grid")
    _finalize_figure(fig, filepath=output_dir / f"Heatmap_FitSuccessRate{suffix}.pdf", show=show, save=save)

    # 2. True convergence rate (parametric & physical criteria)
    _plot_convergence_heatmaps(
        plot_df, cut_baseline_vals,
        range_col="converged_rate_range_par",
        squared_col="converged_rate_squared_par",
        squared_cut=PULL_SQUARED_CUT_PAR,
        ce_exp_power=5,
        suptitle="True convergence rate (parametric parameters)",
        filepath=output_dir / f"Heatmap_ConvergenceRate_Par_criteria{suffix}.pdf",
        show=show, save=save,
    )
    _plot_convergence_heatmaps(
        plot_df, cut_baseline_vals,
        range_col="converged_rate_range_phy",
        squared_col="converged_rate_squared_phy",
        squared_cut=PULL_SQUARED_CUT_PHY,
        ce_exp_power=3,
        suptitle="True convergence rate (physical parameters)",
        filepath=output_dir / f"Heatmap_ConvergenceRate_Phy_criteria{suffix}.pdf",
        show=show, save=save,
    )

    # 3. Pull mu & sigma heatmaps per parameter
    for name in parameter_names:
        fig, axes = plt.subplots(n_cols, 2, figsize=(16, 7 * n_cols), squeeze=False, layout="constrained")
        for row_idx, cb in enumerate(cut_baseline_vals):
            sub = plot_df[np.isclose(plot_df["cut_baseline"], cb)]

            piv_mu = sub.pivot(index="cut_minus", columns="cut_plus", values=f"mu_{name}")
            im_mu = _draw_heatmap_panel(
                axes[row_idx, 0], piv_mu,
                title=rf"Pull $\mu$ ($\mathrm{{cut}}_B = {cb:.0f}$ ch)",
                cmap="coolwarm", vmin=-3, vmax=3, fmt=".2f",
            )
            piv_sig = sub.pivot(index="cut_minus", columns="cut_plus", values=f"sigma_{name}")
            im_sig = _draw_heatmap_panel(
                axes[row_idx, 1], piv_sig,
                title=rf"Pull $\sigma$ ($\mathrm{{cut}}_B = {cb:.0f}$ ch)",
                cmap="coolwarm", vmin=-4, vmax=6, fmt=".2f",
            )

        fig.colorbar(im_mu, ax=axes[:, 0].ravel().tolist(), label=r"Pull mean $\mu$")
        fig.colorbar(im_sig, ax=axes[:, 1].ravel().tolist(), label=r"Pull width $\sigma$")
        fig.suptitle(f"Pull stability heatmaps — {name}")
        _finalize_figure(fig, filepath=output_dir / f"Heatmap_Pull_{name}{suffix}.pdf", show=show, save=save)


def plot_pull_1d_slices(summary_df, parameter_names, output_dir, fixed_cuts=None, show=False, save=True):
    output_dir = Path(output_dir)
    colors = plt.get_cmap("tab10").colors

    resolved_cuts = {}
    for col in ("cut_baseline", "cut_plus", "cut_minus"):
        if fixed_cuts is not None and col in fixed_cuts:
            resolved_cuts[col] = _closest_cut(summary_df[col], fixed_cuts[col])
        else:
            vals = sorted(summary_df[col].unique())
            resolved_cuts[col] = float(vals[len(vals) // 2])

    slices = [
        ("cut_baseline", "Baseline cut [ch]", ("cut_plus", "cut_minus")),
        ("cut_plus", "Expo plus cut [ch]", ("cut_baseline", "cut_minus")),
        ("cut_minus", "Expo minus cut [ch]", ("cut_baseline", "cut_plus")),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")

    for row_idx, (vary_col, xlabel, fix_cols) in enumerate(slices):
        mask = (
            np.isclose(summary_df[fix_cols[0]], resolved_cuts[fix_cols[0]])
            & np.isclose(summary_df[fix_cols[1]], resolved_cuts[fix_cols[1]])
        )
        sub = summary_df[mask].sort_values(vary_col)
        x = sub[vary_col].to_numpy(dtype=float)
        step = float(np.min(np.diff(x))) if len(x) > 1 else 1.0

        ax_mu, ax_sig = axes[row_idx, 0], axes[row_idx, 1]
        for p_idx, name in enumerate(parameter_names):
            offset = (p_idx - (len(parameter_names) - 1) / 2) * 0.03 * step
            ax_mu.errorbar(
                x + offset, sub[f"mu_{name}"], yerr=sub[f"err_mu_{name}"],
                fmt="o-", color=colors[p_idx % 10], label=name, capsize=3,
            )
            ax_sig.errorbar(
                x + offset, sub[f"sigma_{name}"], yerr=sub[f"err_sigma_{name}"],
                fmt="o-", color=colors[p_idx % 10], label=name, capsize=3,
            )

        fixed_str = f"{fix_cols[0]}={resolved_cuts[fix_cols[0]]:.0f} ch, {fix_cols[1]}={resolved_cuts[fix_cols[1]]:.0f} ch"
        ax_mu.axhline(0.0, color="black", linestyle="--")
        ax_mu.set_xlabel(xlabel)
        ax_mu.set_ylabel(r"Pull mean $\mu$")
        ax_mu.set_title(f"Pull mean vs {vary_col} ({fixed_str})")

        ax_sig.axhline(1.0, color="black", linestyle="--")
        ax_sig.set_xlabel(xlabel)
        ax_sig.set_ylabel(r"Pull width $\sigma$")
        ax_sig.set_title(f"Pull width vs {vary_col} ({fixed_str})")

        for ax in (ax_mu, ax_sig):
            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:.0f}" for v in x])
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, ncol=2)

    fig.suptitle("1D slices of pull stability across cuts", fontsize=13)
    _finalize_figure(fig, filepath=output_dir / "Pull_1D_Slices_vs_Cuts.pdf", show=show, save=save)