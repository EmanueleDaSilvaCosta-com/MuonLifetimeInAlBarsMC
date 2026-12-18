import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import csv
import sys
from Function import gaussian

'''def pull(B, dev, B_true, output_dr, show=False, save=False, name="x"):
    B = np.asarray(B, dtype=float)
    dev = np.asarray(dev, dtype=float)
    valid = np.isfinite(B) & np.isfinite(dev) & (dev > 0)
    if not np.any(valid):
        raise ValueError("Pull cannot be calculated: no finite values with a positive uncertainty.")
    pull_values = (B[valid] - B_true) / dev[valid]
    if pull_values.size < 2:
        raise ValueError("At least two valid fitted spectra are required for a pull distribution.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pull_values, bins=50, color="#2E86C1", histtype="stepfilled", alpha=0.8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Pull")
    ax.set_ylabel("Counts")
    ax.set_title(f"Pull distribution for {name} = {B_true:g}")

    p0 = [1.0, 0.0, 1.0]
    popt, pcov = curve_fit(gaussian, np.linspace(min(pull_values), max(pull_values), 100), np.histogram(pull_values, bins=100, range=(min(pull_values), max(pull_values)))[0], p0=p0)
    
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Pull_Plot_{name}_{B_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)    
    return pull_values, popt, pcov'''

'''def plot_distributions_comparison(results_p0, results_no_p0, true_values, output_dr, show=False, save=True):
    names = ["A", "B", r"$\tau$ (ADC)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, val_p0, val_no, val_true, name in zip(axes, results_p0, results_no_p0, true_values, names):
        val_p0 = np.asarray(val_p0, dtype=float)
        val_no = np.asarray(val_no, dtype=float)
        val_p0 = val_p0[np.isfinite(val_p0)]
        val_no = val_no[np.isfinite(val_no)]

        ax.hist(val_p0, bins=30, color="#084A8D", histtype="stepfilled", alpha=0.65, label="With p0")
        ax.hist(val_no, bins=30, color="#C31010", histtype="stepfilled", alpha=0.55, label="No p0")
        ax.axvline(val_true, color="black", linestyle="--", linewidth=1.5, label=f"True = {val_true:g}")

        ax.set_yscale("log")  # togli questa riga se preferisci la scala lineare
        ax.set_xlabel(name)
        ax.set_ylabel("Counts")
        ax.set_title(f"{name} distribution")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Fitted Parameter Distributions: With vs Without Initial Guess")
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / "Distributions_Comparison_p0_vs_nop0.png", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)'''

par = [11.79562121, 32.24314789]
delay = 2000
tau = [800, 2200] #ns

def exponential(x, A, tau, B):
    return A * np.exp(-x / tau) + B

def ADC_to_ns(adc):
    return adc * par[0] + par[1]

def save_results_to_csv(results_list, filepath):
    if not results_list:
        print("No data to save.")
        return
    
    headers = results_list[0].keys()
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(results_list)
        
    print(f"\nResults saved successfully to: {filepath}")

#Serve per calcolare il numero di fit convergenti e la percentuale di convergenza
def convergence_rate(A, B, tau_adc, A_true, B_true, tau_true, n_total, rel_tol=0.20):
    ok = (
        (np.abs(A - A_true) / A_true < rel_tol)
        & (np.abs(B - B_true) / B_true < rel_tol)
        & (np.abs(tau_adc - tau_true) / tau_true < rel_tol)
    )
    n_conv = int(np.sum(ok))
    return n_conv, 100.0 * n_conv / n_total

#Serve per fare il fit esponenziale sui dati di uno spettro
def _fit_spectrum(data, ch_min, ch_max, cut=None, initial_guess=True):
    counts = np.maximum(np.asarray(data, dtype=float), 0)
    channels = np.arange(len(counts), dtype=float) + 0.5
    roi = (channels >= ch_min) & (channels < ch_max)
    x_roi = channels[roi]
    y_roi = counts[roi]
    chi2_history=[]

    if initial_guess:
        if cut is None:
            cut = 5 * tau[1] / par[0]

        BG_zone = (x_roi > cut)
        if not np.any(BG_zone):
            BG = np.mean(y_roi[int(0.9 * len(y_roi)):])
        else:
            BG = np.mean(y_roi[BG_zone])

        y_exp = y_roi - BG
        valid = (y_exp > 0) & (x_roi < cut) & (x_roi > 5 * tau[0] / par[0])
        if np.count_nonzero(valid) < 2:
            raise ValueError("The selected range contains fewer than two positive bins.")

        slope, intercept = np.polyfit(x_roi[valid], np.log(y_exp[valid]), 1)
        if slope >= 0:
            raise ValueError("The selected range does not have a decreasing exponential slope.")

        popt_in = [np.exp(intercept), -1.0 / slope, BG]
        sigma_in = np.sqrt(np.maximum(y_roi, 1.0))
        popt, pcov = curve_fit(exponential, x_roi, y_roi, p0=popt_in, sigma=sigma_in, absolute_sigma=True, bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]), maxfev=10000,)
        y_model = exponential(x_roi, *popt)
        ndof = len(x_roi) - len(popt)
        chi2_history.append(np.sum(((y_roi - y_model) / sigma_in) ** 2) / ndof)

        for _ in range(3):
            sigma = np.sqrt(np.maximum(exponential(x_roi, *popt), 1.0))
            popt, pcov = curve_fit(exponential, x_roi, y_roi, p0=popt_in, sigma=sigma, absolute_sigma=True, bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]), maxfev=10000,)
            y_model = exponential(x_roi, *popt)
            #sigma_eval = np.sqrt(np.maximum(y_model, 1.0))
            chi2_history.append(np.sum(((y_roi - y_model) / sigma) ** 2) / ndof)
    else:
        sigma = np.sqrt(np.maximum(y_roi, 1.0))
        popt, pcov = curve_fit(exponential, x_roi, y_roi, sigma=sigma, absolute_sigma=True, bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]), maxfev=10000,)
        y_model = exponential(x_roi, *popt)
        ndof = len(x_roi) - len(popt)
        chi2_history.append(np.sum(((y_roi - y_model) / sigma) ** 2) / ndof)
        for _ in range(3):
            sigma = np.sqrt(np.maximum(exponential(x_roi, *popt), 1.0))
            popt, pcov = curve_fit(exponential, x_roi, y_roi, sigma=sigma, absolute_sigma=True, bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]), maxfev=10000,)
            y_model = exponential(x_roi, *popt)
            #sigma_eval = np.sqrt(np.maximum(y_model, 1.0))
            chi2_history.append(np.sum(((y_roi - y_model) / sigma) ** 2) / ndof)

    errors = np.sqrt(np.diag(pcov))
    if not np.all(np.isfinite(errors)) or popt[1] <= 0:
        raise ValueError("The exponential fit returned invalid parameters.")

    #y_model = exponential(x_roi, *popt)
    #sigma = np.sqrt(np.maximum(exponential(x_roi, *popt), 1.0))
    #ndof = len(x_roi) - len(popt)
    #chi2_red = np.sum(((y_roi - y_model) / sigma) ** 2) / ndof

    return channels, counts, popt, pcov, chi2_history

#Serve per fare il plot del primo fit eseguito
def _plot_first_fit(first_fit, ch_min, ch_max, output_path, title):
    channels, counts, popt, pcov, chi2_red = first_fit
    errors = np.sqrt(np.diag(pcov))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.step(channels, counts, where="mid", color="#084A8D", linewidth=1, label="Spectrum")
    x_fit = np.linspace(ch_min, ch_max, 500)
    ax.plot(
        x_fit,
        exponential(x_fit, *popt),
        color="#E74C3C",
        linewidth=2,
        label=(
            rf"Fit: $A e^{{-x/\tau}} + B$, "
            "\n"
            rf"$\tau={popt[1]*par[0]:.2f}\pm{errors[1]*par[0]:.2f}$ ns, "
            rf"$\tau={popt[1]:.2f}\pm{errors[1]:.2f}$ channels, "
            "\n"
            rf"$A={popt[0]:.2f}\pm{errors[0]:.2f}$, $B={popt[2]:.2f}\pm{errors[2]:.2f}$"
            "\n"
            rf"$\chi^2/\mathrm{{ndof}}={chi2_red:.2f}$"
        ),
    )
    ax.axvline(ch_min, color="gray", linestyle="--", label=f"ch_min = {ch_min}")
    ax.axvline(ch_max, color="gray", linestyle="--", label=f"ch_max = {ch_max}")

    ax.set_xlim(0, ch_max)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

#Serve per fare il fit esponenziale su tutti gli spettri e salvare i risultati
def fit_spectra(spectra, ch_min, ch_max, cut=None, first_plot_path=None, title="Exponential Fit", save_first_plot=False, initial_guess=True):
    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[0] == 0:
        raise ValueError("spectra must be a non-empty 2D array.")
    if ch_min < 0 or ch_max <= ch_min or ch_max > spectra.shape[1]:
        raise ValueError("The channel range must satisfy 0 <= ch_min < ch_max <= no_channels.")
    if cut is not None and (cut <= ch_min or cut >= ch_max):
        raise ValueError("The cut must satisfy ch_min < cut < ch_max.")

    A_values = []
    err_A=[]
    B_values = []
    err_B=[]
    tau_ns_values = []
    err_tau_ns_values = []
    tau_adc_values = []
    err_tau_adc_values = []
    chi2_red_values = []
    chi2_history_values = []
    first_fit = None

    for data in spectra:
        try:
            current_fit = _fit_spectrum(data, ch_min, ch_max, cut, initial_guess)
        except (RuntimeError, ValueError) as error:
            print(f"Exponential fit skipped: {error}")
            continue

        channels, counts, popt, pcov, chi2_history = current_fit
        A_values.append(popt[0])
        err_A.append(np.sqrt(pcov[0, 0]))
        B_values.append(popt[2])
        err_B.append(np.sqrt(pcov[2, 2]))
        tau_adc = popt[1]
        err_tau_adc = np.sqrt(pcov[1, 1])
        tau_adc_values.append(tau_adc)
        err_tau_adc_values.append(err_tau_adc)
        tau_ns_values.append(par[0] * tau_adc)
        err_tau_ns_values.append(par[0] * err_tau_adc)
        chi2_red_values.append(chi2_history[-1])
        chi2_history_values.append(chi2_history)
        if first_fit is None:
            first_fit = (channels, counts, popt, pcov, chi2_history[-1])

    if first_fit is None:
        raise RuntimeError("The exponential fit failed for every spectrum.")
    if first_plot_path is not None and save_first_plot is True:
        _plot_first_fit(first_fit, ch_min, ch_max, first_plot_path, title)

    return (
        np.asarray(A_values),
        np.asarray(err_A),
        np.asarray(B_values),
        np.asarray(err_B),
        np.asarray(tau_ns_values),
        np.asarray(err_tau_ns_values),
        np.asarray(tau_adc_values),
        np.asarray(err_tau_adc_values),
        np.asarray(chi2_red_values),
        chi2_history_values,
        first_fit,
    )

#Serve per fare il plot delle distribuzioni dei valori fitted e dei loro errori
def plot_distributions(x, err_x, x_true, output_dr, show=False, save=False, name="x"):
    """Plot the fitted values and their fit uncertainties."""
    x = np.asarray(x, dtype=float)
    err_x = np.asarray(err_x, dtype=float)
    valid_x = np.isfinite(x)
    valid_errors = np.isfinite(err_x) & (err_x >= 0)
    if not np.any(valid_x) or not np.any(valid_errors):
        raise ValueError("Cannot plot distributions: no finite values were fitted.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(x[valid_x], bins=30, color="#084A8D", histtype="stepfilled", alpha=0.8)
    ax[0].set_xlabel(r"Fitted value")
    ax[0].set_ylabel("Counts")
    ax[0].set_title(f"Fitted {name} distribution")
    ax[0].grid(alpha=0.25)

    ax[1].hist(err_x[valid_errors], bins=30, color="#E67E22",histtype="stepfilled", alpha=0.8)
    ax[1].set_xlabel(r"Fit uncertainty on fitted value")
    ax[1].set_ylabel("Counts")
    ax[1].set_title(f"Fitted {name} uncertainty distribution")
    ax[1].grid(alpha=0.25)

    fig.suptitle(f"Fit distributions for {name} = {x_true:g}")
    fig.tight_layout()
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"{name}_Distributions_{x_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

#Serve per fare il plot della distribuzione dei pull
def pull(B, dev, B_true, output_dr, show=False, save=False, name="x"):
    B = np.asarray(B, dtype=float)
    dev = np.asarray(dev, dtype=float)
    valid = np.isfinite(B) & np.isfinite(dev) & (dev > 0)
    if not np.any(valid):
        raise ValueError("Pull cannot be calculated: no finite values with a positive uncertainty.")
    pull_values = (B[valid] - B_true) / dev[valid]
    n = pull_values.size
    if n < 2:
        raise ValueError("At least two valid fitted spectra are required for a pull distribution.")

    mu = np.mean(pull_values)
    sigma = np.std(pull_values, ddof=1)
    err_mu = sigma / np.sqrt(n)
    err_sigma = sigma / np.sqrt(2 * (n - 1))

    n_bins = 30
    counts, bin_edges = np.histogram(pull_values, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mask = counts > 0

    fit_ok = True
    p0 = [np.max(counts), mu, sigma]
    try:
        popt, pcov = curve_fit(gaussian, bin_centers[mask], counts[mask], p0=p0, sigma=np.sqrt(counts[mask]), absolute_sigma=True, bounds=([0.0, -np.inf, 1e-6], [np.inf, np.inf, np.inf]),)
        perr = np.sqrt(np.diag(pcov))
    except RuntimeError:
        print(f"Gaussian fit failed for {name}, using unbinned stats only.")
        popt = np.array([np.nan, np.nan, np.nan])
        pcov = np.full((3, 3), np.nan)
        perr = np.array([np.nan, np.nan, np.nan])
        fit_ok = False
    

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pull_values, bins=bin_edges, color="#2E86C1", histtype="stepfilled", alpha=0.7, label="Pull")
    x_fit = np.linspace(bin_edges[0], bin_edges[-1], 300)
    if fit_ok:
        ax.plot(x_fit, gaussian(x_fit, *popt), color="#E74C3C", linewidth=2,
            label=(
            rf"Binned fit: $\mu={popt[1]:.2f}\pm{perr[1]:.2f}$, $\sigma={popt[2]:.2f}\pm{perr[2]:.2f}$"
            "\n"
            rf"Unbinned: $\mu={mu:.2f}\pm{err_mu:.2f}$, $\sigma={sigma:.2f}\pm{err_sigma:.2f}$"
            ),
        )
    else:
        ax.axvline(mu, color="#E74C3C", linestyle="--", linewidth=2,
            label=(
            rf"Unbinned: $\mu={mu:.2f}\pm{err_mu:.2f}$, $\sigma={sigma:.2f}\pm{err_sigma:.2f}$"
            ),
        )    
    ax.grid(alpha=0.3)
    ax.set_xlabel("Pull")
    ax.set_ylabel("Counts")
    ax.set_title(f"Pull distribution for {name} = {B_true:g}")
    ax.legend()
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Pull_Plot_{name}_{B_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return pull_values, popt, pcov, mu, err_mu, sigma, err_sigma

#Serve per fare il plot del confronto tra i fit con e senza p0
def plot_fit_comparison(fit_with_p0, fit_no_p0, ch_min, ch_max, output_path):
    channels, counts, popt_p0, pcov_p0, _ = fit_with_p0
    _, _, popt_no, pcov_no, _ = fit_no_p0
    err_p0 = np.sqrt(np.diag(pcov_p0))
    err_no = np.sqrt(np.diag(pcov_no))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.step(channels, counts, where="mid", color="#084A8D", linewidth=1, alpha=0.8, label="Spectrum")

    x_fit = np.linspace(ch_min, ch_max, 500)
    ax.plot(
        x_fit,
        exponential(x_fit, *popt_p0),
        color="#E74C3C",
        linewidth=2,
        label=(
            rf"With initial guess: $\tau={popt_p0[1]:.2f}\pm{err_p0[1]:.2f}$ ch, "
            f"A={popt_p0[0]:.1f}, B={popt_p0[2]:.2f}"
        ),
    )
    ax.plot(
        x_fit,
        exponential(x_fit, *popt_no),
        color="#F39C12",
        linestyle="--",
        linewidth=2,
        label=(
            rf"No initial guess: $\tau={popt_no[1]:.2f}\pm{err_no[1]:.2f}$ ch, "
            f"A={popt_no[0]:.1f}, B={popt_no[2]:.2f}"
        ),
    )

    ax.axvline(ch_min, color="gray", linestyle="--", label=f"ch_min = {ch_min}")
    ax.set_xlim(0, ch_max)
    ax.set_yscale("log")  # togli questa riga se preferisci scala lineare
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.set_title("Exponential Fit Comparison (With vs Without Initial Guess)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

#Serve per fare il plot del confronto tra le distribuzioni dei valori fitted e dei loro errori con e senza p0
def plot_distributions_comparison(results_p0, errors_p0, results_no_p0, errors_no_p0, true_values, output_dr, show=False, save=True, log_y=True,):
    names = ["A", "B", r"$\tau$ (ADC)"]
    err_names = [r"$\sigma_A$", r"$\sigma_B$", r"$\sigma_\tau$ (ADC)"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    for col in range(3):
        ax_val = axes[0, col]
        val_p0 = np.asarray(results_p0[col], dtype=float)
        val_no = np.asarray(results_no_p0[col], dtype=float)
        val_p0 = val_p0[np.isfinite(val_p0)]
        val_no = val_no[np.isfinite(val_no)]

        x_min = min(np.min(val_p0), np.min(val_no))
        x_max = max(np.max(val_p0), np.max(val_no))
        bins = np.linspace(x_min, x_max, 100)

        ax_val.hist(val_p0, bins=bins, color="#084A8D", histtype="stepfilled", alpha=0.75, label="With p0", zorder=2)
        ax_val.hist(val_no, bins=bins, color="#E74C3C", histtype="stepfilled", alpha=0.55, label="No p0", zorder=3)
        ax_val.axvline(true_values[col], color="black", linestyle="--", linewidth=1.2, label=f"True = {true_values[col]:g}", zorder=4)

        if log_y:
            ax_val.set_yscale("log")
        ax_val.set_xlabel(names[col])
        ax_val.set_ylabel("Counts")
        ax_val.set_title(f"Fitted {names[col]}")
        ax_val.grid(alpha=0.25)
        ax_val.legend(fontsize=8)

        ax_err = axes[1, col]
        err_p0 = np.asarray(errors_p0[col], dtype=float)
        err_no = np.asarray(errors_no_p0[col], dtype=float)
        err_p0 = err_p0[np.isfinite(err_p0) & (err_p0 >= 0)]
        err_no = err_no[np.isfinite(err_no) & (err_no >= 0)]

        p0_max = np.max(err_p0)
        no_max = np.max(err_no)

        if no_max > 5.0 * p0_max:
            x_max = p0_max * 1.5
            n_overflow = int(np.sum(err_no > x_max))
            bins = np.linspace(0.0, x_max, 31)
            ax_err.hist(err_p0, bins=bins, color="#084A8D", histtype="stepfilled", alpha=0.65, label="With p0", zorder=2,)
            ax_err.hist(err_no[err_no <= x_max], bins=bins, color="#E74C3C", histtype="stepfilled", alpha=0.55, label=f"No p0. \n Counts > x_max: ({n_overflow} > {x_max:.1f})", zorder=3,)
        else:
            x_min = min(np.min(err_p0), np.min(err_no))
            x_max = max(p0_max, no_max)
            bins = np.linspace(x_min, x_max, 31)
            ax_err.hist(err_p0, bins=bins, color="#084A8D", histtype="stepfilled", alpha=0.65, label="With p0", zorder=2,)
            ax_err.hist(err_no, bins=bins, color="#E74C3C", histtype="stepfilled", alpha=0.55, label="No p0", zorder=3,)

        if log_y:
            ax_err.set_yscale("log")

        ax_err.set_xlabel(err_names[col])
        ax_err.set_ylabel("Counts")
        ax_err.set_title(f"Uncertainty on {names[col]}")
        ax_err.grid(alpha=0.25)
        ax_err.legend(fontsize=8, loc="upper right")

    fig.suptitle("Fitted Parameters and Uncertainties: With vs Without Initial Guess", fontsize=13)
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / "Distributions_Comparison_p0_vs_nop0.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

#Serve per fare il plot del pull in funzione del cut
def plot_pull_vs_cut(n_tau_list, pull_stats, output_dr, show=False, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"tau": "#084A8D", "A": "#E74C3C", "B": "#27AE60"}
    offsets = {"tau": -0.08, "A": 0.0, "B": 0.08} 
    x = np.asarray(n_tau_list, dtype=float)

    for key, (mu, err_mu, sig, err_sig) in pull_stats.items():
        axes[0].errorbar(x + offsets[key], mu, yerr=err_mu, fmt="o-", color=colors[key], capsize=3, label=key, alpha=0.85,)
        axes[1].errorbar(x + offsets[key], sig, yerr=err_sig, fmt="o-", color=colors[key], capsize=3, label=key, alpha=0.85,)

    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_xlabel(r"Baseline cut ($n \cdot \tau_+$)")
    axes[0].set_ylabel(r"Pull $\mu$")
    axes[0].set_title("Pull Mean vs Baseline Cut")
    axes[0].set_ylim(-0.5, 0.5)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel(r"Baseline cut ($n \cdot \tau_+$)")
    axes[1].set_ylabel(r"Pull $\sigma$")
    axes[1].set_title("Pull Std Dev vs Baseline Cut")
    axes[1].set_ylim(0.5, 1.5)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / "Pull_vs_BaselineCut.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

#Serve per fare il plot della distribuzione dei chi2 ridotti
def plot_chi2_red(chi2_red, ndof, output_dr, name="", show=False, save=True):
    chi2_red = np.asarray(chi2_red, dtype=float)
    chi2_red = chi2_red[np.isfinite(chi2_red)]

    mean_val = np.mean(chi2_red)
    std_val = np.std(chi2_red, ddof=1)
    expected_std = np.sqrt(2.0 / ndof)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(chi2_red, bins=30, color="#27AE60", histtype="stepfilled", alpha=0.75, label="Fits")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.5, label="Expected = 1.0")
    ax.plot(
        [], [], " ", 
        label=f"Mean = {mean_val:.3f}\n" 
            rf"Std = {std_val:.3f} (expected $\approx {expected_std:.3f}$)",)
    ax.set_xlabel(r"$\chi^2 / \mathrm{ndof}$")
    ax.set_ylabel("Counts")
    ax.set_title(f"Reduced Chi-Square Distribution {name}".strip())
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Chi2_red_{name}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)  

#Serve per calcolare e stampare le correlazioni tra i parametri fitted
def analyze_correlations(A, tau_adc, B, pcov_fit, output_dr, show=False, save=True):
    A = np.asarray(A, dtype=float)
    tau_adc = np.asarray(tau_adc, dtype=float)
    B = np.asarray(B, dtype=float)

    corr_mc = np.corrcoef([A, tau_adc, B])

    sigmas = np.sqrt(np.diag(pcov_fit))
    corr_fit = pcov_fit / np.outer(sigmas, sigmas)

    labels = ["A", "tau (ADC)", "B"]
    print("\n--- Correlation Matrix (A, tau, B) ---")
    print("From 1000 MC spectra:")
    print(np.round(corr_mc, 3))
    print("Estimated from pcov (single fit):")
    print(np.round(corr_fit, 3))

    pairs = [
        (tau_adc, A, r"$\tau$ (ADC)", "A", corr_mc[1, 0], corr_fit[1, 0]),
        (tau_adc, B, r"$\tau$ (ADC)", "B", corr_mc[1, 2], corr_fit[1, 2]),
        (B, A, "B", "A", corr_mc[2, 0], corr_fit[2, 0]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (x, y, xlabel, ylabel, r_mc, r_fit) in zip(axes, pairs):
        ax.scatter(x, y, s=10, alpha=0.4, color="#084A8D")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(rf"{ylabel} vs {xlabel}" + "\n" + rf"$\rho_{{MC}}={r_mc:.3f}$, $\rho_{{fit}}={r_fit:.3f}$")
        ax.grid(alpha=0.25)

    fig.suptitle("Parameter Correlations (1000 MC Spectra)", fontsize=13)
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / "Parameter_Correlations.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return corr_mc, corr_fit


def plot_chi2_convergence(chi2_history, ndof, output_dr, name="", show=False, save=True):
    chi2_history = np.asarray(chi2_history, dtype=float)
    expected_std = np.sqrt(2.0 / ndof)
    titles = [
        "Iter 0: Neyman ($\\sigma = \\sqrt{y_i}$)",
        "Iter 1: Pearson ($\\sigma = \\sqrt{f_i}$)",
        "Iter 2: Pearson ($\\sigma = \\sqrt{f_i}$)",
        "Iter 3: Pearson ($\\sigma = \\sqrt{f_i}$)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, ax in enumerate(axes.flat):
        vals = chi2_history[:, i]
        vals = vals[np.isfinite(vals)]
        mean_val = np.mean(vals)
        std_val = np.std(vals, ddof=1)

        ax.hist(vals, bins=50, color="#27AE60" if i > 0 else "#E74C3C", histtype="stepfilled", alpha=0.75)
        #ax.hist(vals, bins=50, color= "#E74C3C", histtype="stepfilled", alpha=0.75)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.5, label="Expected = 1.0")
        ax.plot([], [], " ", label=f"Mean = {mean_val:.3f}\nStd = {std_val:.3f} (exp $\\approx {expected_std:.3f}$)")
        ax.set_xlabel(r"$\chi^2 / \mathrm{dof}$")
        ax.set_ylabel("Counts")
        ax.set_title(titles[i])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    fig.suptitle(f"Reduced Chi-Square Convergence {name}".strip(), fontsize=13)
    fig.tight_layout()
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Chi2_convergence_{name}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)