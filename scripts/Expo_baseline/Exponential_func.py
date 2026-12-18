import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import csv

from Function import exponential

par = [11.79562121, 32.24314789]
delay = 2000

def ns_to_ADC(t):
    return (t + delay - par[1]) / par[0]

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

def _fit_spectrum(data, bg_per_bin, ch_min, ch_max):
    counts = np.maximum(np.asarray(data, dtype=float) - bg_per_bin, 0)
    channels = np.arange(len(counts), dtype=float)
    roi = (channels >= ch_min) & (channels < ch_max)
    x_roi = channels[roi]
    y_roi = counts[roi]
    positive = y_roi > 0
    if np.count_nonzero(positive) < 2:
        raise ValueError("The selected range contains fewer than two positive bins.")

    slope, intercept = np.polyfit(x_roi[positive], np.log(y_roi[positive]), 1)
    if slope >= 0:
        raise ValueError("The selected range does not have a decreasing exponential slope.")

    p0 = [np.exp(intercept), -1.0 / slope]
    sigma = np.sqrt(np.maximum(exponential(x_roi, *p0), 1.0))
    popt, pcov = curve_fit(exponential, x_roi, y_roi, p0=p0, sigma=sigma, absolute_sigma=True, bounds=([0.0, np.finfo(float).eps], [np.inf, np.inf]), maxfev=10000,)
    errors = np.sqrt(np.diag(pcov))
    if not np.all(np.isfinite(errors)) or popt[1] <= 0:
        raise ValueError("The exponential fit returned invalid parameters.")
    return channels, counts, popt, pcov


def _plot_first_fit(first_fit, ch_min, ch_max, output_path, title):
    channels, counts, popt, pcov = first_fit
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
            rf"Fit: $A e^{{-x/\tau}}$, "
            rf"$\tau={popt[1]*par[0]:.2f}\pm{errors[1]*par[0]:.2f}$ ns, "
            rf"$\tau={popt[1]:.2f}\pm{errors[1]:.2f}$ channels"
        ),
    )
    ax.axvline(ch_max, color="gray", linestyle="--", label=f"ch_max = {ch_max}")
    ax.axvline(ch_min, color="gray", linestyle="--", label=f"ch_min = {ch_min}")
    ax.set_xlim(0, ch_max)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def fit_spectra(spectra, bg_per_bin, ch_min, ch_max, first_plot_path=None, title="Exponential Fit", save_first_plot=False):
    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[0] == 0:
        raise ValueError("spectra must be a non-empty 2D array.")
    if ch_min < 0 or ch_max <= ch_min or ch_max > spectra.shape[1]:
        raise ValueError("The channel range must satisfy 0 <= ch_min < ch_max <= no_channels.")

    tau_ns_values = []
    err_tau_ns_values = []
    tau_adc_values = []
    err_tau_adc_values = []
    first_fit = None

    for data in spectra:
        try:
            current_fit = _fit_spectrum(data, bg_per_bin, ch_min, ch_max)
        except (RuntimeError, ValueError) as error:
            print(f"Exponential fit skipped: {error}")
            continue

        _, _, popt, pcov = current_fit
        tau_adc = popt[1]
        err_tau_adc = np.sqrt(pcov[1, 1])
        tau_adc_values.append(tau_adc)
        err_tau_adc_values.append(err_tau_adc)
        tau_ns_values.append(par[0] * tau_adc)
        err_tau_ns_values.append(par[0] * err_tau_adc)
        if first_fit is None:
            first_fit = current_fit

    if first_fit is None:
        raise RuntimeError("The exponential fit failed for every spectrum.")
    if first_plot_path is not None and save_first_plot is True:
        _plot_first_fit(first_fit, ch_min, ch_max, first_plot_path, title)

    return (
        np.asarray(tau_ns_values),
        np.asarray(err_tau_ns_values),
        np.asarray(tau_adc_values),
        np.asarray(err_tau_adc_values),
        first_fit,
    )


def plot_tau_distributions(tau_ns, err_tau_ns, tau_true_ns, output_dr, show=False, save=False):
    """Plot the fitted tau values and their fit uncertainties for one true tau."""
    tau_ns = np.asarray(tau_ns, dtype=float)
    err_tau_ns = np.asarray(err_tau_ns, dtype=float)
    valid_tau = np.isfinite(tau_ns)
    valid_errors = np.isfinite(err_tau_ns) & (err_tau_ns >= 0)
    if not np.any(valid_tau) or not np.any(valid_errors):
        raise ValueError("Cannot plot tau distributions: no finite values were fitted.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(tau_ns[valid_tau], bins=30, color="#084A8D", histtype="stepfilled", alpha=0.8)
    ax[0].set_xlabel(r"Fitted $\tau$ (ns)")
    ax[0].set_ylabel("Counts")
    ax[0].set_title("Fitted tau distribution")
    ax[0].grid(alpha=0.25)

    ax[1].hist(err_tau_ns[valid_errors], bins=30, color="#E67E22",histtype="stepfilled", alpha=0.8)
    ax[1].set_xlabel(r"Fit uncertainty on $\tau$ (ns)")
    ax[1].set_ylabel("Counts")
    ax[1].set_title("Tau uncertainty distribution")
    ax[1].grid(alpha=0.25)

    fig.suptitle(f"Fit distributions for true tau={tau_true_ns:g} ns")
    fig.tight_layout()
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Tau_Distributions_{tau_true_ns:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_tau_error_distribution_vs_cut(cut_values, mean_errors, std_errors, tau_true_ns, cut_label, output_dr, show=False, save=False, ):
    """Plot the mean and spread of fitted tau uncertainties versus an active cut."""
    cut_values = np.asarray(cut_values, dtype=float)
    mean_errors = np.asarray(mean_errors, dtype=float)
    std_errors = np.asarray(std_errors, dtype=float)
    valid = np.isfinite(cut_values) & np.isfinite(mean_errors) & np.isfinite(std_errors)
    if not np.any(valid):
        raise ValueError("Cannot plot tau uncertainty versus cut: no finite values.")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(cut_values[valid], mean_errors[valid], yerr=std_errors[valid], marker="o", capsize=3, color="#8E44AD", label="Mean uncertainty +/- standard deviation",)
    ax.set_xlabel(f"{cut_label} (channels)")
    ax.set_ylabel(r"Uncertainty on fitted $\tau$ (ns)")
    ax.set_title(f"Tau uncertainty versus {cut_label} for true tau={tau_true_ns:g} ns")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Tau_Uncertainty_{cut_label}_{tau_true_ns:g}.pdf", dpi=300,)
    if show:
        plt.show()
    else:
        plt.close(fig)


def pull(B, dev, B_true, output_dr, show=False, save=False):
    B = np.asarray(B, dtype=float)
    dev = np.asarray(dev, dtype=float)
    valid = np.isfinite(B) & np.isfinite(dev) & (dev > 0)
    if not np.any(valid):
        raise ValueError("Pull cannot be calculated: no finite values with a positive uncertainty.")
    pull_values = (B[valid] - B_true) / dev[valid]
    if pull_values.size < 2:
        raise ValueError("At least two valid fitted spectra are required for a pull distribution.")

    fig, ax = plt.subplots(figsize=(8, 4))
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Pull_Plot_{B_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return pull_values


def plot_pull(pull_mean, pull_stds, tau_tried, tau_true, output_dr, show=False, save=False):
    fig, ax = plt.subplots(1,2,figsize=(8, 4))
    ax[0].scatter(tau_tried, pull_mean, alpha=0.5, label="Pull Means")
    ax[0].set_xlabel("tau_tried (ns)")
    ax[0].set_ylabel("Pull")
    ax[0].legend()

    ax[1].scatter(tau_tried, pull_stds, alpha=0.5, label="Pull Std Dev")
    ax[1].set_xlabel("tau_tried (ns)")
    ax[1].set_ylabel("Pull Std Dev")

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Pull_Plot_{tau_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_cut(pull_mean_min, pull_mean_max, pull_mean_err_max, pull_mean_err_min, pull_stds_min, pull_stds_max, cut_min, cut_max, tau_true, output_dr, show=False, save=False):
    fig, ax = plt.subplots(1,2,figsize=(8, 4))
    if len(cut_min) and len(pull_mean_min):
        ax[0].plot(cut_min, pull_mean_min, alpha=0.5, label="Pull Means (Min)", marker='o', color='blue')
        if len(pull_mean_err_min) == len(pull_mean_min):
            ax[0].errorbar(cut_min, pull_mean_min, yerr=pull_mean_err_min, fmt='o', color='blue', alpha=0.5, capsize=3)
    if len(cut_max) and len(pull_mean_max):
        ax[0].plot(cut_max, pull_mean_max, alpha=0.5, label="Pull Means (Max)", marker='o', color='orange')
        if len(pull_mean_err_max) == len(pull_mean_max):
            ax[0].errorbar(cut_max, pull_mean_max, yerr=pull_mean_err_max, fmt='o', color='orange', alpha=0.5, capsize=3)
    ax[0].set_xlabel("cut (channels)")
    ax[0].set_ylabel("Pull")
    if ax[0].lines:
        ax[0].legend()

    if len(cut_min) and len(pull_stds_min):
        ax[1].plot(cut_min, pull_stds_min, alpha=0.5, label="Pull Std Dev (Min)", marker='o', color='blue')
    if len(cut_max) and len(pull_stds_max):
        ax[1].plot(cut_max, pull_stds_max, alpha=0.5, label="Pull Std Dev (Max)", marker='o', color='orange')
    ax[1].set_xlabel("cut (channels)")
    ax[1].set_ylabel("Pull Std Dev")
    all_stds = list(pull_stds_min) + list(pull_stds_max)
    if all_stds:
        ax[1].set_yticks(np.arange(0, max(all_stds) + 1, 1))
        ax[1].legend()

    fig.suptitle(f"Pull vs Cut for tau_true={tau_true:g} ns")
    fig.tight_layout()

    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Pull_Plot_{tau_true:g}_Cut.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_tau_error_vs_cut(tau_stds_min, tau_stds_max, cut_min, cut_max, tau_true, output_dr, show=False, save=False):
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    
    ax[0].plot(cut_min, tau_stds_min, marker='o', color='red', label="Std Dev of fitted tau")
    ax[0].set_xlabel("ch_min (channels)")
    ax[0].set_ylabel(r"$\sigma_\tau$ (ns)")
    ax[0].set_title("Error vs Lower Cut")
    ax[0].grid(alpha=0.3)
    ax[0].legend()

    ax[1].plot(cut_max, tau_stds_max, marker='o', color='green', label="Std Dev of fitted tau")
    ax[1].set_xlabel("ch_max (channels)")
    ax[1].set_ylabel(r"$\sigma_\tau$ (ns)")
    ax[1].set_title("Error vs Upper Cut")
    ax[1].grid(alpha=0.3)
    ax[1].legend()
    
    fig.suptitle(f"Fitted Tau Uncertainty vs Cut for tau_true={tau_true:g} ns")
    fig.tight_layout()
    
    if save:
        os.makedirs(output_dr, exist_ok=True)
        fig.savefig(output_dr / f"Tau_Error_vs_Cut_{tau_true:g}.pdf", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)