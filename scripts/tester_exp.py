import subprocess
from pathlib import Path
import shutil

import random

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

cal = [11.79562121, 32.24314789]

def exponential(x, a, b):
    return a * np.exp(-b * x)

ROOT = Path(__file__).resolve().parent.parent
exe = ROOT / "build" / "exponential"
no_channels = 2048  # number of channels in the spectrum
entries = int(1e5)  # number of entries in the spectrum
taus = np.arange(600, 2400, 100)
taus = taus / cal[1]
no_spectra = 1000   # number of spectra to generate

data_dir = ROOT / "data"
spectra_dir = data_dir / "exponential_spectra"
log_dir = data_dir / f"log"
shutil.rmtree(log_dir, ignore_errors=True)
log_dir.mkdir(parents=True, exist_ok=True)

def test_exponential(tau):
    print("----- Generating spectra -----")
    spectra_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(exe), str(no_channels), str(entries), str(tau), str(no_spectra), str(spectra_dir)],
        check=True,
    )

    print("----- Load all spectra into RAM -----")
    spectra = np.zeros((no_spectra, no_channels), dtype=np.uint32)
    for i in range(no_spectra):
        file_path = spectra_dir / f"spectrum{i}.bin"
        spectra[i] = np.fromfile(file_path, dtype="<u4")
    print("DONE")

    fitted_taus = []
    err_fitted_taus = []

    for i in range(no_spectra):
        x = np.arange(no_channels)
        y = spectra[i]
        popt, pcov = curve_fit(exponential, x, y, p0=(entries / 1000, 1 / tau))
        fitted_taus.append(1 / popt[1])
        err_fitted_taus.append(np.sqrt(pcov[1, 1]) / popt[1] ** 2)

    pull = (np.asarray(fitted_taus) - tau) / np.asarray(err_fitted_taus)
    fitted_taus = np.asarray(fitted_taus) * cal[1]
    err_fitted_taus = np.asarray(err_fitted_taus) * cal[1]

    plt.hist(pull, bins=30)
    plt.xlabel("Pull")
    plt.ylabel("Counts")
    plt.savefig(log_dir / f"pull_{tau * cal[1]:.2f}.png")
    plt.close()

    plt.hist(fitted_taus, bins=30)
    plt.xlabel("Fitted Tau [ns]")
    plt.ylabel("Counts")
    plt.savefig(log_dir / f"tau_{tau * cal[1]:.2f}.png")
    plt.close()

    return np.mean(fitted_taus), np.std(fitted_taus), np.mean(pull), np.std(pull)

fitted_tau = []
std_fitted_tau = []
pull = []
std_pull = []
for tau in taus:
    ft, std_ft, p, std_p = test_exponential(tau)
    fitted_tau.append(ft)
    std_fitted_tau.append(std_ft)
    pull.append(p)
    std_pull.append(std_p)

plt.errorbar(taus * cal[1], fitted_tau, yerr=std_fitted_tau, capsize=5, fmt="o-")
plt.xlabel("True Tau [ns]")
plt.ylabel("Mean of Fitted Tau [ns]")
plt.savefig(log_dir / "mean_fitted_tau.png")
plt.close()

plt.errorbar(taus * cal[1], pull, yerr=std_pull, capsize=5, fmt="o-")
plt.xlabel("True Tau [ns]")
plt.ylabel("Pull")
plt.savefig(log_dir / "mean_pull.png")
plt.close()