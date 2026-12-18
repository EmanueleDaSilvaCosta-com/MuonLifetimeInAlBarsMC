import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import Expo_Baseline_func as eB

#ch_min = 0
ch_min = int(np.ceil(5 * eB.tau[0] / eB.par[0]))

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
output_dr = ROOT / "output_plots" / "expo_Baseline"
output_dr_ch = output_dr / f"chmin_{ch_min}"
output_dr_pull = output_dr_ch / "pull"
output_dr_distributions = output_dr_ch / "distributions"
output_dr_first_fit = output_dr_ch / "first_fit"
output_dr_analysis = output_dr_ch / "Analysis"

output_dr.mkdir(parents=True, exist_ok=True)
output_dr_pull.mkdir(parents=True, exist_ok=True)
output_dr_distributions.mkdir(parents=True, exist_ok=True)
output_dr_first_fit.mkdir(parents=True, exist_ok=True)
output_dr_analysis.mkdir(parents=True, exist_ok=True)
output_dr_ch.mkdir(parents=True, exist_ok=True)
DAYS = 14
NO_CHANNELS = 2048
NO_SPECTRA = 1000
BASELINE_PER_DAY = 0.35
TAU = 170
A_PLUS_PER_DAY = 60
TAU_P_ADC = eB.tau[1]/eB.par[0]  # ns

generate_spectra = False

EXECUTABLE_SUFFIX = ".exe" if sys.platform == "win32" else ""
UNIFORM_EXE = BUILD_DIR / f"uniform{EXECUTABLE_SUFFIX}"
EXPONENTIAL_EXE = BUILD_DIR / f"exponential{EXECUTABLE_SUFFIX}"

def load_spectra(directory):
    spectra = np.empty((NO_SPECTRA, NO_CHANNELS), dtype=np.uint32)
    for index in range(NO_SPECTRA):
        file_path = directory / f"spectrum{index}.bin"
        spectrum = np.fromfile(file_path, dtype="<u4")
        if spectrum.size != NO_CHANNELS:
            raise ValueError(
                f"Expected {NO_CHANNELS} channels in '{file_path}', found {spectrum.size}."
            )
        spectra[index] = spectrum
    return spectra

def spectra_generation(BASELINE, TAU, ENTRIES_PLUS):
    subprocess.run(
        [
            str(UNIFORM_EXE),
            str(NO_CHANNELS),
            str(BASELINE),
            str(NO_SPECTRA),
            str(UNIFORM_OUTPUT),
        ],
        check=True,
    )
    subprocess.run(
        [
            str(EXPONENTIAL_EXE),
            str(NO_CHANNELS),
            str(ENTRIES_PLUS),
            str(TAU),
            str(NO_SPECTRA),
            str(EXPONENTIAL_OUTPUT),
        ],
        check=True,
    )

UNIFORM_OUTPUT = DATA_DIR / f"uniform_spectra_baseline_{BASELINE_PER_DAY}"
EXPONENTIAL_OUTPUT = DATA_DIR / f"exponential_spectra_tau_{TAU}_Aplus_{A_PLUS_PER_DAY}"

if generate_spectra:
    #spectra_generation(BASELINE_PER_DAY * DAYS, TAU, TAU * A_PLUS_PER_DAY * DAYS)
    
    BASELINE = BASELINE_PER_DAY * DAYS
    A_PLUS = A_PLUS_PER_DAY * DAYS
    ENTRIES_PLUS = TAU * A_PLUS

    spectra_generation(BASELINE, TAU, ENTRIES_PLUS)
    sys.exit("Spectra generation completed.")

uniform_spectra = load_spectra(UNIFORM_OUTPUT)
exponential_spectra = load_spectra(EXPONENTIAL_OUTPUT)
total_spectra = uniform_spectra + exponential_spectra

#-------------------------------------------
# FIT
#-------------------------------------------

cut_Baseline_list = [2*TAU_P_ADC, 3*TAU_P_ADC, 4*TAU_P_ADC, 5*TAU_P_ADC, 6*TAU_P_ADC, 7*TAU_P_ADC, 8*TAU_P_ADC, 9*TAU_P_ADC]
single_cut_Baseline_value = 9*TAU_P_ADC

single_cut_Baseline = False # put True if you want to fit with single_cut_value
cut_Baseline = True # put True if you want to fit with cut_Baseline_list
initial_guess = False # put True if you want to skip the fit without p0

show_distributions = False
save_distributions = True
show_pull_plot = False
save_pull_plot = True
show_first_results = False
save_first_plot = True

if not initial_guess:
    print("--- Fit without p0 ---")

    A_no, err_A_no, B_no, err_B_no, tau_ns_no, err_tau_ns_no, tau_adc_no, err_tau_adc_no, chi2_red_no, chi2_history_no, first_fit_notp0 = eB.fit_spectra(total_spectra, ch_min, 2048, cut=None, first_plot_path=output_dr_first_fit / "first_fit_no_cut.png", save_first_plot=save_first_plot, initial_guess=initial_guess)

    eB.plot_distributions(tau_ns_no, err_tau_ns_no, TAU, output_dr_distributions, show=show_distributions, name="tau_notp0", save=save_distributions)
    eB.plot_distributions(A_no, err_A_no, A_PLUS_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name="A_notp0", save=save_distributions)
    eB.plot_distributions(B_no, err_B_no, BASELINE_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name="B_notp0", save=save_distributions)

    if show_first_results:
        print(f"Fitted parameters: \nA = {A_no[0]:.2f} \u00b1 {err_A_no[0]:.2f}"
            f"\nB = {B_no[0]:.2f} \u00b1 {err_B_no[0]:.2f}"
            f"\ntau = {tau_ns_no[0]:.2f} \u00b1 {err_tau_ns_no[0]:.2f} ns"
            f"\ntau (ADC) = {tau_adc_no[0]:.2f} \u00b1 {err_tau_adc_no[0]:.2f} ADC"
        )
            
    _, popt_tau, pcov_tau, pull_tau_mu, pull_tau_err_mu, pull_tau_sigma, pull_tau_err_sigma = eB.pull(tau_adc_no, err_tau_adc_no, TAU, output_dr_pull, show=show_pull_plot, name=f"tau_adc_notp0", save=save_pull_plot)
    _, popt_A, pcov_A, pull_A_mu, pull_A_err_mu, pull_A_sigma, pull_A_err_sigma = eB.pull(A_no, err_A_no, A_PLUS_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name=f"A_cut_notp0", save=save_pull_plot)
    _, popt_B, pcov_B, pull_B_mu, pull_B_err_mu, pull_B_sigma, pull_B_err_sigma = eB.pull(B_no, err_B_no, BASELINE_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name=f"B_cut_notp0", save=save_pull_plot)
    
    err_tau = np.sqrt(np.diag(pcov_tau))
    err_A_p = np.sqrt(np.diag(pcov_A))
    err_B_p = np.sqrt(np.diag(pcov_B))

    print(
        f"\nPull tau: mu = {popt_tau[1]:.4f} ± {err_tau[1]:.4f}, sigma = {popt_tau[2]:.4f} ± {err_tau[2]:.4f}, pull mean = {pull_tau_mu:.4f} ± {pull_tau_err_mu:.4f}, pull std = {pull_tau_sigma:.4f} ± {pull_tau_err_sigma:.4f}"
        f"\nPull A:   mu = {popt_A[1]:.4f} ± {err_A_p[1]:.4f}, sigma = {popt_A[2]:.4f} ± {err_A_p[2]:.4f}, pull mean = {pull_A_mu:.4f} ± {pull_A_err_mu:.4f}, pull std = {pull_A_sigma:.4f} ± {pull_A_err_sigma:.4f}"
        f"\nPull B:   mu = {popt_B[1]:.4f} ± {err_B_p[1]:.4f}, sigma = {popt_B[2]:.4f} ± {err_B_p[2]:.4f}, pull mean = {pull_B_mu:.4f} ± {pull_B_err_mu:.4f}, pull std = {pull_B_sigma:.4f} ± {pull_B_err_sigma:.4f}"
    )
    print("\n-----DONE FIT WITHOUT INITIAL GUESS-----")
    
if cut_Baseline:
    n_tau_vals = []
    stats = {k: ([], [], [], []) for k in ("tau", "A", "B")}
    for cut in cut_Baseline_list:
        n_tau_num = int(round(cut * eB.par[0] / eB.tau[1], 0))
        n_tau_vals.append(n_tau_num)
        n_tau = str(n_tau_num) if cut is not None else "5"
        print(f"\n--- Analysis with Cut: {cut:.1f} ADC ({n_tau} tau_p) ---")

        A, err_A, B, err_B, tau_ns, err_tau_ns, tau_adc, err_tau_adc, chi2_red, chi2_history, first_fit_wp0 = eB.fit_spectra(total_spectra, ch_min, 2048, cut=cut, first_plot_path=output_dr_first_fit / f"first_fit_{n_tau}.png", save_first_plot=save_first_plot)
        #print(f"Spectra fitted correctly: {len(tau_adc) / NO_SPECTRA:.2%}")

        eB.plot_distributions(tau_ns, err_tau_ns, TAU, output_dr_distributions, show=show_distributions, name=f"tau_cut_{n_tau}_taup", save=save_distributions)
        eB.plot_distributions(A, err_A, A_PLUS_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name=f"A_cut_{n_tau}_taup", save=save_distributions)
        eB.plot_distributions(B, err_B, BASELINE_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name=f"B_cut_{n_tau}_taup", save=save_distributions)

        if show_first_results:
            print(f"Fitted parameters: \nA = {A[0]:.2f} \u00b1 {err_A[0]:.2f}"
                f"\nB = {B[0]:.2f} \u00b1 {err_B[0]:.2f}"
                f"\ntau = {tau_ns[0]:.2f} \u00b1 {err_tau_ns[0]:.2f} ns"
                f"\ntau (ADC) = {tau_adc[0]:.2f} \u00b1 {err_tau_adc[0]:.2f} ADC"
            )
        
        _, popt_tau, pcov_tau, pull_tau_mu, pull_tau_err_mu, pull_tau_sigma, pull_tau_err_sigma = eB.pull(tau_adc, err_tau_adc, TAU, output_dr_pull, show=show_pull_plot, name=f"tau_adc_cut_{n_tau}", save=save_pull_plot)
        _, popt_A, pcov_A, pull_A_mu, pull_A_err_mu, pull_A_sigma, pull_A_err_sigma = eB.pull(A, err_A, A_PLUS_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name=f"A_cut_{n_tau}", save=save_pull_plot)
        _, popt_B, pcov_B, pull_B_mu, pull_B_err_mu, pull_B_sigma, pull_B_err_sigma = eB.pull(B, err_B, BASELINE_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name=f"B_cut_{n_tau}", save=save_pull_plot)

        err_tau = np.sqrt(np.diag(pcov_tau))
        err_A_p = np.sqrt(np.diag(pcov_A))
        err_B_p = np.sqrt(np.diag(pcov_B))

        print(
            f"\nPull tau: mu = {popt_tau[1]:.4f} ± {err_tau[1]:.4f}, sigma = {popt_tau[2]:.4f} ± {err_tau[2]:.4f}, pull mean = {pull_tau_mu:.4f} ± {pull_tau_err_mu:.4f}, pull std = {pull_tau_sigma:.4f} ± {pull_tau_err_sigma:.4f}"
            f"\nPull A:   mu = {popt_A[1]:.4f} ± {err_A_p[1]:.4f}, sigma = {popt_A[2]:.4f} ± {err_A_p[2]:.4f}, pull mean = {pull_A_mu:.4f} ± {pull_A_err_mu:.4f}, pull std = {pull_A_sigma:.4f} ± {pull_A_err_sigma:.4f}"
            f"\nPull B:   mu = {popt_B[1]:.4f} ± {err_B_p[1]:.4f}, sigma = {popt_B[2]:.4f} ± {err_B_p[2]:.4f}, pull mean = {pull_B_mu:.4f} ± {pull_B_err_mu:.4f}, pull std = {pull_B_sigma:.4f} ± {pull_B_err_sigma:.4f}"
        )

        '''for key, pv, pe in zip(("tau", "A", "B"), (popt_tau, popt_A, popt_B), (err_tau, err_A_p, err_B_p)):
            stats[key][0].append(pv[1])
            stats[key][1].append(pe[1])
            stats[key][2].append(pv[2])
            stats[key][3].append(pe[2])'''
        
        for key, vals in zip(("tau", "A", "B"), ((pull_tau_mu, pull_tau_err_mu, pull_tau_sigma, pull_tau_err_sigma), (pull_A_mu, pull_A_err_mu, pull_A_sigma, pull_A_err_sigma), (pull_B_mu, pull_B_err_mu, pull_B_sigma, pull_B_err_sigma),),):
            for i in range(4):
                stats[key][i].append(vals[i])    

    print("\n-----DONE BASELINE CUT ANALYSIS-----")

if single_cut_Baseline:
    print(f"\n--- Analysis with Single Cut: {single_cut_Baseline_value:.1f} ADC ({int(round(single_cut_Baseline_value * eB.par[0] / eB.tau[1], 0))} tau_p) ---")

    A, err_A, B, err_B, tau_ns, err_tau_ns, tau_adc, err_tau_adc, chi2_red, chi2_history, first_fit = eB.fit_spectra(total_spectra, ch_min, 2048, cut=single_cut_Baseline_value, first_plot_path=output_dr_first_fit / "first_fit.png", save_first_plot=save_first_plot)
    
    print(f"Fitted parameters: \nA = {A[0]:.2f} \u00b1 {err_A[0]:.2f}"
        f"\nB = {B[0]:.2f} \u00b1 {err_B[0]:.2f}"
        f"\ntau = {tau_ns[0]:.2f} \u00b1 {err_tau_ns[0]:.2f} ns"
        f"\ntau (ADC) = {tau_adc[0]:.2f} \u00b1 {err_tau_adc[0]:.2f} ADC"
    )

    eB.plot_distributions(tau_ns, err_tau_ns, TAU, output_dr_distributions, show=show_distributions, name="tau", save=save_distributions)
    eB.plot_distributions(A, err_A, A_PLUS_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name="A", save=save_distributions)
    eB.plot_distributions(B, err_B, BASELINE_PER_DAY*DAYS, output_dr_distributions, show=show_distributions, name="B", save=save_distributions)
    #eB.plot_distributions(tau_adc, err_tau_adc, TAU, output_dr, show=show_distributions, name="tau_adc")

    #eB.pull(tau_ns, err_tau_ns, TAU, output_dr, show=show_pull_plot, name="tau")
    _, popt_tau, pcov_tau, pull_tau_mu, pull_tau_err_mu, pull_tau_sigma, pull_tau_err_sigma = eB.pull(tau_adc, err_tau_adc, TAU, output_dr_pull, show=show_pull_plot, name="tau_adc", save=save_pull_plot)
    _, popt_A, pcov_A, pull_A_mu, pull_A_err_mu, pull_A_sigma, pull_A_err_sigma = eB.pull(A, err_A, A_PLUS_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name="A", save=save_pull_plot)
    _, popt_B, pcov_B, pull_B_mu, pull_B_err_mu, pull_B_sigma, pull_B_err_sigma = eB.pull(B, err_B, BASELINE_PER_DAY*DAYS, output_dr_pull, show=show_pull_plot, name="B", save=save_pull_plot)

    err_tau = np.sqrt(np.diag(pcov_tau))
    err_A_p = np.sqrt(np.diag(pcov_A))
    err_B_p = np.sqrt(np.diag(pcov_B))

    print(
        f"\nPull tau: mu = {popt_tau[1]:.4f} ± {err_tau[1]:.4f} , sigma = {popt_tau[2]:.4f} ± {err_tau[2]:.4f}, pull mean = {pull_tau_mu:.4f} ± {pull_tau_err_mu:.4f}, pull std = {pull_tau_sigma:.4f} ± {pull_tau_err_sigma:.4f}"
        f"\nPull A:   mu = {popt_A[1]:.4f} ± {err_A_p[1]:.4f}, sigma = {popt_A[2]:.4f} ± {err_A_p[2]:.4f}, pull mean = {pull_A_mu:.4f} ± {pull_A_err_mu:.4f}, pull std = {pull_A_sigma:.4f} ± {pull_A_err_sigma:.4f}"
        f"\nPull B:   mu = {popt_B[1]:.4f} ± {err_B_p[1]:.4f}, sigma = {popt_B[2]:.4f} ± {err_B_p[2]:.4f}, pull mean = {pull_B_mu:.4f} ± {pull_B_err_mu:.4f}, pull std = {pull_B_sigma:.4f} ± {pull_B_err_sigma:.4f}"
    )
    print("\n-----DONE SINGLE BASELINE CUT ANALYSIS-----")

if not initial_guess and cut_Baseline:
    eB.plot_fit_comparison(first_fit_wp0, first_fit_notp0, ch_min, 2048, output_dr_analysis / "fit_comparison.png",)
    print("-----DONE FIT COMPARISON-----")

    eB.plot_distributions_comparison(results_p0=(A, B, tau_adc), errors_p0=(err_A, err_B, err_tau_adc), results_no_p0=(A_no, B_no, tau_adc_no), errors_no_p0=(err_A_no, err_B_no, err_tau_adc_no), true_values=(A_PLUS_PER_DAY * DAYS, BASELINE_PER_DAY * DAYS, TAU), output_dr=output_dr_analysis, show=False, save=True,)
    print("-----DONE DISTRIBUTIONS COMPARISON-----")

    eB.plot_pull_vs_cut(n_tau_vals, stats, output_dr_analysis, show=False, save=True) 
    print("-----DONE PULL VS CUT-----")

    print("\n--- Reduced chi2 ---")
    ndof = (2048 - ch_min) - 3
    eB.plot_chi2_red(chi2_red, ndof, output_dr_analysis, name="with_p0", show=False, save=True)
    print(f"\nReduced chi2 (with p0): {np.mean(chi2_red):.4f} ± {np.std(chi2_red, ddof=1):.4f}")
    eB.plot_chi2_red(chi2_red_no, ndof, output_dr_analysis, name="without_p0", show=False, save=True)
    print(f"\nReduced chi2 (without p0): {np.mean(chi2_red_no):.4f} ± {np.std(chi2_red_no, ddof=1):.4f}")
    eB.plot_chi2_convergence(chi2_history, ndof, output_dr_analysis, name="with_p0", show=False, save=True)
    print("\n-----DONE REDUCED CHI2-----")

    print("\n--- Convergence rate ---")
    n_p0, pct_p0 = eB.convergence_rate(A, B, tau_adc, A_PLUS_PER_DAY * DAYS, BASELINE_PER_DAY * DAYS, TAU, NO_SPECTRA)
    n_no, pct_no = eB.convergence_rate(A_no, B_no, tau_adc_no, A_PLUS_PER_DAY * DAYS, BASELINE_PER_DAY * DAYS, TAU, NO_SPECTRA)
    print(f"\nConvergence rate (within ±20% of true values):")
    print(f"  With p0: {n_p0}/{NO_SPECTRA} ({pct_p0:.1f}%)")
    print(f"  No p0:   {n_no}/{NO_SPECTRA} ({pct_no:.1f}%)")
    print("\n-----DONE CONVERGENCE RATE-----")

#_, _, _, pcov0, _ = first_fit_wp0

#eB.analyze_correlations(A, tau_adc, B, pcov0, output_dr_analysis, show=True, save=True)
   