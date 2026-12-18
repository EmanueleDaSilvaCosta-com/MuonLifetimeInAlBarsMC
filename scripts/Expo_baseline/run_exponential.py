import os
import shutil
import subprocess
from pathlib import Path
import sys
import time
import numpy as np

import Exponential_func as ef

start_time = time.perf_counter()

ROOT = Path(__file__).resolve().parent.parent
exe = ROOT / "build" / "exponential"

no_channels = 2048
entries = int(1e5)
no_spectra = 1000
#true_taus_ns = np.array(np.arange(800, 1000, 50), dtype=float)
true_taus_ns = [800, 900, 1000, 2000, 2100, 2200, 2300]

#PROGRAM OPTIONS

generate_spectra = False #to generate spectra
fit_cut_max = True #to scan as function of ch_max
fit_cut_min = False #to scan as function of ch_min
pull_scan = False #to scan as function of tau_true +- 5
run_standard_fit = True #to run the fit with the configured fixed channel range
plot_tau_distributions = True #to plot tau and tau-error distributions
plot_tau_error_vs_cut = True #to plot mean and spread of tau errors versus cut
distribution_tau_ns = 2200 #true tau selected for the two optional plots

save_distribution = True #if you want to save the tau and tau-error distributions
save_first_plot = False #if you want to save the  first fit plots
save_pull = False #if you want to save the pull plots
save_cut = True #if you want to save the cut plots

show_pull_results = False #if you want to show the pull results for each tau tried
save_results = False #if you want to save the results in a text file

ch_min=0
ch_max = no_channels
ch_min_list = list(np.arange(0,550,50)) if fit_cut_min else [0]
ch_max_list = list(np.arange(1000, 50, -100)) if fit_cut_max else [no_channels]

bg_per_bin = 0.0
output_dr = ROOT / "output_plots" / "exponential_plots"
output_results_dir = ROOT / "output_results" / "exponential_results"
spectra_root = ROOT / "data" / "exponential_spectra"
savefile = "exponential_fit_results"
output_dr.mkdir(parents=True, exist_ok=True)
output_results_dir.mkdir(parents=True, exist_ok=True)

def load_spectra(directory):
    paths = sorted(directory.glob("spectrum*.bin"))
    if len(paths) != no_spectra:
        raise RuntimeError(
            f"Expected {no_spectra} spectra in '{directory}', found {len(paths)}."
        )
    spectra = np.zeros((no_spectra, no_channels), dtype=np.uint32)
    for index, path in enumerate(paths):
        data = np.fromfile(path, dtype="<u4")
        if data.size != no_channels:
            raise RuntimeError(f"Unexpected size in binary file '{path}'.")
        spectra[index] = data
    return spectra

all_results = []
if generate_spectra:
    print(f"Generating spectra in '{spectra_root}'...")
    for tau_true_ns in true_taus_ns:
        tau_true_adc = tau_true_ns / ef.par[0]
        directory = spectra_root / f"tau_{tau_true_ns:g}ns"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(exe),
                str(no_channels),
                str(entries),
                str(tau_true_adc),
                str(no_spectra),
                str(directory),
            ],
            check=True,
        )
    sys.exit("Stopped after generating spectra.")        

for tau_true_ns in true_taus_ns:
    directory = spectra_root / f"tau_{tau_true_ns:g}ns"
    print(f"\n----- Loading tau={tau_true_ns:g} ns spectra into RAM -----")
    spectra = load_spectra(directory)

    best_tau_max = []
    best_mean_max = []
    best_mean_err_max = []
    best_std_max = []
    best_tau_min = []
    best_mean_min = []
    best_mean_err_min = []
    best_std_min = []
    tau_error_means_max = []
    tau_error_stds_max = []
    tau_error_means_min = []
    tau_error_stds_min = []
    selected_fit = None

    if fit_cut_max:
        for ch_max in ch_max_list:
            print(f"\n----- Fitting tau = {tau_true_ns:g} ns spectra with ch_max = {ch_max} -----\n")
            fit_result = ef.fit_spectra(spectra, bg_per_bin, ch_min, ch_max, first_plot_path=output_dr / f"Exponential_Fit_{tau_true_ns:g}ns_cut{ch_min}_{ch_max}.pdf", title=f"Exponential fit, true tau = {tau_true_ns:g} ns", save_first_plot=save_first_plot)
            tau_ns, err_tau_ns, tau_adc, err_tau_adc, first_fit = fit_result
            tau_error_means_max.append(err_tau_ns.mean())
            tau_error_stds_max.append(err_tau_ns.std(ddof=1))
            if tau_true_ns == distribution_tau_ns and selected_fit is None:
                selected_fit = (tau_ns, err_tau_ns)
            first_popt = first_fit[2]
            first_errors = np.sqrt(np.diag(first_fit[3]))
    
            print(
                f"First spectrum: A={first_popt[0]:.2f} +/- {first_errors[0]:.2f}, "
                f"tau={ef.par[0] * first_popt[1]:.2f} +/- "
                f"{ef.par[0] * first_errors[1]:.2f} ns"
            )
        
            r_min=int(tau_true_ns)-5
            r_max=int(tau_true_ns)+5
            r=np.arange(r_min, r_max+1, 1)
            tau_true_pull = []
            pull_means=[]
            pull_means_err=[]
            pull_stds=[]

            for i in r if pull_scan else []:
                print(f"--- PULL ANALYSIS for tau = {i} ns ---")
                pull_values = ef.pull(tau_ns, err_tau_ns, i, output_dr=output_dr, save=save_pull, )
                pull_mean_err = pull_values.std(ddof=1) / np.sqrt(len(pull_values))

                if show_pull_results:
                    print(
                        f"tau true = {i:g} ns,",
                        rf"pull mean = {pull_values.mean():.3f} $\pm$ {pull_mean_err:.3f}",
                        f"pull std = {pull_values.std(ddof=1):.3f}"
                    )
                tau_true_pull.append(i)
                pull_means.append(pull_values.mean())
                pull_means_err.append(pull_mean_err)
                pull_stds.append(pull_values.std(ddof=1))

    
            print("\n---RESULTS SUMMARY---")

            if pull_means:
                pull_zero = [abs(m) for m in pull_means]
                best_idx = pull_zero.index(min(pull_zero))
        
                best_tau_max.append(tau_true_pull[best_idx])
                best_mean_max.append(pull_means[best_idx])
                best_mean_err_max.append(pull_means_err[best_idx])
                best_std_max.append(pull_stds[best_idx])
        
                print(
                    f"\ntau true tried = {tau_true_ns:g} ns: "
                    f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                    f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                    f"\nbest tau from pull = {tau_true_pull[best_idx]:.2f} ns, "
                    rf"\nbest mean(pull) = {pull_means[best_idx]:.3f} $\pm$ {pull_means_err[best_idx]:.3f}, "
                    f"\nbest std(pull) = {pull_stds[best_idx]:.3f}"
                    f"\ncut applied: {ch_min} - {ch_max} channels\n"
                )
            else:
                best_tau_max.append(None)
                best_mean_max.append(None)
                best_mean_err_max.append(None)
                best_std_max.append(None)
                print(
                    f"\ntau true tried = {tau_true_ns:g} ns, "
                    f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                    f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                    f"\nbest tau from pull = None (condition not met), "
                    f"\nbest mean(pull) = N/A $\pm$ N/A, "
                    f"\nbest std(pull) = N/A"
                    f"\ncut applied: {ch_min} - {ch_max} channels\n"
                )

            if save_results:
                all_results.append({
                    "tau_true tried": tau_true_ns,
                    "mean(tau)": tau_ns.mean(),
                    "std(tau)": tau_ns.std(),
                    "best tau from pull": tau_true_pull[best_idx] if pull_means else None,
                    "best mean(pull)": pull_means[best_idx] if pull_means else None,
                    "best std(pull)": pull_stds[best_idx] if pull_stds else None,
                    "ch_min": ch_min,
                    "ch_max": ch_max,
                })
        print("DONE FITTING AND PULL ANALYSIS FOR ch_max SCAN\n")
        ch_max=no_channels

    if fit_cut_min:
        for ch_min in ch_min_list:
            print(f"\n----- Fitting tau = {tau_true_ns:g} ns spectra with ch_min = {ch_min} -----\n")
            fit_result = ef.fit_spectra(spectra, bg_per_bin, ch_min, ch_max, first_plot_path=output_dr / f"Exponential_Fit_{tau_true_ns:g}ns_cut{ch_min}_{ch_max}.pdf", title=f"Exponential fit, true tau = {tau_true_ns:g} ns",)
            tau_ns, err_tau_ns, tau_adc, err_tau_adc, first_fit = fit_result
            tau_error_means_min.append(err_tau_ns.mean())
            tau_error_stds_min.append(err_tau_ns.std(ddof=1))
            if tau_true_ns == distribution_tau_ns and selected_fit is None:
                selected_fit = (tau_ns, err_tau_ns)
            first_popt = first_fit[2]
            first_errors = np.sqrt(np.diag(first_fit[3]))
        
            print(
                f"First spectrum: A={first_popt[0]:.2f} +/- {first_errors[0]:.2f}, "
                f"tau={ef.par[0] * first_popt[1]:.2f} +/- "
                f"{ef.par[0] * first_errors[1]:.2f} ns"
            )
    
            r_min=int(tau_true_ns)-5
            r_max=int(tau_true_ns)+5
            r=np.arange(r_min, r_max+1, 1)
            tau_true_pull = []
            pull_means=[]
            pull_means_err=[]
            pull_stds=[]
    
            for i in r if pull_scan else []:
                print(f"--- PULL ANALYSIS for tau = {i} ns ---")
                pull_values = ef.pull(tau_ns, err_tau_ns, i, output_dr=output_dr, save=save_pull, )
                pull_mean_err = pull_values.std(ddof=1) / np.sqrt(len(pull_values))

                if show_pull_results:
                    print(
                        f"tau true = {i:g} ns,"
                        rf"pull mean = {pull_values.mean():.3f} $\pm$ {pull_mean_err:.3f}"
                        f"pull std = {pull_values.std(ddof=1):.3f}"
                    )
                tau_true_pull.append(i)
                pull_means.append(pull_values.mean())
                pull_means_err.append(pull_mean_err)
                pull_stds.append(pull_values.std(ddof=1))
    
        
            print("\n---RESULTS SUMMARY---")
    
            if pull_means:
                pull_zero = [abs(m) for m in pull_means]
                best_idx = pull_zero.index(min(pull_zero))
            
                best_tau_min.append(tau_true_pull[best_idx])
                best_mean_min.append(pull_means[best_idx])
                best_mean_err_min.append(pull_means_err[best_idx])
                best_std_min.append(pull_stds[best_idx])
            
                print(
                    f"\ntau true tried = {tau_true_ns:g} ns: "
                    f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                    f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                    f"\nbest tau from pull = {tau_true_pull[best_idx]:.2f} ns, "
                    rf"\nbest mean(pull) = {pull_means[best_idx]:.3f} $\pm$ {pull_means_err[best_idx]:.3f}, "
                    f"\nbest std(pull) = {pull_stds[best_idx]:.3f}"
                    f"\ncut applied: {ch_min} - {ch_max} channels\n"
                )
            else:
                best_tau_min.append(None)
                best_mean_min.append(None)
                best_mean_err_min.append(None)
                best_std_min.append(None)
                print(
                    f"\ntau true tried = {tau_true_ns:g} ns, "
                    f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                    f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                    f"\nbest tau from pull = None (condition not met), "
                    rf"\nbest mean(pull) = N/A $\pm$ N/A $\pm$ N/A, "
                    f"\nbest std(pull) = N/A"
                    f"\ncut applied: {ch_min} - {ch_max} channels\n"
                )

            if save_results:
                all_results.append({
                    "tau_true tried": tau_true_ns,
                    "mean(tau)": tau_ns.mean(),
                    "std(tau)": tau_ns.std(),
                    "best tau from pull": tau_true_pull[best_idx] if pull_means else None,
                    "best mean(pull)": pull_means[best_idx] if pull_means else None,
                    "best std(pull)": pull_stds[best_idx] if pull_stds else None,
                    "ch_min": ch_min,
                    "ch_max": ch_max,
                })
        print("DONE FITTING AND PULL ANALYSIS FOR ch_min SCAN\n")
        ch_min=0

    if run_standard_fit and not fit_cut_max and not fit_cut_min:
        print(f"\n----- Fitting tau = {tau_true_ns:g} ns spectra -----\n")
        fit_result = ef.fit_spectra(spectra, bg_per_bin, ch_min, ch_max, first_plot_path=output_dr / f"Exponential_Fit_{tau_true_ns:g}ns_cut{ch_min}_{ch_max}.pdf", title=f"Exponential fit, true tau = {tau_true_ns:g} ns",)
        tau_ns, err_tau_ns, tau_adc, err_tau_adc, first_fit = fit_result
        if tau_true_ns == distribution_tau_ns:
            selected_fit = (tau_ns, err_tau_ns)
        first_popt = first_fit[2]
        first_errors = np.sqrt(np.diag(first_fit[3]))
            
        print(
            rf"First spectrum: A={first_popt[0]:.2f} $\pm$ {first_errors[0]:.2f}, "
            rf"tau={ef.par[0] * first_popt[1]:.2f}"
            f"{ef.par[0] * first_errors[1]:.2f} ns"
        )
        
        if run_standard_fit:
            r_min=int(tau_true_ns)-5
            r_max=int(tau_true_ns)+5
            r=np.arange(r_min, r_max+1, 1)
            tau_true_pull = []
            pull_means=[]
            pull_means_err=[]
            pull_stds=[]
        
            for i in r if pull_scan else []:
                print(f"--- PULL ANALYSIS for tau = {i} ns ---")
                pull_values = ef.pull(tau_ns, err_tau_ns, i, output_dr=output_dr, save=save_pull, )
                pull_mean_err = pull_values.std(ddof=1) / np.sqrt(len(pull_values))
        
                if show_pull_results:
                    print(
                        f"tau true = {i:g} ns,",
                        rf"pull mean = {pull_values.mean():.3f} $\pm$ {pull_mean_err:.3f}",
                        f"pull std = {pull_values.std(ddof=1):.3f}"
                    )
                    tau_true_pull.append(i)
                    pull_means.append(pull_values.mean())
                    pull_means_err.append(pull_mean_err)
                    pull_stds.append(pull_values.std(ddof=1))
        
            
                print("\n---RESULTS SUMMARY---")
        
                if pull_means:
                    pull_zero = [abs(m) for m in pull_means]
                    best_idx = pull_zero.index(min(pull_zero))
                
                    best_tau_max.append(tau_true_pull[best_idx])
                    best_mean_max.append(pull_means[best_idx])
                    best_mean_err_max.append(pull_means_err[best_idx])
                    best_std_max.append(pull_stds[best_idx])
                
                    print(
                        f"\ntau true tried = {tau_true_ns:g} ns: "
                        f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                        f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                        f"\nbest tau from pull = {tau_true_pull[best_idx]:.2f} ns, "
                        rf"\nbest mean(pull) = {pull_means[best_idx]:.3f} $\pm$ {pull_means_err[best_idx]:.3f}, "
                        f"\nbest std(pull) = {pull_stds[best_idx]:.3f}"
                        f"\ncut applied: {ch_min} - {ch_max} channels\n"
                    )
                else:
                    best_tau_max.append(None)
                    best_mean_max.append(None)
                    best_mean_err_max.append(None)
                    best_std_max.append(None)
                print(
                    f"\ntau true tried = {tau_true_ns:g} ns, "
                    f"\nmean(tau) = {tau_ns.mean():.2f} ns, "
                    f"\nstd(tau) = {tau_ns.std():.2f} ns, "
                    f"\nbest tau from pull = None (condition not met), "
                    f"\nbest mean(pull) = N/A $\pm$ N/A, "
                    f"\nbest std(pull) = N/A"
                    f"\ncut applied: {ch_min} - {ch_max} channels\n"
                )
        
                if save_results:
                    all_results.append({
                        "tau_true tried": tau_true_ns,
                        "mean(tau)": tau_ns.mean(),
                        "std(tau)": tau_ns.std(),
                        "best tau from pull": tau_true_pull[best_idx] if pull_means else None,
                        "best mean(pull)": pull_means[best_idx] if pull_means else None,
                        "best std(pull)": pull_stds[best_idx] if pull_stds else None,
                        "ch_min": ch_min,
                        "ch_max": ch_max,
                    })

    if tau_true_ns == distribution_tau_ns and selected_fit is not None:
        if plot_tau_distributions:
            ef.plot_tau_distributions(selected_fit[0], selected_fit[1], tau_true_ns, output_dr=output_dr, save=save_distribution, )
        
        if plot_tau_error_vs_cut and fit_cut_min:
            ef.plot_tau_error_distribution_vs_cut(ch_min_list, tau_error_means_min, tau_error_stds_min, tau_true_ns, "ch_min", output_dr=output_dr, save=save_distribution,)
        if plot_tau_error_vs_cut and fit_cut_max:
            ef.plot_tau_error_distribution_vs_cut(ch_max_list, tau_error_means_max, tau_error_stds_max, tau_true_ns, "ch_max", output_dr=output_dr, save=save_distribution,)

    if save_cut and pull_scan and (fit_cut_min or fit_cut_max):
        ef.plot_cut(best_mean_min, best_mean_max, best_mean_err_max, best_mean_err_min, best_std_min, best_std_max, ch_min_list if fit_cut_min else [], ch_max_list if fit_cut_max else [], tau_true_ns, output_dr=output_dr, show=False, save=save_cut,)

csv_file_path = os.path.join(output_results_dir, f"{savefile}.csv")
ef.save_results_to_csv(all_results, csv_file_path)

end_time = time.perf_counter()
elapsed_time = end_time - start_time

print(f"RunTime: {elapsed_time:.4f} s", f"({elapsed_time/60:.2f} min)", f"({elapsed_time/3600:.2f} h)")

#ef.plot_pull(pull_means, pull_stds, tau_true_pull, tau_true_ns, output_dr=output_dr, show=False, save=save_pull)