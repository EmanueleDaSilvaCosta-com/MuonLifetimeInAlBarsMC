import numpy as np
import Total_spectra_func as tS
import Parameters as p
import Gen_spectra
import Analysis
import Tuning
import Correlations
import Par_matrix

generate_spectra = False
run_fit_cut = False
run_fit = False
run_Analysis = True
run_Tuning = False
run_Correlations = False
run_Par_matrices = False


def get_total_spectra():
    if p.TOTAL_SPECTRA_PATH.exists():
        print(f"Loading combined spectra from '{p.TOTAL_SPECTRA_PATH}'...")
        total_spectra = np.load(p.TOTAL_SPECTRA_PATH)
    else:
        print("Combined .npy file not found; building it from .bin spectra...")
        total_spectra, _ = Gen_spectra.build_total_spectra(p.DATA_DIR)
    print(f"Total spectra loaded: {len(total_spectra)}.\n")
    return total_spectra


def main():
    if generate_spectra:
        Gen_spectra.main(p.TAU_PLUS, p.A_PLUS, p.TAU_MINUS, p.A_MINUS, p.BASELINE, p.DATA_DIR)

    if run_fit_cut or run_fit:
        total_spectra = get_total_spectra()

        if run_fit_cut:
            print("--- Running cut analysis ---")
            print(f"    Saving results to '{p.CSV_CUT_ANALYSIS}'...")
            tS.fit_spectra(total_spectra, p.ch_min, p.ch_max, cut=p.cut_grid, csv_path=p.CSV_CUT_ANALYSIS, title="Two exponentials + baseline (cut analysis)", save_first_plot=False,)

        if run_fit:
            print("\n--- Running fit analysis ---")
            print(f"    Saving results to '{p.CSV_FIT_RESULTS}'...")
            print("Fixed cuts used for fit analysis:")
            for key, value in p.single_cuts.items():
                print(f"  {key}: {value}")
            tS.fit_spectra(total_spectra, p.ch_min, p.ch_max, cut=p.single_cuts, csv_path=p.CSV_FIT_RESULTS, corr_path=p.CORR_MATRICES_PATH, first_plot_path=p.FIRST_FIT_PLOT_PATH, title="Two exponentials + baseline", save_first_plot=True,)

    if run_Analysis:
        Analysis.main(save_plot=True)
    if run_Tuning:
        Tuning.main()
    if run_Correlations:
        Correlations.main()
    if run_Par_matrices:
        Par_matrix.main()

if __name__ == "__main__":
    main()         