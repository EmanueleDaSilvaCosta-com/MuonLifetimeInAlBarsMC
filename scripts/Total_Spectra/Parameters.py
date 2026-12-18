from pathlib import Path
import numpy as np

#---- PATHS ----
ROOT = Path(__file__).resolve().parent.parent.parent
BUILD_DIR = ROOT / "build"

DATA_DIR = ROOT / "data" / "Total_Spectra"
UNIFORM_DIR = DATA_DIR / "uniform_spectra"
EXPO_PLUS_DIR = DATA_DIR / "exponential_plus_spectra"
EXPO_MINUS_DIR = DATA_DIR / "exponential_minus_spectra"
DATA_PAR_MATRIX_DIR = DATA_DIR / "Par_matrices"
GEN_SPECTRA_DIR = DATA_DIR / "GEN_SPECTRA"
TOTAL_SPECTRA_PATH = GEN_SPECTRA_DIR / "total_spectra.npy"

OUTPUT_DIR = ROOT / "output_plots" / "total_spectra"
OUTPUT_PULL_DIR = OUTPUT_DIR / "Pull"
OUTPUT_DISTRIBUTIONS_DIR = OUTPUT_DIR / "Distributions"
OUTPUT_FIRST_FIT_DIR = OUTPUT_DIR / "First_fit"
OUTPUT_ANALYSIS_DIR = OUTPUT_DIR / "Analysis"
OUTPUT_CUT_ANALYSIS_DIR = OUTPUT_DIR / "Cut_analysis"
OUTPUT_CORRELATIONS_DIR = OUTPUT_DIR / "Correlations"
OUTPUT_PAR_MATRIX_DIR = OUTPUT_DIR / "Par_matrices"

CSV_FIT_RESULTS = OUTPUT_ANALYSIS_DIR / "fit_results.csv"
CORR_MATRICES_PATH = OUTPUT_ANALYSIS_DIR / "corr_matrices.npy"
CSV_CUT_ANALYSIS = OUTPUT_CUT_ANALYSIS_DIR / "fit_grid_results.csv"
CSV_GRID_SUMMARY = OUTPUT_CUT_ANALYSIS_DIR / "grid_pull_summary.csv"
FIRST_FIT_PLOT_PATH = OUTPUT_FIRST_FIT_DIR / "first_fit.png"

for directory in (
    DATA_DIR,
    DATA_PAR_MATRIX_DIR,
    GEN_SPECTRA_DIR,
    OUTPUT_PULL_DIR,
    OUTPUT_DISTRIBUTIONS_DIR,
    OUTPUT_FIRST_FIT_DIR,
    OUTPUT_ANALYSIS_DIR,
    OUTPUT_CUT_ANALYSIS_DIR,
    OUTPUT_CORRELATIONS_DIR,
    OUTPUT_PAR_MATRIX_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

#---- SIMULATION PARAMETERS ----
def A_Values(NTOT, N_CH, TAU_PLUS, TAU_MINUS, B, R):
    A_MINUS = (NTOT - B * N_CH) / (R * TAU_PLUS + TAU_MINUS)
    A_PLUS = R * A_MINUS
    return A_PLUS, A_MINUS

ch_min = 0
ch_max = 2048 - 180
cal = np.array([11.79562121, 32.24314789], dtype=np.float64)
DAYS = 14
NO_CHANNELS = 2048
NO_SPECTRA = 1000
NTOT_DAY = 11000
B_DAY = 0.35

NTOT = NTOT_DAY * DAYS
BASELINE = B_DAY * DAYS
TAU_PLUS = 2200 / cal[0]
TAU_MINUS = 900 / cal[0]
tau = (TAU_MINUS, TAU_PLUS)
R = 1.3
A_PLUS, A_MINUS = A_Values(NTOT, NO_CHANNELS, TAU_PLUS, TAU_MINUS, BASELINE, R)

true_values = {
    "A_plus": A_PLUS,
    "tau_plus": TAU_PLUS,
    "A_minus": A_MINUS,
    "tau_minus": TAU_MINUS,
    "B": BASELINE,
    "R": R,
}
parameter_names = tuple(true_values)

#---- CUTS ----
fixed_cuts = {
    "cut_baseline": 1320,
    "cut_plus": 300,
    "cut_minus": 0 * TAU_MINUS,
}
single_cuts = {name: [val] for name, val in fixed_cuts.items()}

'''cut_grid = {
    "cut_minus": np.arange(0, 200, 20).tolist(),
    "cut_plus": np.arange(200, 500, 20).tolist(),
    "cut_baseline": [1320],
}'''
cut_grid = {
    "Diabla": np.arange(1.0, 3.0, 0.2).tolist(),
    "Yogi": np.arange(0.05, 0.25, 0.02).tolist()
}