import pandas as pd
import Total_spectra_func as tS
import sys
import Parameters as p

def main():
    print("Reading cut analysis results...")
    if not p.CSV_CUT_ANALYSIS.exists():
        sys.exit(
            f"Error: CSV file '{p.CSV_CUT_ANALYSIS}' not found. "
            "Please run the cut analysis first."
        )

    df_results = pd.read_csv(p.CSV_CUT_ANALYSIS)

    print("Computing grid pull summary...")
    summary_df = tS.compute_grid_pull_summary(df_results, p.true_values, p.TAU_PLUS, p.TAU_MINUS, save_csv_path=p.CSV_GRID_SUMMARY)

    print("Plotting heatmaps...")
    tS.plot_pull_heatmaps(summary_df, p.parameter_names, p.OUTPUT_CUT_ANALYSIS_DIR, fixed_cuts=p.fixed_cuts, show=False, save=True)
    tS.plot_pull_1d_slices(summary_df, p.parameter_names, p.OUTPUT_CUT_ANALYSIS_DIR, fixed_cuts=p.fixed_cuts, show=False, save=True)
    print(f"All heatmaps saved!")

if __name__ == "__main__":
    main()