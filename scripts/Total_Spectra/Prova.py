'''import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
ROOT= Path(__file__).resolve().parent

df= pd.read_csv(ROOT/"fit_grid_results.csv")

cut_B=1310
df=df[df["cut_baseline"]==cut_B]
cut_plus=300
df=df[df["cut_plus"]==cut_plus]
cut_minus=0
df=df[df["cut_minus"]==cut_minus]
R = df["R"].to_numpy()
R_err = df["err_R"].to_numpy()
pull_R = (R-1.3)/R_err
tau_plus = df["tau_plus"].to_numpy()
tau_minus = df["tau_minus"].to_numpy()
err_tau_plus = df["err_tau_plus"].to_numpy()
err_tau_minus = df["err_tau_minus"].to_numpy()
pull_tau_plus = (tau_plus-186.5)/err_tau_plus
pull_tau_minus = (tau_minus-76.3)/err_tau_minus

sel_R = (np.abs(pull_R) < 3) & (np.abs(R_err/R) < 0.15) 
sel_plus = (np.abs(pull_tau_plus) < 3) & (np.abs(err_tau_plus/tau_plus) < 0.02)
sel_minus = (np.abs(pull_tau_minus) < 3) & (np.abs(err_tau_minus/tau_minus) < 0.06)
sel = sel_R & sel_plus & sel_minus
print(len(pull_R[sel_R]), len(pull_tau_plus[sel_plus]), len(pull_tau_minus[sel_minus]))
print(len(pull_R[sel]))

err_rel_R = R_err/R
err_rel_tau_plus = err_tau_plus/tau_plus
err_rel_tau_minus = err_tau_minus/tau_minus

fig, axs = plt.subplots(2, 2, figsize=(10, 8))
axs[0, 0].hist(err_rel_R, bins=50)
axs[0, 0].set_xlabel("Relative Error R")
axs[0, 0].set_ylabel("Frequency")
axs[0, 0].tick_params(axis="both", labelsize=8)
axs[0, 1].hist(err_rel_tau_plus, bins=50)
axs[0, 1].set_xlabel("Relative Error tau_plus")
axs[0, 1].set_ylabel("Frequency")
axs[1, 0].hist(err_rel_tau_minus, bins=50)
axs[1, 0].set_xlabel("Relative Error tau_minus")
axs[1, 0].set_ylabel("Frequency")
axs[1, 1].hist(pull_R[sel], bins=50)
axs[1, 1].set_xlabel("Pull R")
axs[1, 1].set_ylabel("Frequency")
for ax in axs.flatten():
    ax.tick_params(axis="both", labelsize=8)
plt.show()
'''

'''import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import Parameters as p

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(p.OUTPUT_CUT_ANALYSIS_DIR / "fit_grid_results.csv")

# --- 1. PARAMETRI VERI DELLA SIMULAZIONE (da run_total_spectra.py) ---
cal = [11.79562121, 32.24314789]
NO_CHANNELS = 2048
DAYS = 14
NTOT = 11000 * DAYS
BASELINE = 0.35 * DAYS
TAU_PLUS = 2200 / cal[0]
TAU_MINUS = 900 / cal[0]
R_TRUE = 1.3
A_MINUS = (NTOT - BASELINE * NO_CHANNELS) / (R_TRUE * TAU_PLUS + TAU_MINUS)
A_PLUS = R_TRUE * A_MINUS

# --- 2. METODO 1: MATRICE DI FISHER (errore teorico esatto) ---
def fisher_relative_errors(A_p, tau_p, A_m, tau_m, B, n_channels=2048, ch_min=0):
    x = np.arange(ch_min, n_channels, dtype=float) + 0.5
    exp_p = np.exp(-x / tau_p)
    exp_m = np.exp(-x / tau_m)
    y_true = A_p * exp_p + A_m * exp_m + B

    # Pesi poissoniani usati nel fit: 1 / sigma^2 = 1 / max(y_model, 1.0)
    w = 1.0 / np.maximum(y_true, 1.0)

    # Jacobiano rispetto a [A_plus, tau_plus, A_minus, tau_minus, B]
    J = np.column_stack([
        exp_p,
        A_p * (x / tau_p**2) * exp_p,
        exp_m,
        A_m * (x / tau_m**2) * exp_m,
        np.ones_like(x),
    ])

    # Matrice di covarianza teorica C = (J^T W J)^-1
    C = np.linalg.inv((J.T * w) @ J)
    sigma_teo = np.sqrt(np.diag(C))

    # Propagazione su R = A_plus / A_minus (includendo la covarianza C[0, 2])
    R_val = A_p / A_m
    sigma_R = R_val * np.sqrt(
        (sigma_teo[0] / A_p)**2
        + (sigma_teo[2] / A_m)**2
        - 2.0 * C[0, 2] / (A_p * A_m)
    )

    return {
        "R": sigma_R / R_val,
        "tau_plus": sigma_teo[1] / tau_p,
        "tau_minus": sigma_teo[3] / tau_m,
    }

# --- 3. METODO 2: MEDIANA + MAD (empirico robusto) ---
def mad_relative_cut(rel_err, percentile=0.995):
    valid = rel_err[np.isfinite(rel_err)]
    med = np.median(valid)
    mad = np.median(np.abs(valid - med))
    sigma_rob = 1.4826 * mad
    z = norm.ppf(percentile)
    return med + z * sigma_rob

# --- 4. FILTRO SUI CUT E CALCOLO VARIABILI ---
cut_B, cut_plus, cut_minus = 1310, 300, 0
df = df[
    (df["cut_baseline"] == cut_B)
    & (df["cut_plus"] == cut_plus)
    & (df["cut_minus"] == cut_minus)
    & (df["fit_ok"] == True)
]

params = {
    "R":         (df["R"].to_numpy(),         df["err_R"].to_numpy(),         R_TRUE,    0.15),
    "tau_plus":  (df["tau_plus"].to_numpy(),  df["err_tau_plus"].to_numpy(),  TAU_PLUS,  0.02),
    "tau_minus": (df["tau_minus"].to_numpy(), df["err_tau_minus"].to_numpy(), TAU_MINUS, 0.06),
}

# Calcolo soglie
k_fisher = 1.5       # Tolleranza rispetto all'errore teorico (es. 1.5x o 2.0x)
percentile = 0.998   # Quantile per il metodo MAD

rel_teo = fisher_relative_errors(A_PLUS, TAU_PLUS, A_MINUS, TAU_MINUS, BASELINE, NO_CHANNELS)
cuts_manual = {name: vals[3] for name, vals in params.items()}
cuts_fisher = {name: k_fisher * rel_teo[name] for name in params}
cuts_mad = {name: mad_relative_cut(np.abs(vals[1] / vals[0]), percentile) for name, vals in params.items()}

# --- 5. CONFRONTO SELEZIONI ---
def apply_selection(cuts_dict, pull_cut=3.0):
    sel_tot = np.ones(len(df), dtype=bool)
    counts = {}
    for name, (val, err, true_val, _) in params.items():
        pull = (val - true_val) / err
        rel_err = np.abs(err / val)
        sel = (np.abs(pull) < pull_cut) & (rel_err < cuts_dict[name])
        counts[name] = int(np.sum(sel))
        sel_tot &= sel
    return sel_tot, counts

sel_man, cnt_man = apply_selection(cuts_manual)
sel_fis, cnt_fis = apply_selection(cuts_fisher)
sel_mad, cnt_mad = apply_selection(cuts_mad)

print(f"{'Parametro':<10} | {'Manuale':<10} | {'Fisher (x' + str(k_fisher) + ')':<14} | {'MAD (' + str(percentile*100) + '%)':<12}")
print("-" * 56)
for name in params:
    print(f"{name:<10} | {cuts_manual[name]:<10.4f} | {cuts_fisher[name]:<14.4f} | {cuts_mad[name]:<12.4f}")

print(f"\nFit sopravvissuti (su {len(df)} fit_ok):")
print(f"  Manuale: {np.sum(sel_man)}  (singoli: {cnt_man})")
print(f"  Fisher : {np.sum(sel_fis)}  (singoli: {cnt_fis})")
print(f"  MAD    : {np.sum(sel_mad)}  (singoli: {cnt_mad})")

# --- 6. PLOT DI CONFRONTO ---
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
plot_order = [("R", axs[0, 0]), ("tau_plus", axs[0, 1]), ("tau_minus", axs[1, 0])]

for name, ax in plot_order:
    val, err, _, _ = params[name]
    rel_err = np.abs(err / val)
    ax.hist(rel_err, bins=50, color="#4C72B0", alpha=0.7)
    ax.axvline(cuts_manual[name], color="black", linestyle="--", label=f"Manuale = {cuts_manual[name]:.4f}")
    ax.axvline(cuts_fisher[name], color="red", linestyle="-", label=f"Fisher = {cuts_fisher[name]:.4f}")
    ax.axvline(cuts_mad[name], color="green", linestyle=":", linewidth=2, label=f"MAD = {cuts_mad[name]:.4f}")
    ax.set_xlabel(f"Relative Error {name}")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)

# Pull R con selezione Fisher
val_R, err_R, true_R, _ = params["R"]
pull_R = (val_R - true_R) / err_R
axs[1, 1].hist(pull_R[sel_fis], bins=50, color="#55A868", alpha=0.7)
axs[1, 1].set_xlabel("Pull R (selezione Fisher)")
axs[1, 1].set_ylabel("Frequency")

for ax in axs.flatten():
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()
'''

def io():
    labels_map = {
            "A_plus": r"$A_+$",
            "tau_plus": r"$\tau_+$",
            "A_minus": r"$A_-$",
            "tau_minus": r"$\tau_-$",
            "B": r"$B$",
            "R": r"$R$",
        }
    true_values={
        "A_plus": 3,
        "tau_plus": 5,
        "A_minus": 6,
        "tau_minus": 7,
        "B": 8,
        "R": 2
    }
    label=""
    print(len(labels_map))
    for keys in labels_map.keys():
        label += rf"{labels_map[keys]}: {true_values[keys]} | "
    print(label)
io()