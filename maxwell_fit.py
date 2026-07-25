"""
Regularized generalized Maxwell (Prony series) fit to a DMA master curve,
following the Tikhonov-regularization philosophy of Weese (1993),
"A regularization method for nonlinear ill-posed problems",
Computer Physics Communications 77, 429-440.

------------------------------------------------------------------------
What this reproduces
------------------------------------------------------------------------
Given a master curve of storage modulus E'(f) and tan(delta)(f) (Fig. 1 /
Fig. 10 of Arrieta et al., Mechanics of Materials 68 (2014) 95-103), this
script fits a discrete relaxation-time (generalized Maxwell / Prony series)
model:

    E'(w)  = E_e + sum_i  E_i * (w*tau_i)^2 / (1 + (w*tau_i)^2)
    E''(w) =        sum_i  E_i * (w*tau_i)   / (1 + (w*tau_i)^2)

    w = 2*pi*f      (angular frequency, rad/s)
    E_e             equilibrium (long-term, rubbery) modulus
    E_i, tau_i      Prony strength and relaxation time of term i

Once E_e and the E_i are known, they are converted to the normalized
form Abaqus expects in a *VISCOELASTIC, TIME=PRONY card:

    g_i     = E_i / E_0            with E_0 = E_e + sum_i E_i (instantaneous modulus)
    g_inf   = E_e / E_0            (not written explicitly - Abaqus infers it
                                     as 1 - sum(g_i))

------------------------------------------------------------------------
Why this is a regularized fit, not a plain least-squares fit
------------------------------------------------------------------------
With the relaxation times tau_i FIXED (chosen up front, log-spaced across
the range spanned by the data), the equations above are LINEAR in the
unknowns [E_e, E_1, ..., E_N]. A plain linear least-squares solve of that
system is numerically unstable: the basis functions for neighbouring
tau_i overlap heavily, so small amounts of noise in the digitized data
can make the fitted E_i swing wildly (including going negative), a classic
symptom of an ill-posed inverse problem - precisely the situation Weese
(1993) addresses.

This script follows the same remedy used by the linear predecessor of
Weese's method (Tikhonov regularization, of which the nonlinear method in
the uploaded paper is a generalization): the least-squares objective is
augmented with a roughness penalty on the E_i spectrum,

    minimize   || A x - b ||^2  +  lambda^2 || L x ||^2      subject to x >= 0

where A x = b stacks the E' and E'' model equations evaluated at the data
points, L is a discrete second-derivative (curvature) operator acting on
the E_i's (this is the standard choice, and matches eq. (7)/(8) of Weese
1993, where ||L f||^2 is built from a derivative of the unknown function),
and x >= 0 enforces the physical positivity constraint Weese also imposes
(his eq. (6)).

Exactly reproducing Weese's own procedure for picking lambda (his
"SC-method", section 3.2, which relies on expectation values of nonlinear
error-propagation operators) is a substantial undertaking on its own and
is not attempted here. Instead this script uses the standard, widely used
proxy for the same idea: an L-curve scan over lambda, picking the corner
of the trade-off curve between fit error and spectrum roughness. This is
the same trade-off Weese's regularization parameter controls, found by a
more direct (if less statistically refined) method.

------------------------------------------------------------------------
Usage
------------------------------------------------------------------------
    python weese_maxwell_fit.py plot-data.csv

Expects a CSV with columns (as exported from the digitized Fig. 10 plot):
    "Frequency (Hz)", "Tan delta", <blank>, <blank>,
    "Frequency (Hz).1", " Storage Modulus (Mpa)"
(extra/blank columns are ignored automatically)
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import nnls

# -------------------------------------------------------------------------
# 1. Load and clean the digitized master-curve data
# -------------------------------------------------------------------------

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    # storage modulus columns are the last two; tan delta columns are the first two
    f_tan = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    tan_d = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    f_E = pd.to_numeric(df.iloc[:, 4], errors="coerce")
    E_p = pd.to_numeric(df.iloc[:, 5], errors="coerce")

    tan_df = pd.DataFrame({"f": f_tan, "tan_delta": tan_d}).dropna()
    E_df = pd.DataFrame({"f": f_E, "E_prime": E_p}).dropna()

    # sort and remove any non-positive frequencies (log scale requires f>0)
    tan_df = tan_df[tan_df["f"] > 0].sort_values("f").reset_index(drop=True)
    E_df = E_df[E_df["f"] > 0].sort_values("f").reset_index(drop=True)
    return tan_df, E_df


# -------------------------------------------------------------------------
# 2. Choose the fixed relaxation-time grid tau_i
# -------------------------------------------------------------------------

def build_tau_grid(fmin, fmax, n_terms):
    """Log-spaced relaxation times spanning (a bit beyond) the frequency
    range of the data, tau = 1/(2*pi*f)."""
    tau_max = 1.0 / (2 * np.pi * fmin)

    tau_min = 1.0 / (2 * np.pi * fmax)

    #tau_max = 1.0 / (0.96* fmin)
    #tau_min = 1.0 / (0.96* fmax)    
    return np.logspace(np.log10(tau_min), np.log10(tau_max), n_terms)


# -------------------------------------------------------------------------
# 3. Build the linear system  A x = b   for  x = [E_e, E_1, ..., E_N]
# -------------------------------------------------------------------------

def build_design_matrix(f_Eprime, f_Eloss, tau):
    """
    Rows for E'(f) data:   [1,  (w tau_i)^2/(1+(w tau_i)^2) ... ]
    Rows for E''(f) data:  [0,  (w tau_i)  /(1+(w tau_i)^2) ... ]
    """
    n_terms = len(tau)
    w1 = 2 * np.pi * f_Eprime[:, None]
    wt1 = w1 * tau[None, :]
    A_storage = wt1**2 / (1 + wt1**2)
    A_storage = np.hstack([np.ones((len(f_Eprime), 1)), A_storage])
    
    w2 = 2 * np.pi * f_Eloss[:, None]
    wt2 = w2 * tau[None, :]
    A_loss = wt2 / (1 + wt2**2)
    A_loss = np.hstack([np.zeros((len(f_Eloss), 1)), A_loss])

    return A_storage, A_loss, n_terms


def roughness_operator(n_terms):
    """Second-difference (discrete curvature) operator acting on E_1..E_N
    only (E_e, the first unknown, is left unpenalized)."""
    L = np.zeros((n_terms - 2, n_terms + 1))
    for i in range(n_terms - 2):
        L[i, i + 1] = 1.0
        L[i, i + 2] = -2.0
        L[i, i + 3] = 1.0
    return L


# -------------------------------------------------------------------------
# 4. Regularized non-negative least squares, scanned over lambda (L-curve)
# -------------------------------------------------------------------------

def solve_regularized_nnls(A, b, L, lam):
    A_aug = np.vstack([A, lam * L])
    b_aug = np.concatenate([b, np.zeros(L.shape[0])])
    x, _ = nnls(A_aug, b_aug)
    resid_norm = np.linalg.norm(A @ x - b)
    rough_norm = np.linalg.norm(L @ x)
    return x, resid_norm, rough_norm


def l_curve_lambda(A, b, L, lambdas):
    resid, rough, xs = [], [], []
    for lam in lambdas:
        x, r, s = solve_regularized_nnls(A, b, L, lam)
        resid.append(r)
        rough.append(s)
        xs.append(x)
    resid = np.array(resid)
    print(resid)
    rough = np.array(rough)

    # work in log-log space; pick the point of maximum curvature (the "corner")
    logr = np.log(resid + 1e-12)
    logs = np.log(rough + 1e-12)
    d1r = np.gradient(logr, np.log(lambdas))
    d2r = np.gradient(d1r, np.log(lambdas))
    d1s = np.gradient(logs, np.log(lambdas))
    d2s = np.gradient(d1s, np.log(lambdas))
    curvature = (d1r * d2s - d1s * d2r) / (d1r**2 + d1s**2) ** 1.5
    corner_idx = int(np.nanargmax(np.abs(curvature)))
    return corner_idx, resid, rough, xs, x


# -------------------------------------------------------------------------
# 5. Main
# -------------------------------------------------------------------------
csv_path = sys.argv[1] if len(sys.argv) > 1 else "C:/plot-data.csv"
n_terms = int(sys.argv[2]) if len(sys.argv) > 2 else 20
out_prefix="prony_fit"

#def main(csv_path, n_terms=20, out_prefix="prony_fit"):
tan_df, E_df = load_data(csv_path)

fmin = min(tan_df["f"].min(), E_df["f"].min())
fmax = max(tan_df["f"].max(), E_df["f"].max())

tau = build_tau_grid(fmin, fmax, n_terms)

# E'' data = tan(delta) * E'(interpolated onto the tan-delta frequency grid)
logf_E = np.log10(E_df["f"].values)
logE = np.log10(E_df["E_prime"].values)
logf_tan = np.log10(tan_df["f"].values)
logE_at_tan = np.interp(logf_tan, logf_E, logE)  # E at each f of tan delta

E_at_tan = 10**logE_at_tan
E_loss_data = tan_df["tan_delta"].values * E_at_tan

A_storage, A_loss, n_terms = build_design_matrix(
    E_df["f"].values, tan_df["f"].values, tau
)

# relative weighting: divide each equation by the local data value so that
# the fit is not dominated purely by the highest-magnitude (glassy plateau)
# points - standard practice for spectra spanning multiple decades.
w_storage = 1.0 / np.clip(E_df["E_prime"].values, 1e-6, None)
w_loss = 1.0 / np.clip(E_loss_data, 1e-6, None)

A = np.vstack([A_storage * w_storage[:, None], A_loss * w_loss[:, None]])
b = np.concatenate([E_df["E_prime"].values * w_storage, E_loss_data * w_loss])

L = roughness_operator(n_terms)

lambdas = np.logspace(-4, 2, 40)
corner_idx, resid, rough, xs, x = l_curve_lambda(A, b, L, lambdas)
lam_opt = lambdas[corner_idx]
x_opt = xs[corner_idx]

E_e = x_opt[0]
E_i = x_opt[1:]
E_0 = E_e + E_i.sum()
g_i = E_i / E_0
g_inf = E_e / E_0

# ---- report ----
print(f"Chosen regularization parameter (L-curve corner): lambda = {lam_opt:.4g}")
print(f"Instantaneous modulus E_0 = E_e + sum(E_i) = {E_0:.4g} MPa")
print(f"Equilibrium (rubbery) modulus E_e          = {E_e:.4g} MPa  (g_inf = {g_inf:.4g})")
print(f"\n{'g_i':>12} {'tau_i (s)':>14}")
for g, t in zip(g_i, tau):
    print(f"{g:12.4e} {t:14.4e}")

prony_table = pd.DataFrame({"g_i": g_i, "zero_col": 0, "tau_i_s": tau})
prony_table.to_csv(f"{out_prefix}_prony_series.csv", index=False)

# ---- reconstruct fitted curves for plotting ----
f_plot = np.logspace(np.log10(fmin) - 0.5, np.log10(fmax) + 0.5, 400)
w_plot = 2 * np.pi * f_plot
wt = w_plot[:, None] * tau[None, :]
E_prime_fit = E_e + (E_i[None, :] * wt**2 / (1 + wt**2)).sum(axis=1)
E_loss_fit = (E_i[None, :] * wt / (1 + wt**2)).sum(axis=1)
tan_fit = E_loss_fit / E_prime_fit

fig, ax1 = plt.subplots(figsize=(7, 5.5))
ax2 = ax1.twinx()

ax1.loglog(E_df["f"], E_df["E_prime"], "rx", label="Storage modulus (data)")
ax1.loglog(f_plot, E_prime_fit, "r-", label="Gen. Maxwell model (E')")
ax2.semilogx(tan_df["f"], tan_df["tan_delta"], "k+", label="tan delta (data)")
ax2.semilogx(f_plot, tan_fit, "k--", label="Gen. Maxwell model (tan delta)")

ax1.set_xlabel("Frequency (Hz)")
ax1.set_ylabel("Storage modulus (MPa)")
ax2.set_ylabel("tan delta")
ax1.set_ylim(1, 3000)
ax2.set_ylim(0, 2)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(f"{out_prefix}_fig10_reproduction.png", dpi=150)

fig2, ax = plt.subplots(figsize=(5, 4.5))
ax.loglog(resid, rough, "o-", ms=3)
ax.loglog([resid[corner_idx]], [rough[corner_idx]], "r*", ms=15, label="chosen lambda")
ax.set_xlabel("Residual norm  ||A x - b||")
ax.set_ylabel("Roughness norm  ||L x||")
ax.legend()
fig2.tight_layout()
fig2.savefig(f"{out_prefix}_l_curve.png", dpi=150)

print(f"\nSaved: {out_prefix}_prony_series.csv")
print(f"Saved: {out_prefix}_fig10_reproduction.png")
print(f"Saved: {out_prefix}_l_curve.png")

#return tau, g_i, g_inf, E_0



