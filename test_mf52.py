import numpy as np
import matplotlib.pyplot as plt
import casadi as ca

from utils.load_tir import load_tir
from models.tyres.mf52 import (
    mf52_Fx_pure,
    mf52_Fy_pure,
    mf52_FxFy_combined
)

# -------------------------------------------------------
# Load tyre file
# -------------------------------------------------------
tyre = load_tir("data/tir/PacStart_Front.tir")

# Test conditions
Fz_test = 3000.0      # N
gamma_test = 0.0      # camber
N = 200

# -------------------------------------------------------
# 1. Longitudinal: Fx(kappa)
# -------------------------------------------------------
kappa_grid = np.linspace(-0.2, 0.2, N)
Fx_vals = np.zeros(N)

kappa_sym = ca.MX.sym("kappa")
Fz_sym    = ca.MX.sym("Fz")
gamma_sym = ca.MX.sym("gamma")

Fx0_expr = mf52_Fx_pure(kappa_sym, Fz_sym, gamma_sym, tyre)
Fx_fun = ca.Function("Fx_fun", [kappa_sym, Fz_sym, gamma_sym], [Fx0_expr])

for i, k in enumerate(kappa_grid):
    Fx_vals[i] = float(Fx_fun(k, Fz_test, gamma_test))

plt.figure(figsize=(6,4))
plt.plot(kappa_grid, Fx_vals)
plt.grid()
plt.xlabel("Slip ratio κ [-]")
plt.ylabel("Fx [N]")
plt.title("MF5.2 Longitudinal Force")
plt.tight_layout()
plt.show()


# -------------------------------------------------------
# 2. Lateral: Fy(alpha)
# -------------------------------------------------------
alpha_grid = np.linspace(-0.25, 0.25, N)
Fy_vals = np.zeros(N)

alpha_sym = ca.MX.sym("alpha")
Fy0_expr = mf52_Fy_pure(alpha_sym, Fz_sym, gamma_sym, tyre)
Fy_fun = ca.Function("Fy_fun", [alpha_sym, Fz_sym, gamma_sym], [Fy0_expr])

for i, a in enumerate(alpha_grid):
    Fy_vals[i] = float(Fy_fun(a, Fz_test, gamma_test))

plt.figure(figsize=(6,4))
plt.plot(alpha_grid, Fy_vals)
plt.grid()
plt.xlabel("Slip angle α [rad]")
plt.ylabel("Fy [N]")
plt.title("MF5.2 Lateral Force")
plt.tight_layout()
plt.show()


# -------------------------------------------------------
# 3. Combined-slip contour: Fx(kappa, alpha) & Fy(kappa, alpha)
# -------------------------------------------------------
kappa_test = np.linspace(-0.2, 0.2, N)
alpha_test = np.linspace(-0.2, 0.2, N)

Fx_surface = np.zeros((N, N))
Fy_surface = np.zeros((N, N))

# CasADi combined function
Fx_comb_expr, Fy_comb_expr = mf52_FxFy_combined(
    kappa_sym, alpha_sym, Fz_sym, gamma_sym, tyre
)

FxFy_fun = ca.Function(
    "FxFy_fun",
    [kappa_sym, alpha_sym, Fz_sym, gamma_sym],
    [Fx_comb_expr, Fy_comb_expr]
)

for i, k in enumerate(kappa_test):
    for j, a in enumerate(alpha_test):
        Fx_surface[j, i], Fy_surface[j, i] = FxFy_fun(k, a, Fz_test, gamma_test)

# Plot combined Fy
plt.figure(figsize=(6,5))
plt.contourf(kappa_test, alpha_test, Fy_surface, levels=30, cmap="viridis")
plt.colorbar(label="Fy [N]")
plt.xlabel("Slip ratio κ [-]")
plt.ylabel("Slip angle α [rad]")
plt.title("MF5.2 Combined Lateral Force Fy")
plt.tight_layout()
plt.show()

# Plot combined Fx
plt.figure(figsize=(6,5))
plt.contourf(kappa_test, alpha_test, Fx_surface, levels=30, cmap="magma")
plt.colorbar(label="Fx [N]")
plt.xlabel("Slip ratio κ [-]")
plt.ylabel("Slip angle α [rad]")
plt.title("MF5.2 Combined Longitudinal Force Fx")
plt.tight_layout()
plt.show()