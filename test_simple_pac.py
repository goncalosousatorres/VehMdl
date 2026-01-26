import numpy as np
import matplotlib.pyplot as plt
import casadi as ca
from models.tyres.simple_pac import simple_pacejka

# ------------------------------------------------------------
# PASTE YOUR TYRE FUNCTIONS HERE
# ------------------------------------------------------------

def pacejka_BCDE(slip, B, C, D, E=0.0):
    s = slip
    Bs = B * s
    inner = Bs - E * (Bs - ca.atan(Bs))
    return D * ca.sin(C * ca.atan(inner))

def simple_pacejka_longitudinal(params, kappa, Fz):
    mu_x = params['mu_x']
    Kx0  = params['K_x0']
    Cx   = params.get('C_x', 1.7)
    Ex   = params.get('E_x', 0.0)

    D = mu_x * Fz
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6
    B = Kx0 / (Cx * D_safe)

    Fx = pacejka_BCDE(kappa, B, Cx, D, Ex)
    return Fx

def simple_pacejka_lateral(params, alpha, Fz, side_sign=1.0):
    mu_y = params['mu_y']
    Ky0  = params['K_y0']
    Cy   = params.get('C_y', 1.3)
    Ey   = params.get('E_y', 0.0)

    D = mu_y * Fz
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6
    B = Ky0 / (Cy * D_safe)

    Fy = pacejka_BCDE(alpha, B, Cy, D, Ey)
    return side_sign * Fy

# ------------------------------------------------------------
# USER PARAMETERS
# ------------------------------------------------------------

tyre_params = {
    "front":{
        "mu_y": 1.4,
        "K_y0": 50000,   # try 20000, 40000 to see effect on slip angles
        "C_y": 1.3,
        "E_y": -3.0,

        "mu_x": 1.4,
        "K_x0": 50000,
        "C_x": 1.3,
        "E_x": -3.0,
    },

    "rear":{
        "mu_y": 1.7,
        "K_y0": 80000,   # try 20000, 40000 to see effect on slip angles
        "C_y": 1.3,
        "E_y": -2.0,

        "mu_x": 1.7,
        "K_x0": 80000,
        "C_x": 1.3,
        "E_x": -2.0,
    }
}

Fz = 3500.0   # Normal load for testing

# Sweep ranges
alpha_range = np.deg2rad(np.linspace(-20, 20, 300))
kappa_range = np.linspace(-0.2, 0.20, 100)

# ------------------------------------------------------------
# Proper CasADi functions (NO free variables)
# ------------------------------------------------------------

alpha_sym = ca.MX.sym("alpha")
Fz_sym    = ca.MX.sym("Fz")
kappa_sym = ca.MX.sym("kappa")

Fx_expr, Fy_expr = simple_pacejka(tyre_params["rear"], kappa_sym, alpha_sym,  Fz_sym, combined=True)

Fy_fun = ca.Function("Fy_fun", [alpha_sym, kappa_sym, Fz_sym], [Fy_expr])
Fx_fun = ca.Function("Fx_fun", [kappa_sym, alpha_sym, Fz_sym], [Fx_expr])

# ------------------------------------------------------------
# Evaluate curves
# ------------------------------------------------------------
plt.figure(figsize=(7,5))

Fx_vals = np.array([float(Fx_fun(k,0, Fz)) for k in kappa_range])


plt.plot(np.rad2deg(kappa_range), Fx_vals)

plt.xlabel("Slip angle α [deg]")
plt.ylabel("Lateral force Fy [N]")
plt.title(f"Lateral Tyre Curve (Fz = {Fz:.0f} N)")
plt.grid(True)
plt.show()
# ------------------------------------------------------------
# Plot Lateral Force vs Slip Angle
# ------------------------------------------------------------

