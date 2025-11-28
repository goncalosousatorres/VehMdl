from models.tyres.simple_pac import simple_pacejka
import numpy as np
from matplotlib import pyplot as plt


tyre = {
    "mu_x": 1.10,
    "Kx_0": 90000.0,
    "C_x": 1.7,
    "E_x": 0.0,
    "mu_y": 1.20,
    "Ky_0": 80000.0,
    "C_y": 1.30,
    "E_y": 0.0
    }

Fz_test = 4000.0  # typical wheel load in N

# ============================================================
# 1) Fx vs kappa
# ============================================================
kappa_vals = np.linspace(-0.2, 0.2, 200)
alpha = 0
Fx_vals = []
for k in kappa_vals:
    Fx, Fy = simple_pacejka(tyre, k, alpha, Fz_test)
    Fx_vals.append(float(Fx))

# ============================================================
# 2) Fy vs alpha (left and right tyres)
# ============================================================
Fy_vals  = []
alpha_vals = np.deg2rad(np.linspace(-15, 15, 200))
k = 0
for a in alpha_vals:
    Fx, Fy = simple_pacejka(tyre, k, a, Fz_test)
    Fy_vals.append(float(Fy))



# ============================================================
# PLOTTING
# ============================================================
fig, axs = plt.subplots(3, 1, figsize=(7, 12))

# -- Fx vs kappa
axs[0].plot(kappa_vals, Fx_vals)
axs[0].set_title("Fx vs kappa (simplified Pacejka)")
axs[0].set_xlabel("kappa [-]")
axs[0].set_ylabel("Fx [N]")
axs[0].grid()

# -- Fy vs alpha
axs[1].plot(np.rad2deg(alpha_vals), Fy_vals,  label="Left tyre (+1 sign)")
axs[1].set_title("Fy vs alpha (left vs right)")
axs[1].set_xlabel("alpha [deg]")
axs[1].set_ylabel("Fy [N]")
axs[1].grid()
axs[1].legend()


plt.tight_layout()
plt.show()