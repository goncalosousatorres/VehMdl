import numpy as np

from models.planar.planar_doubletrack import build_planar_doubletrack_model
from simulation.steady_state_solver import solve_steady_state

# same params as above
params = {
    "m":  300.0,
    "Iz": 200.0,
    "lf": 1.2,
    "lr": 1.3,
    "tf": 1.4,
    "tr": 1.4,
    "CdA": 0.0,
    "ClA": 0.0,
    "rho": 1.225,
}

p_vec = np.array([
    params["m"],
    params["Iz"],
    params["lf"],
    params["lr"],
    params["tf"],
    params["tr"],
    params["CdA"],
    params["ClA"],
    params["rho"],
    10.0,  # B
    1.3,   # C
    1.0,   # D
    0.0    # E
])


model = build_planar_doubletrack_model()

v_ref = 30.0
R     = 200.0

ss = solve_steady_state(
    model=model,
    params=p_vec,
    x_fixed={"s": 0.0, "v": v_ref},
    u_fixed={"F_drive": 0.0, "F_brake": 0.0},
    x_unknown=["vy", "r"],
    u_unknown=["delta"],
    zero_derivatives=["vy", "r"],
    extra_constraints=[("r", "==", v_ref / R)],
)

print("x_ss =", ss["x"])
print("u_ss =", ss["u"])
print("x_dot_ss =", ss["x_dot"])
print("vy_dot, r_dot ~", ss["x_dot"][2], ss["x_dot"][3])
