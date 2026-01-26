import numpy as np
import matplotlib.pyplot as plt

from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model
from models.planar.singletrack.planar_singletrack import build_planar_singletrack_model

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings

from simulation.steady_state_solver import solve_steady_state

# -----------------------------
# Vehicle Parameters
veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

# -----------------------------
# Model Settings
settings = load_model_settings("data/settings/model_settings.yaml")

# -----------------------------
# Build Vehicle Model
st_mdl = build_planar_singletrack_model(veh, settings)

p_vec_st = extract_param_vector(veh, st_mdl["p_names"])

v_ref = 20.0
R     = 100.0

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']


st_ss = solve_steady_state(
    model=st_mdl,
    params=p_vec_st,

    # Fix arc length and speed only
    x_fixed={"s": 0.0, "v": v_ref, "r": v_ref/R},

    # Inputs are free
    u_fixed={},

    # Unknown states and inputs
    x_unknown=["vy", "w_f", "w_r"],
    u_unknown=["delta", "r_pedal"],

    # Steady-state dynamic conditions (one eq per state)
    zero_derivatives=["v", "vy", "r", "w_f","w_r"],

    # Geometric steady-state condition: curvature constraint
    extra_constraints=[
    ],

    initial_guess = {
        "vy": 0.1,
        "w_f": v_ref / roll_rad_f,
        "w_r": v_ref / roll_rad_f,
        "delta": np.arctan(veh["geometry"]["l"]/R),
        "r_pedal": 0.2,
    }
)

print("Steady state solution:")
print("x =", st_ss["x"])
print("u =", st_ss["u"])
print(f"\nDesired yaw rate: {v_ref/R:.4f} rad/s")
print(f"Achieved yaw rate: {st_ss['x'][st_ss['x_names'].index('r')]:.4f} rad/s")
print(f"Steering angle: {st_ss['u'][st_ss['u_names'].index('delta')]:.4f} rad ({np.degrees(st_ss['u'][st_ss['u_names'].index('delta')]):.2f} deg)")
