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
dt_mdl = build_planar_doubletrack_model(veh, settings)

p_vec_dt = extract_param_vector(veh, dt_mdl["p_names"])

v_0 = 60.0
R     = 80.0

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

if veh["powertrain"]["diff_locking"]: # locked differential
    dt_ss = solve_steady_state(
        model=dt_mdl,
        params=p_vec_dt,

        # Fix states
        x_fixed={"s": 0.0, "vy": 0.0, "r": 0.0},

        # Inputs are free
        u_fixed={"delta": 0.0, "r_pedal": 1.0},

        # Unknown states and inputs
        x_unknown=["v", "w_fl", "w_fr", "w_r"],
        u_unknown=[],

        # Steady-state dynamic conditions (one eq per state)
        zero_derivatives=["v", "w_fl", "w_fr", "w_r"],

        # Geometric steady-state condition: curvature constraint
        extra_constraints=[
        ],

        initial_guess = {
            "v": v_0,
            "w_fl": v_0 / roll_rad_f,
            "w_fr": v_0 / roll_rad_f,
            "w_r": v_0 / roll_rad_r
        }
    )

else:
        dt_ss = solve_steady_state(
        model=dt_mdl,
        params=p_vec_dt,

        # Fixed states
         x_fixed={"s": 0.0, "vy": 0.0, "r": 0.0},

        # Inputs
        u_fixed={"delta": 0.0, "r_pedal": 1.0},

        # Unknown states and inputs
        x_unknown=["v", "w_fl", "w_fr", "w_rl", "w_rr"],
        u_unknown=[],

        # Steady-state dynamic conditions (one eq per state)
        zero_derivatives=["v", "w_fl", "w_fr", "w_rl", "w_rr"],

        # Geometric steady-state condition: curvature constraint
        extra_constraints=[
        ],

        initial_guess = {
            "v": v_0,
            "w_fl": v_0 / roll_rad_f,
            "w_fr": v_0 / roll_rad_f,
            "w_rl": v_0 / roll_rad_r,
            "w_rr": v_0 / roll_rad_r
        }
    )


print("Steady state solution:")
print("x =", dt_ss["x"])
print("u =", dt_ss["u"])
print(f"\nMax speed: {dt_ss["x"][1]:.4f} m/s")
