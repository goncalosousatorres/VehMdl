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
# Build Vehicle Models

dt_mdl = build_planar_doubletrack_model(veh, settings)
st_mdl = build_planar_singletrack_model(veh, settings)

p_vec_dt = extract_param_vector(veh, dt_mdl["p_names"])
p_vec_st = extract_param_vector(veh, st_mdl["p_names"])

v_ref = 30.0
R     = 80.0

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

if veh["powertrain"]["diff_locking"]: # locked differential
    dt_ss = solve_steady_state(
        model=dt_mdl,
        params=p_vec_dt,

        # Fix arc length and speed only
        x_fixed={"s": 0.0, "v": v_ref, "r": v_ref/R},

        # Inputs are free
        u_fixed={},

        # Unknown states and inputs
        x_unknown=["vy", "w_fl", "w_fr", "w_r"],
        u_unknown=["delta", "r_pedal"],

        # Steady-state dynamic conditions (one eq per state)
        zero_derivatives=["v", "vy", "r", "w_fl", "w_fr", "w_r"],

        # Geometric steady-state condition: curvature constraint
        extra_constraints=[
        ],

        initial_guess = {
            "vy": 0.0,
            "w_fl": v_ref / roll_rad_f,
            "w_fr": v_ref / roll_rad_f,
            "w_r": v_ref / roll_rad_r,
            "delta": np.arctan(veh["geometry"]["l"]/R),
            "r_pedal": 0.01,
        }
    )

else:
        dt_ss = solve_steady_state(
        model=dt_mdl,
        params=p_vec_dt,

        # Fix arc length and speed only
        x_fixed={"s": 0.0, "v": v_ref, "r": v_ref/R},

        # Inputs are free
        u_fixed={},

        # Unknown states and inputs
        x_unknown=["vy", "w_fl", "w_fr", "w_rl", "w_rr"],
        u_unknown=["delta", "r_pedal"],

        # Steady-state dynamic conditions (one eq per state)
        zero_derivatives=["v", "vy", "r", "w_fl", "w_fr", "w_rl", "w_rr"],

        # Geometric steady-state condition: curvature constraint
        extra_constraints=[
        ],

        initial_guess = {
            "vy": 0.0,
            "w_fl": v_ref / roll_rad_f,
            "w_fr": v_ref / roll_rad_f,
            "w_rl": v_ref / roll_rad_r,
            "w_rr": v_ref / roll_rad_r,
            "delta": np.arctan(veh["geometry"]["l"]/R),
            "r_pedal": 0.01,
        }
    )

print("Steady state solution:")
print("x =", dt_ss["x"])
print("u =", dt_ss["u"])
print(f"\nDesired yaw rate: {v_ref/R:.4f} rad/s")
print(f"Achieved yaw rate: {dt_ss['x'][dt_ss['x_names'].index('r')]:.4f} rad/s")
print(f"\nDesired lat acceleration: {v_ref*v_ref/R:.2f} m/s2")
print(f"Achieved lat acceleration: {dt_ss['x'][dt_ss['x_names'].index('v')]*dt_ss['x'][dt_ss['x_names'].index('r')]:.2f} m/s2")
print(f"\nSteering angle: {dt_ss['u'][dt_ss['u_names'].index('delta')]:.4f} rad ({np.degrees(dt_ss['u'][dt_ss['u_names'].index('delta')]):.2f} deg)")
