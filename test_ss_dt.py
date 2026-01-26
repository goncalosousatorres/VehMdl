import numpy as np
import matplotlib.pyplot as plt

from models.planar.doubletrack.planar_doubletrack_old import build_planar_doubletrack_model
from simulation.ODESimulator import ODESimulator

from utils.plot_utils import plot_states, plot_inputs
from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from core.outputs import make_output_functions
from simulation.steady_state_solver import solve_steady_state

# -----------------------------
# Vehicle Parameters
veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

# -----------------------------
# Model Settings
settings = load_model_settings("data/settings/model_settings.yaml")

# -----------------------------
# Build Vehicle Model

model = build_planar_doubletrack_model(veh, settings)

p_vec = extract_param_vector(veh, model["p_names"])

v_ref = 10.0
R     = 200.0

ss = solve_steady_state(
    model=model,
    params=p_vec,

    # Fix only states that MUST be fixed
    x_fixed={"s": 0, "v": v_ref},

    u_fixed={
    },

    # Unknown vehicle states to solve
    x_unknown=["vy", "r"],

    # Unknown steering
    u_unknown=["delta", "r_pedal"],

    # Steady-state derivatives
    zero_derivatives=["vy", "r", "v"],


    extra_constraints=[
        ("r", "==", v_ref / R),  # curvature constraint
    ]
)


print("Steady state solution:")
print("x =", ss["x"])
print("u =", ss["u"])
