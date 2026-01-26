import numpy as np
import matplotlib.pyplot as plt

from models.planar.doubletrack.planar_doubletrack_new import build_planar_doubletrack_model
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

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

ss = solve_steady_state(
    model=model,
    params=p_vec,

    x_fixed={
        "s": 0.0,
        "vy": 0.0,
        "r": 0.0,
    },

    u_fixed={
        "r_pedal": 1.0,   # full throttle
        "delta": 0.0,     # straight line
    },

    # unknowns to solve
    x_unknown=["v", "w_rl", "w_rr"],

    u_unknown = [],

    # steady state conditions
    zero_derivatives=[
        "v",      # long. equilibrium => net force = 0
        "w_rl",   # wheel rotational equilibrium
        "w_rr",
    ],
)


print("Steady state solution:")
print("x =", ss["x"])
print("u =", ss["u"])
