from models.planar.planar_doubletrack import build_planar_doubletrack_model
from simulation.ODESimulator import ODESimulator
from utils.param_sweep import run_param_sweep, plot_param_sweep_states
import numpy as np
import matplotlib.pyplot as plt

model = build_planar_doubletrack_model()

# Baseline params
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

p0 = np.array([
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

# Create ONE simulator (optimal)
sim = ODESimulator(model, dt=0.01, params=p0, method="rk4")

# Inputs
N = 2000
u_traj = np.zeros((N, 3))
u_traj[:,2] = 0.05   # step steer
x0 = np.array([0, 10, 0, 0])

# Sweep m between values
values = [100, 200, 300, 400]

results = run_param_sweep(
    model=model,
    simulator=sim,
    p0=p0,
    param_name="m",
    values=values,
    x0=x0,
    u_traj=u_traj
)

plot_param_sweep_states(model, results)
plt.show()
