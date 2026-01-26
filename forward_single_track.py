import numpy as np
import matplotlib.pyplot as plt

from models.planar.singletrack.planar_singletrack import build_planar_singletrack_model
from simulation.ODESimulator import ODESimulator

from utils.plot_utils import plot_states, plot_inputs
from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from core.outputs import make_output_functions

# -----------------------------
# Vehicle Parameters
veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

# -----------------------------
# Model Settings
settings = load_model_settings("data/settings/model_settings.yaml")

# -----------------------------
# Build Vehicle Model

model = build_planar_singletrack_model(veh, settings)

out_fun = make_output_functions(model) # additional outputs (optional)

p_vec = extract_param_vector(veh, model["p_names"])

sim = ODESimulator(model, dt=0.05, params=p_vec, method="rk4")

# -----------------------------
# Manoeuvre: ramp steer (vectorized)
# -----------------------------
N  = 10000
dt = sim.dt
t  = np.linspace(0, N*dt, N)

u_traj = np.zeros((N, 2))

delta_final = 0.04110697
t_start     = 0
t_ramp      = 0

delta = np.zeros(N)

# where ramp begins
ramp_mask = (t >= t_start) & (t < t_start + t_ramp)
delta[ramp_mask] = delta_final * (t[ramp_mask] - t_start) / t_ramp

# after ramp finished
delta[t >= t_start + t_ramp] = delta_final

u_traj[:, 0] = 0.04555111

u_traj[:, 1] = 0.00197987    # constant throttle

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

v0 = 20
w0_f = v0 / roll_rad_f
w0_r = v0 / roll_rad_r

# Locked Diff
x0 = np.array([
    0.0,     # s
    v0,      # v
    -2.47159514e-02,     # vy
    0.2,     # r
    w0_f,    # w_f
    w0_r,    # w_r
], dtype=float)

X, t_hist = sim.simulate(x0, u_traj)

# -----------------------------------------------------------
# Compute selected outputs (using new modular output functions)
# -----------------------------------------------------------

output_names = model["out_names"]   # e.g. ["Mz"]
out_values = {name: np.zeros(N) for name in output_names}

for i in range(N):
    x_i = X[i]
    u_i = u_traj[i]
    for name, func in out_fun.items():
        out_values[name][i] = float(func(x_i, u_i, p_vec))

# pad final sample for plotting consistency (optional)
for name in out_values:
    out_values[name] = np.hstack([out_values[name], out_values[name][-1]])

# -----------------------------------------------------------
# Plot STATES
# -----------------------------------------------------------
fig_states = plt.figure(figsize=(10, 6))
plt.suptitle("Vehicle States")

plt.subplot(3,1,1)
plt.plot(t_hist, X[:,1])
plt.ylabel("vx [m/s]")
plt.grid()

plt.subplot(3,1,2)
plt.plot(t_hist, X[:,2], label="vy")
plt.plot(t_hist, X[:,3], label="r")
plt.legend()
plt.grid()

plt.subplot(3,1,3)
plt.plot(t_hist, X[:,0])
plt.ylabel("s [m]")
plt.xlabel("t [s]")
plt.grid()

plt.tight_layout(rect=[0, 0, 1, 0.97])

fig_state2s = plt.figure(figsize=(10, 6))
plt.suptitle("Vehicle States")

plt.subplot(2,1,1)
plt.plot(t_hist, X[:,4])
plt.ylabel("w_f")
plt.legend()
plt.grid()

plt.subplot(2,1,2)
plt.plot(t_hist, X[:,5])
plt.ylabel("w_r")
plt.legend()
plt.grid()


plt.tight_layout(rect=[0, 0, 1, 0.97])

# -----------------------------------------------------------
# Plot INPUTS
# -----------------------------------------------------------
fig_inputs = plt.figure(figsize=(10,4))
plt.title("Inputs")

plt.plot(t_hist[:-1], u_traj[:,0], label="steer")
plt.plot(t_hist[:-1], u_traj[:,1], label="r_pedal")
plt.legend()
plt.grid()
plt.tight_layout()

# -----------------------------------------------------------
# Plot OUTPUT SIGNALS (one subplot per selected output)
# -----------------------------------------------------------
num_out = len(output_names)

if num_out != 0:

    fig_outputs, axes = plt.subplots(
        num_out, 1, figsize=(10, 3*num_out), sharex=True
    )

    # If only one output, axes is not a list
    if num_out == 1:
        axes = [axes]

    for ax, name in zip(axes, output_names):
        ax.plot(t_hist[:-1], out_values[name][:-1], label=name)
        ax.set_ylabel(name)
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time [s]")
    plt.tight_layout()

plt.show()

from anim import anim_veh

anim_veh(t_hist, X, veh)

