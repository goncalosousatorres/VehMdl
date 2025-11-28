
import numpy as np
import matplotlib.pyplot as plt

# Forward model
from models.planar.planar_singletrack import (
    build_planar_forward_model,
    make_output_functions
)

from utils.plot_utils import plot_states, plot_inputs

# Simulator
from simulation.ODESimulator import ODESimulator

# NumPy inverse dynamics
from models.planar.planar_inverse_numpy import compute_inverse_forces_numpy


# ============================================================
#   1. Define model settings
# ============================================================
model_settings = {
    "aero_drag": True,
    "aero_downforce": True,
    "front_lat_tire_model": "pacejka",     # or "linear"
    "front_long_tire_model": "pacejka",     # or "linear"
    "rear_lat_tire_model": "pacejka",      # future use
    "rear_long_tire_model": "pacejka",      # future use
    "load_transfer": False,
    "combined_slip": False,
    "double_track": False
}

# ============================================================
#   1. Define vehicle parameters
# ============================================================
params = {
    'm':   300.0,
    'Iz':  200.0,
    'lf':  1.2,
    'lr':  1.3,
    'CxA': 1,
    'CzA': 0,
    'rho': 1.225
}

# Convert to CasADi vector
p_vec = np.array([
    params['m'],
    params['Iz'],
    params['lf'],
    params['lr'],
    params['CxA'],
    1.0,   # ClA, unused for inverse tests
    params['rho'],
    10.0,  # B
    1.3,   # C
    1.0,   # D
    0.0    # E
])


# ============================================================
#   2. Build forward model + simulator
# ============================================================
model = build_planar_forward_model(model_settings)
f_slip, f_forces, f_misc = make_output_functions(model)

sim = ODESimulator(model, dt=0.01, params=p_vec, method="cvodes")


# ============================================================
#   3. Define manoeuvre
# ============================================================
N = 20000
u_traj = np.zeros((N, 3))

# Longitudinal force (accelerate)
u_traj[:, 0] = 551.2          # F_drive
u_traj[:, 1] = 0.0            # F_brake

# Steering: sinusoidal sweep
t = np.linspace(0, N*0.01, N)
delta = np.zeros(N)
delta[100:] = 1.29395085e-02   # 3-degree step at t = 1.0s
u_traj[:,2] = delta

# ============================================================
#   4. Simulate forward dynamics
# ============================================================
x0 = [0, 0, 0, 0]   # initial [s, v, vy, r]

X, t = sim.simulate(x0, u_traj)


# ============================================================
#   5. Compute outputs externally (slips + forces)
# ============================================================

# slips and forces have N samples (one per input)
# but X has N+1 states, so we evaluate only on first N
slips = np.zeros((N, 2))
forces_MF = np.zeros((N, 2))

for i in range(N):
    slips[i] = np.array(f_slip(X[i], u_traj[i], p_vec)).flatten()
    forces_MF[i] = np.array(f_forces(X[i], u_traj[i], p_vec)).flatten()

# pad to length N+1 so everything matches X and t
slips = np.vstack([slips, slips[-1]])
forces_MF = np.vstack([forces_MF, forces_MF[-1]])


# ============================================================
#   6. Build synthetic sensor measurements (v_dot, vy_dot, r_dot)
# ============================================================

dt = sim.dt
v  = X[:,1]
vy = X[:,2]
r  = X[:,3]

v_dot  = np.gradient(v, dt)
vy_dot = np.gradient(vy, dt)
r_dot  = np.gradient(r, dt)

delta  = u_traj[:,2]


# ============================================================
#   7. PLOTS (forward model only)
# ============================================================

plt.figure(figsize=(14, 10))

# (1) Front & Rear Lateral Force
plt.subplot(3,1,1)
plt.plot(t, forces_MF[:,0], label="MF: Fyf (front)")
plt.plot(t, forces_MF[:,1], label="MF: Fyr (rear)")
plt.ylabel("Lateral Forces [N]")
plt.grid(True)
plt.legend()

# (2) Slip angles
plt.subplot(3,1,2)
plt.plot(t, slips[:,0], label="alpha_f")
plt.plot(t, slips[:,1], label="alpha_r")
plt.ylabel("Slip Angles [rad]")
plt.grid(True)
plt.legend()

# (3) States
fig_states = plot_states(model, t, X)

# (4) Inputs
fig_inputs = plot_inputs(model, t, u_traj)

plt.tight_layout()
plt.show()


# ============================================================
#   8. Save synthetic sensor data
# ============================================================

np.savez("synthetic_sensors.npz",
         t=t,
         v=v,
         vy=vy,
         r=r,
         v_dot=v_dot,
         vy_dot=vy_dot,
         r_dot=r_dot,
         delta=delta)

print("Saved synthetic sensor data to synthetic_sensors.npz")
