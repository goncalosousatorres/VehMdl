
import numpy as np
import matplotlib.pyplot as plt

# Forward model
from models.planar.planar_forward import (
    build_planar_forward_model,
    make_forward_function,
    make_output_functions
)

# Simulator
from simulation.planar_simulator import PlanarSimulator

# NumPy inverse dynamics
from models.planar.planar_inverse_numpy import compute_inverse_forces_numpy


# ============================================================
#   1. Define vehicle parameters
# ============================================================
params = {
    'm':   300.0,
    'Iz':  200.0,
    'lf':  1.2,
    'lr':  1.3,
    'CdA': 0,
    'rho': 1.225
}

# Convert to CasADi vector
p_vec = np.array([
    params['m'],
    params['Iz'],
    params['lf'],
    params['lr'],
    params['CdA'],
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
model = build_planar_forward_model()
f_forward = make_forward_function(model)
f_slip, f_forces, f_misc = make_output_functions(model)

sim = PlanarSimulator(f_forward, dt=0.01, params=p_vec)


# ============================================================
#   3. Define manoeuvre
# ============================================================
N = 2000
u_traj = np.zeros((N, 3))

# Longitudinal force (accelerate)
u_traj[:, 0] = 0.0          # F_drive
u_traj[:, 1] = 0.0            # F_brake

# Steering: sinusoidal sweep
t = np.linspace(0, N*0.01, N)
delta = np.zeros(N)
delta[100:] = 0.05   # 3-degree step at t = 1.0s
u_traj[:,2] = delta

plt.figure(figsize=(10,4))
plt.plot(t, u_traj[:,2])
plt.title("Steering Input")
plt.ylabel("delta [rad]")
plt.xlabel("time [s]")
plt.grid(True)
plt.show()

# ============================================================
#   4. Simulate forward dynamics
# ============================================================
x0 = [0, 10, 0, 0]   # initial [s, v, vy, r]
sim.reset(x0)

sim.simulate(
    u_traj,
    output_functions={
        "slip_angles": f_slip,
        "forces_MF": f_forces
    }
)

# Retrieve forward results
X  = sim.log['x']               # states
F_MF = sim.log['forces_MF']     # [Fyf_F, Fyr_F]
slips = sim.log['slip_angles']  # [alpha_f, alpha_r]
t = sim.log['t']


# ============================================================
#   5. Construct synthetic sensor measurements
# ============================================================
dt = sim.dt

# Finite-difference accelerations (as if from IMU)
v     = X[:,1]
vy    = X[:,2]
r     = X[:,3]

v_dot     = np.gradient(v, dt)
vy_dot    = np.gradient(vy, dt)
r_dot     = np.gradient(r, dt)

delta     = u_traj[:,2]


# ============================================================
#   6. Apply NUMPY INVERSE DYNAMICS
# ============================================================
Fx_inv      = np.zeros(N+1)
Fyf_inv     = np.zeros(N+1)
Fyr_inv     = np.zeros(N+1)
alpha_f_inv = np.zeros(N+1)
alpha_r_inv = np.zeros(N+1)

for i in range(N):
    Fx_inv[i], Fyf_inv[i], Fyr_inv[i], af, ar = compute_inverse_forces_numpy(
        v[i], vy[i], r[i],
        v_dot[i], vy_dot[i], r_dot[i],
        delta[i],
        params
    )
    alpha_f_inv[i] = af
    alpha_r_inv[i] = ar


# ============================================================
#   7. Compare MF forces vs inverse forces
# ============================================================

plt.figure(figsize=(14, 10))

# Front lateral force
plt.subplot(3,1,1)
plt.plot(t, F_MF[:,0], label="MF Fyf (true)")
plt.plot(t, Fyf_inv, '--', label="Inverse Fyf")
plt.ylabel("Front Lateral Force [N]")
plt.grid(True)
plt.legend()

# Rear lateral force
plt.subplot(3,1,2)
plt.plot(t, F_MF[:,1], label="MF Fyr (true)")
plt.plot(t, Fyr_inv, '--', label="Inverse Fyr")
plt.ylabel("Rear Lateral Force [N]")
plt.grid(True)
plt.legend()

# Slip angles
plt.subplot(3,1,3)
plt.plot(t, slips[:,0], label="alpha_f (true)")
plt.plot(t, alpha_f_inv, '--', label="alpha_f (inverse)")
plt.plot(t, slips[:,1], label="alpha_r (true)")
plt.plot(t, alpha_r_inv, '--', label="alpha_r (inverse)")
plt.ylabel("Slip Angles [rad]")
plt.xlabel("Time [s]")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
#   8. Save synthetic sensor data for later use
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
