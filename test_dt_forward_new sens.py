import numpy as np
import matplotlib.pyplot as plt
import casadi as ca

from models.planar.doubletrack.planar_doubletrack_new import build_planar_doubletrack_model
from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings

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

# -----------------------------
# CASADI FUNCTIONS
x  = model["x"]
u  = model["u"]
p  = model["p"]
xdot = model["x_dot"]

f  = ca.Function("f",  [x,u,p], [xdot])
Jx = ca.Function("Jx", [x,u,p], [ca.jacobian(xdot, x)])
Jp = ca.Function("Jp", [x,u,p], [ca.jacobian(xdot, p)])

# -----------------------------
# STEP STEER INPUT
dt = 0.001
N  = 5000
t  = np.linspace(0, N*dt, N)

u_traj = np.zeros((N, 2))
u_traj[:,1] = 0.0    # throttle=0

delta_final = np.deg2rad(5)
t_start = 1.0
t_ramp  = 2.0

delta = np.zeros(N)
mask = (t >= t_start) & (t < t_start+t_ramp)
delta[mask] = delta_final * (t[mask]-t_start) / t_ramp
delta[t >= t_start+t_ramp] = delta_final

u_traj[:,0] = delta

# -----------------------------
# INITIAL STATE
roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

v0 = 30
x0 = np.array([
    0.0,
    v0,
    0.0,
    0.0,
    v0/roll_rad_f,
    v0/roll_rad_f,
    v0/roll_rad_r,
    v0/roll_rad_r
], dtype=float)

# -----------------------------
# Sensitivity Variables
n_states = x0.size
n_params = model["p"].numel()

S = np.zeros((n_states, n_params))   # THIS IS NUMPY, GOOD
X_hist = []
S_hist = []

x_val = x0.copy()

# -----------------------------
# RK4 + Sensitivity Integration
def rk4_step_with_sens(x_val, S_val, u_val, p_val, dt):
    x_dm = ca.DM(x_val)
    u_dm = ca.DM(u_val)
    p_dm = ca.DM(p_val)

    # ---- STATE RK4 ----
    k1 = f(x_dm,           u_dm, p_dm)
    k2 = f(x_dm + dt/2*k1, u_dm, p_dm)
    k3 = f(x_dm + dt/2*k2, u_dm, p_dm)
    k4 = f(x_dm + dt*k3,   u_dm, p_dm)

    x_next = x_dm + dt/6*(k1 + 2*k2 + 2*k3 + k4)

    # ---- SENSITIVITY ----
    A = Jx(x_dm, u_dm, p_dm).full()   # numpy
    B = Jp(x_dm, u_dm, p_dm).full()   # numpy

    S_dot = A @ S_val + B
    S_next = S_val + dt * S_dot

    return np.array(x_next).flatten(), S_next

# -----------------------------
# SIMULATE WITH SENSITIVITIES
for k in range(N):
    u_k = u_traj[k]

    x_val, S = rk4_step_with_sens(x_val, S, u_k, p_vec, dt)

    X_hist.append(x_val.copy())
    S_hist.append(S.copy())


# -----------------------------
# EXTRACT SENSITIVITY
idx_r = 3   # yaw rate
idx_Ky = model["p_names"].index("tyres.front.K_y0")

curve = [S_hist[k][idx_r, idx_Ky] for k in range(N)]

# -----------------------------
# PLOT
plt.plot(t, curve)
plt.title("Sensitivity of yaw rate to K_y0")
plt.xlabel("time [s]")


# -----------------------------------------
# Yaw rate trajectory (for reference)
# -----------------------------------------
yaw_rate_curve = [X_hist[k][3] for k in range(N)]

plt.figure()
plt.plot(t, yaw_rate_curve)
plt.title("Yaw rate response to step steer")
plt.xlabel("time [s]")
plt.ylabel("r [rad/s]")
plt.grid(True)
plt.show()





