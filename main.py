import numpy as np
import matplotlib.pyplot as plt

from models.planar.planar_mdl import build_planar_model, PlanarVehicleModel
from models.planar.planar_fcn import make_forward_function as make_planar_forward
from models.planar.planar_fcn import make_output_functions as make_outputs

def test_planar_model(p):
    T = 10.0
    dt = 0.001
    N = int(T / dt)
    t_hist = np.linspace(0, T, N+1)

    nu = 3  # [F_drive, F_brake, delta]
    u_traj = np.zeros((N, nu))
    u_traj[:, 0] = 000.0   # drive force
    u_traj[:, 1] = 0.0      # brake

    # --- Ramp steer ---
    delta_final = 0.1       # final steering angle (rad)
    t_start = 1.0
    t_end   = 3.0
    ramp_duration = t_end - t_start

    '''
    for i in range(N):
        t = t_hist[i]

        if t < t_start:
            delta = 0.0

        elif t < t_end:
            # Linear ramp: 0 → delta_final over [1, 3] seconds
            delta = delta_final * (t - t_start) / ramp_duration

        else:
            delta = delta_final

        u_traj[i, 2] = delta
    '''

    # --- Step steer ---
    for i in range(N):
        t = t_hist[i]

        if t < t_start:
            delta = 0.0

        else:
            delta = delta_final

        u_traj[i, 2] = delta


    # Build model + functions
    model = build_planar_model()
    f_fwd = make_planar_forward(model)
    f_slip, f_forces, f_down, f_x = make_outputs(model)

    vehicle = PlanarVehicleModel(model, f_fwd, dt=dt, params=p)

    Vx0 = 20.0
    vehicle.set_state(np.array([0.0, Vx0, 0.0, 0.0]))  # initial state

    # Run simulation with logging
    x_hist = vehicle.simulate(u_traj)

    # --- Simple state plots ---
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(t_hist, x_hist[:, 1])
    axs[0].set_ylabel("vx [m/s]")
    axs[0].grid()

    axs[1].plot(t_hist, x_hist[:, 2])
    axs[1].set_ylabel("vy [m/s]")
    axs[1].grid()

    axs[2].plot(t_hist, x_hist[:, 3])
    axs[2].set_ylabel("Yaw rate [rad/s]")
    axs[2].set_xlabel("Time [s]")
    axs[2].grid()

    axs[3].plot(t_hist, x_hist[:,1] * x_hist[:, 3])
    axs[3].set_ylabel("Lateral Acceleration [m/s²]")
    axs[3].set_xlabel("Time [s]")
    axs[3].grid()

    fig.suptitle("Planar Vehicle States")

    # --- Simple input plots ---
    fig2, axs2 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axs2[0].plot(t_hist[:-1], u_traj[:, 0])
    axs2[0].set_ylabel("F_drive [N]")
    axs2[0].grid()

    axs2[1].plot(t_hist[:-1], u_traj[:, 1])
    axs2[1].set_ylabel("F_brake [N]")
    axs2[1].grid()

    axs2[2].plot(t_hist[:-1], u_traj[:, 2])
    axs2[2].set_ylabel("Steering δ [rad]")
    axs2[2].set_xlabel("Time [s]")
    axs2[2].grid()

    fig2.suptitle("Planar Vehicle Inputs")

    
    plt.tight_layout()
    plt.show()





def test_lat_model():
    # === 1. Build model and function ===
    lat_model = build_lateral_model()
    f_lat = make_lat_forward(lat_model)

    # === 2. Parameters: m, Iz, lf, lr, Cf, Cr, Vx ===
    p_lat = np.array([1200.0, 1500.0, 1.2, 1.6, 60000.0, 60000.0, 20.0])  # 20 m/s

    # === 3. Simulation setup ===
    dt = 0.01
    T = 5.0
    N = int(T / dt)
    t_hist = np.linspace(0, T, N+1)

    # === 4. Initial state ===
    x = np.array([0.0, 0.0])  # vy, r
    x_hist = np.zeros((N+1, 2))
    x_hist[0] = x

    # === 5. Define steering input δ(t) ===
    def steering_input(t):
        if t < 1.0:
            return 0.0
        elif t < 2.5:
            return 0.05  # step input (~2.9 deg)
        else:
            return 0.0

    delta_hist = np.zeros(N+1)

    # === 6. Simulation loop ===
    for i in range(N):
        t = t_hist[i]
        delta = steering_input(t)
        delta_hist[i] = delta

        u = np.array([delta])
        x_dot = f_lat(x, u, p_lat)
        x = x + dt * np.array(x_dot).flatten()
        x_hist[i+1] = x

    # === 7. Plot results ===
    vy_hist = x_hist[:,0]
    r_hist = x_hist[:,1]

    plt.figure(figsize=(10,6))
    plt.subplot(3,1,1)
    plt.plot(t_hist, delta_hist, label="Steering δ [rad]")
    plt.ylabel("δ [rad]")
    plt.grid()

    plt.subplot(3,1,2)
    plt.plot(t_hist, vy_hist, label="Lateral Velocity vy")
    plt.ylabel("vy [m/s]")
    plt.grid()

    plt.subplot(3,1,3)
    plt.plot(t_hist, r_hist, label="Yaw Rate r")
    plt.xlabel("Time [s]")
    plt.ylabel("r [rad/s]")
    plt.grid()

    plt.tight_layout()
    plt.show()

def test_long_model():
    # Build symbolic core
    model = build_vehicle_model()

    # Create forward and inverse wrappers
    f_fwd = make_long_forward(model)
    f_inv = make_inverse_drive_function(model)

    # === Simulation parameters ===
    dt = 0.01      # time step [s]
    T = 5.0        # total duration [s]
    N = int(T / dt)

    # === Initialize storage ===
    x_hist = np.zeros((N+1, 2))   # [s, v]
    v_dot_hist = np.zeros(N+1)
    F_est_hist = np.zeros(N+1)
    t_hist = np.linspace(0, T, N+1)

    # Parameters: mass, Cd, A, rho
    p = np.array([1200.0, 0.3, 2.2, 1.225])

    # === Initial conditions ===
    x = np.array([0.0, 0.0])  # s=0, v=0
    x_hist[0] = x


    def F_drive_true(t):
        """
        Simulate a time-varying throttle input:
        - 0–1 s: ramp up
        - 1–3 s: constant push
        - 3–4 s: sinusoidal modulation
        - 4–5 s: ramp down
        """
        if t < 1.0:
            return 3000.0 * t               # ramp up
        elif t < 3.0:
            return 3000.0                   # hold
        elif t < 4.0:
            return 3000.0 + 1000.0 * np.sin(10 * np.pi * (t - 3.0))  # wiggle
        else:
            return max(0.0, 3000.0 - 3000.0 * (t - 4.0))  # ramp down

    F_brake = 0.0
    F_drive_hist = np.zeros(N+1)

    # === Forward simulation ===
    for i in range(N):
        t = t_hist[i]
        F_drive = F_drive_true(t)
        F_drive_hist[i] = F_drive

        u = np.array([F_drive, F_brake])
        x_dot = f_fwd(x, u, p)
        x = x + dt * np.array(x_dot).flatten()
        x_hist[i+1] = x





    # === Compute v_dot numerically ===
    v_hist = x_hist[:, 1]
    v_dot_hist = np.gradient(v_hist, dt)

    # === Inverse estimation of F_drive ===
    for i in range(N+1):
        xi = x_hist[i]
        v_dot_i = v_dot_hist[i]
        F_est_hist[i] = float(f_inv(xi, v_dot_i, F_brake, p))

    # === Plot results ===
    plt.figure(figsize=(10,6))

    plt.subplot(2, 1, 1)
    plt.plot(t_hist, v_hist, label="Velocity [m/s]")
    plt.ylabel("Velocity")
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.plot(t_hist, F_est_hist, label="Estimated F_drive")
    plt.plot(t_hist, F_drive_hist, 'r--', label="True F_drive")
    plt.xlabel("Time [s]")
    plt.ylabel("Drive Force [N]")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    # === Parameters ===
    m = 1420.0
    Iz = 1960.0
    lf = 1.75
    lr = 2.0
    CdA = 0.0
    ClA = 0.0
    rho = 1.225
    #Cf = 60000.0
    #Cr = 60000.0

    # Tyre Parameters (Pacejka Lite)
    B = 9.0
    C = 2.6
    D = 1.3
    E = 1.0

    p_planar = np.array([m, Iz, lf, lr, CdA, ClA, rho, B, C, D, E])

    #Vx = 20.0 # long speed for lateral model
    #p_lat = np.array([m, Iz, lf, lr, ClA, Cf, Cr, Vx])

    #p_lat = np.array([m, Iz, lf, lr, ClA, Cf, Cr, Vx])

    bFlag = 2 #0 for long, 1 for lat, 2 for planar

    if bFlag == 0:
        test_long_model()
    elif bFlag == 1:
        test_lat_model()
    elif bFlag == 2:
        test_planar_model(p_planar)
