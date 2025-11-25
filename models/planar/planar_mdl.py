import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

def build_planar_model():
    # States
    s   = ca.MX.sym('s')
    v   = ca.MX.sym('v')
    vy  = ca.MX.sym('vy')
    r   = ca.MX.sym('r')
    x = ca.vertcat(s, v, vy, r)

    # Inputs
    F_drive = ca.MX.sym('F_drive')
    F_brake = ca.MX.sym('F_brake')
    delta   = ca.MX.sym('delta')
    u = ca.vertcat(F_drive, F_brake, delta)

    # Parameters
    m   = ca.MX.sym('m')
    Iz  = ca.MX.sym('Iz')
    lf  = ca.MX.sym('lf')
    lr  = ca.MX.sym('lr')
    CdA = ca.MX.sym('CdA')
    ClA = ca.MX.sym('ClA')
    rho = ca.MX.sym('rho')
    #Cf  = ca.MX.sym('Cf')
    #Cr  = ca.MX.sym('Cr')
    #p = ca.vertcat(m, Iz, lf, lr, CdA, ClA, rho, Cf, Cr)

    B  = ca.MX.sym('B')
    C  = ca.MX.sym('C')
    D  = ca.MX.sym('D')
    E  = ca.MX.sym('E')

    p = ca.vertcat(m, Iz, lf, lr, CdA, ClA, rho, B, C, D, E)

    g = 9.81

    # === Regularize v to avoid division by zero ===
    # v ~ |v| but never smaller than ~1e-3
    v_safe = ca.sqrt(v * v + 1e-6)

    # Aerodynamics (use v_safe)
    F_drag = 0.5 * rho * CdA * v**2
    F_down = 0.5 * rho * ClA * v**2

    # Longitudinal forces
    Fx = F_drive - F_brake
    F_long = Fx - F_drag

    # Longitudinal dynamics
    v_dot = F_long / m
    s_dot = v

    # Slip angles (use v_safe in denominator)
    alpha_f = delta - np.atan((vy + lf * r) / v_safe)
    alpha_r = np.atan((lr * r - vy) / v_safe)

    # Calculate maximum force per axle
    Fz_f = (m * g * lr) / (lf + lr) 
    Fz_r = (m * g * lf) / (lf + lr) 

    Df = D * Fz_f
    Dr = D * Fz_r

    #alpha_f = -alpha_f  # Adjust sign convention
    #alpha_r = -alpha_r  # Adjust sign convention

    # Lateral tyre forces
    Fyf = Df*ca.sin(C*ca.atan(B*alpha_f - E*(B*alpha_f-ca.atan(B*alpha_f))))
    Fyr = Dr*ca.sin(C*ca.atan(B*alpha_r - E*(B*alpha_r-ca.atan(B*alpha_r))))

    # Lateral + yaw dynamics
    vy_dot = (Fyf * ca.cos(delta) + Fyr) / m - r * v
    r_dot  = (lf * Fyf - lr * Fyr) / Iz

    ay = vy_dot + r * v


    # Final dynamics
    x_dot = ca.vertcat(s_dot, v_dot, vy_dot, r_dot)

    # Extra expressions for logging
    expr = {
        'alpha_f': alpha_f,
        'alpha_r': alpha_r,
        'Fyf': Fyf,
        'Fyr': Fyr,
        'F_drag': F_drag,
        'F_down': F_down,
        'F_drive': F_drive,
        'F_brake': F_brake,
        'Fx': Fx,
        'vy_dot': vy_dot,
        'r_dot': r_dot,
        'r': r,
        'ay': ay,
    }


    return {
        'x': x,
        'u': u,
        'p': p,
        'x_dot': x_dot,
        'expr': expr
    }


class PlanarVehicleModel:
    def __init__(self, model, f_forward, dt=0.01, params=None):
        self.model = model
        self.f_forward = f_forward
        self.dt = dt
        self.p = params
        self.x = np.zeros(model['x'].shape[0])  # [s, v, vy, r]

    def reset(self):
        """Reset state to zero."""
        self.x = np.zeros(self.model['x'].shape[0])

    def set_state(self,x0):
        """Set initial state."""
        self.x = x0.copy()

    def step(self, u):
        """Euler step."""
        x_dot = self.f_forward(self.x, u, self.p)
        self.x = self.x + self.dt * np.array(x_dot).flatten()

    def simulate(self, u_traj, f_slip=None, f_forces=None):
        """
        Simulate and optionally log tyre forces & slip angles.

        u_traj: (N, 3) array of [F_drive, F_brake, delta].
        """
        N = u_traj.shape[0]
        n_x = self.model['x'].shape[0]

        x_hist = np.zeros((N + 1, n_x))
        x_hist[0] = self.x

        # Optional histories
        Fx_hist = np.zeros(N + 1)
        Fyf_hist = np.zeros(N + 1)
        Fyr_hist = np.zeros(N + 1)
        alpha_f_hist = np.zeros(N + 1)
        alpha_r_hist = np.zeros(N + 1)

        for i in range(N):
            u = u_traj[i]

            # Log outputs BEFORE step, at state x_hist[i]
            Fx_hist[i] = u[0] - u[1]
            if f_slip is not None:
                af, ar = f_slip(self.x, u, self.p)
                alpha_f_hist[i] = float(af)
                alpha_r_hist[i] = float(ar)
            if f_forces is not None:
                Fyf, Fyr = f_forces(self.x, u, self.p)
                Fyf_hist[i] = float(Fyf)
                Fyr_hist[i] = float(Fyr)

            # Integrate
            self.step(u)
            x_hist[i + 1] = self.x

        # Last sample outputs (at final state)
        Fx_hist[-1] = u_traj[-1, 0] - u_traj[-1, 1]
        if f_slip is not None:
            af, ar = f_slip(self.x, u_traj[-1], self.p)
            alpha_f_hist[-1] = float(af)
            alpha_r_hist[-1] = float(ar)
        if f_forces is not None:
            Fyf, Fyr = f_forces(self.x, u_traj[-1], self.p)
            Fyf_hist[-1] = float(Fyf)
            Fyr_hist[-1] = float(Fyr)

        # Save histories internally
        T = N * self.dt
        self.t_hist = np.linspace(0.0, T, N + 1)
        self.x_hist = x_hist
        self.Fx_hist = Fx_hist
        self.Fyf_hist = Fyf_hist
        self.Fyr_hist = Fyr_hist
        self.alpha_f_hist = alpha_f_hist
        self.alpha_r_hist = alpha_r_hist

        return x_hist

    def get_state(self):
        return self.x.copy()

    def plot(self):
        if self.t_hist is None or self.x_hist is None:
            raise RuntimeError("Run simulate() before calling plot().")

        t = self.t_hist

        plt.figure(figsize=(12, 8))

        # Longitudinal speed
        plt.subplot(3, 1, 1)
        plt.plot(t, self.x_hist[:, 1], label="Velocity [m/s]")
        plt.ylabel("v [m/s]")
        plt.grid()
        plt.legend()

        # Forces
        plt.subplot(3, 1, 2)
        if self.Fx_hist is not None:
            plt.plot(t, self.Fx_hist, label="Fx")
        if self.Fyf_hist is not None:
            plt.plot(t, self.Fyf_hist, label="F_yf")
        if self.Fyr_hist is not None:
            plt.plot(t, self.Fyr_hist, label="F_yr")
        plt.ylabel("Forces [N]")
        plt.grid()
        plt.legend()

        # Slip angles
        plt.subplot(3, 1, 3)
        if self.alpha_f_hist is not None:
            plt.plot(t, self.alpha_f_hist, label="α_f")
        if self.alpha_r_hist is not None:
            plt.plot(t, self.alpha_r_hist, label="α_r")
        plt.ylabel("Slip angles [rad]")
        plt.xlabel("Time [s]")
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.show()
