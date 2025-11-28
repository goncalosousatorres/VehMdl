# ============================================================
#   Generic ODE Simulator for CasADi-based Vehicle Models
# ============================================================

import numpy as np
import casadi as ca


class ODESimulator:
    """
    A generic ODE simulator that integrates any CasADi-based model
    with selectable integration schemes (Euler, RK2, RK4, CVODES).

    Requirements:
        model["x"]     - symbolic state vector
        model["u"]     - symbolic input vector
        model["p"]     - symbolic parameter vector
        model["x_dot"] - symbolic RHS f(x,u,p)
    """

    def __init__(self, model, dt=0.01, params=None, method="rk4"):
        self.model = model
        self.dt = dt
        self.p = params
        self.method = method.lower()

        # Build CasADi forward-dynamics function
        self.f_forward = ca.Function(
            "f_forward",
            [model["x"], model["u"], model["p"]],
            [model["x_dot"]],
        )

        # Optional: build a CVODES integrator
        if self.method == "cvodes":
            self._build_cvodes_integrator()

        # Logs
        self.x_hist = None
        self.u_hist = None
        self.t_hist = None


    # ------------------------------------------------------------
    #   CASADI CVODES integrator
    # ------------------------------------------------------------
    def _build_cvodes_integrator(self):
        x  = self.model["x"]
        u  = self.model["u"]
        p  = self.model["p"]
        xdot = self.model["x_dot"]

        dae = {"x": x, "p": ca.vertcat(u, p), "ode": xdot}

        self.cvodes_integrator = ca.integrator(
            "cvodes_int",
            "cvodes",
            dae,
            {"tf": self.dt}
        )

    # ------------------------------------------------------------
    #   Numerical integrators
    # ------------------------------------------------------------
    def _step_euler(self, x, u):
        x_dot = np.array(self.f_forward(x, u, self.p)).flatten()
        return x + self.dt * x_dot


    def _step_rk2(self, x, u):
        k1 = np.array(self.f_forward(x, u, self.p)).flatten()
        k2 = np.array(self.f_forward(x + 0.5*self.dt*k1, u, self.p)).flatten()
        return x + self.dt * k2


    def _step_rk4(self, x, u):
        k1 = np.array(self.f_forward(x, u, self.p)).flatten()
        k2 = np.array(self.f_forward(x + 0.5*self.dt*k1, u, self.p)).flatten()
        k3 = np.array(self.f_forward(x + 0.5*self.dt*k2, u, self.p)).flatten()
        k4 = np.array(self.f_forward(x + self.dt*k3,    u, self.p)).flatten()
        return x + (self.dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


    def _step_cvodes(self, x, u):
        sol = self.cvodes_integrator(x0=x, p=np.hstack([u, self.p]))
        return np.array(sol["xf"]).flatten()

    # State handling
    # ------------------------------------------------------------
    def set_state(self, x0):
        """Define internal state for step-by-step simulation."""
        self.x = np.array(x0, dtype=float).copy()

    def reset(self):
        """Reset internal state to zeros (needs model dimension)."""
        n_x = self.model["x"].shape[0]
        self.x = np.zeros(n_x)

    def get_state(self):
        """Return current internal state."""
        return self.x.copy()

    # Step once using internal state
    def step_forward(self, u):
        """Integrate one time step and update internal state."""
        if self.x is None:
            raise RuntimeError("State not initialized. Call set_state() first.")
        self.x = self.step(self.x, u)
        return self.x
    # Step once with given state
    def step(self, x, u):
        if self.method == "euler":
            return self._step_euler(x, u)
        elif self.method == "rk2":
            return self._step_rk2(x, u)
        elif self.method == "rk4":
            return self._step_rk4(x, u)
        elif self.method == "cvodes":
            return self._step_cvodes(x, u)
        else:
            raise ValueError(f"Unknown integration method: {self.method}")


    # ------------------------------------------------------------
    #   Simulate trajectory
    # ------------------------------------------------------------
    def simulate(self, x0, u_traj):
        N = u_traj.shape[0]
        n_x = self.model["x"].shape[0]

        self.x_hist = np.zeros((N+1, n_x))
        self.x_hist[0] = x0.copy()

        self.u_hist = u_traj.copy()
        self.t_hist = np.linspace(0.0, N*self.dt, N+1)

        x = x0.copy()

        for k in range(N):
            u = u_traj[k]
            x = self.step(x, u)
            self.x_hist[k+1] = x

        return self.x_hist, self.t_hist
