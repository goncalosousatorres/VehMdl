# ============================================================
#   PLANAR VEHICLE SIMULATOR (FORWARD INTEGRATION ONLY)
#
#   - Uses the forward model f_forward(x, u, p)
#   - Integrates with Euler (or any integrator you later add)
#   - Logs slip angles, MF forces, or any additional CasADi functions
#
#   This file contains NO physics — only state integration.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt


class PlanarSimulator:
    def __init__(self, f_forward, dt=0.01, params=None):
        """
        f_forward: CasADi function f(x, u, p) -> x_dot
        dt:        timestep
        params:    vehicle parameters vector
        """
        self.f_forward = f_forward
        self.dt = dt
        self.p = params

        self.x = None
        self.t_hist = None
        self.x_hist = None
        self.log = {}

    # ------------------------------------------------------------
    # State handling
    # ------------------------------------------------------------
    def reset(self, x0):
        """Initialize state and clear logs."""
        self.x = np.array(x0).copy()
        self.log = {}

    def get_state(self):
        return self.x.copy()

    # ------------------------------------------------------------
    # Internal logging helper
    # ------------------------------------------------------------
    def _init_log(self, N):
        self.log = {}
        self.log['t'] = np.linspace(0, N*self.dt, N+1)

    def _add_log_channel(self, name, size, N):
        self.log[name] = np.zeros((N+1, size))

    # ------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------
    def simulate(self, u_traj, output_functions=None):
        """
        Simulate the system over a trajectory of inputs.

        u_traj          : (N, nu) array of inputs
        output_functions: dict { name: function }
                        each function: f(x, u, p) -> outputs
                        outputs can be CasADi DM, numpy array, or tuple
        """
        N = u_traj.shape[0]
        nx = self.x.size

        # Initialize logs
        self._init_log(N)

        # Always log state
        self.log['x'] = np.zeros((N+1, nx))
        self.log['x'][0] = self.x

        # Initialize logs for output functions
        if output_functions is not None:
            for name, fn in output_functions.items():
                sample = fn(self.x, u_traj[0], self.p)
                # unwrap tuples (e.g. (DM, ) or (DM1, DM2))
                if isinstance(sample, tuple):
                    # if it’s multiple outputs, stack them
                    sample = np.concatenate([np.array(s).flatten() for s in sample])
                else:
                    sample = np.array(sample).flatten()
                out_dim = sample.size
                self._add_log_channel(name, out_dim, N)
                # store first sample
                self.log[name][0] = sample

        # Main simulation loop
        for k in range(N):
            u = u_traj[k]

            # Log outputs at current state
            if output_functions is not None:
                for name, fn in output_functions.items():
                    val = fn(self.x, u, self.p)
                    if isinstance(val, tuple):
                        val = np.concatenate([np.array(v).flatten() for v in val])
                    else:
                        val = np.array(val).flatten()
                    self.log[name][k] = val

            # Forward dynamics integration (Euler)
            x_dot = self.f_forward(self.x, u, self.p)
            self.x = self.x + self.dt * np.array(x_dot).flatten()

            self.log['x'][k+1] = self.x

        # Final sample outputs
        if output_functions is not None:
            u_last = u_traj[-1]
            for name, fn in output_functions.items():
                val = fn(self.x, u_last, self.p)
                if isinstance(val, tuple):
                    val = np.concatenate([np.array(v).flatten() for v in val])
                else:
                    val = np.array(val).flatten()
                self.log[name][-1] = val

        self.x_hist = self.log['x']
        self.t_hist = self.log['t']

        return self.x_hist


    # ------------------------------------------------------------
    # Plotting helper
    # ------------------------------------------------------------
    def plot(self):
        """Plot basic simulation data: speed, lateral forces, slip angles."""
        if self.x_hist is None:
            raise RuntimeError("Run simulate() before calling plot().")

        t = self.log['t']
        x = self.log['x']

        fig, ax = plt.subplots(3, 1, figsize=(12, 10))

        # 1. Forward velocity
        ax[0].plot(t, x[:, 1])
        ax[0].set_ylabel("v [m/s]")
        ax[0].grid(True)

        # 2. MF forces (if logged)
        if 'forces_MF' in self.log:
            Fy = self.log['forces_MF']
            ax[1].plot(t, Fy[:, 0], label="Fyf (MF)")
            ax[1].plot(t, Fy[:, 1], label="Fyr (MF)")
            ax[1].set_ylabel("Lateral forces [N]")
            ax[1].legend()
            ax[1].grid(True)

        # 3. Slip angles (if logged)
        if 'slip_angles' in self.log:
            al = self.log['slip_angles']
            ax[2].plot(t, al[:, 0], label="alpha_f")
            ax[2].plot(t, al[:, 1], label="alpha_r")
            ax[2].set_ylabel("Slip angles")
            ax[2].legend()
            ax[2].grid(True)

        ax[2].set_xlabel("Time [s]")

        plt.tight_layout()
        plt.show()
