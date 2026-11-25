"""
Disturbance observer for offset-free MPC.

The MPC predicts with   x_dot = f(x, u, z) + [0, d]
where d = [d_vx, d_vy, d_r] is an unknown acceleration that lumps everything
its model gets wrong (tyre stiffness and friction, compliance, mass, aero,
slip-tracking error of the inner loop, ...). Holding a good estimate of d
constant over the horizon gives zero steady-state tracking error under model
mismatch; without it the MPC converges to the steady state of the WRONG
model (it has no integral action).

Estimator (full-state measurement, run at the plant / FMU rate h):
    residual  r_k = (x_k - x_k-1)/h - (f(x_k-1, u, z_k-1) + f(x_k, u, z_k))/2
              (u = the input applied during that step; trapezoidal rule)
    filter    d  <- d + (h / tau) (r_k[vx, vy, r] - d),   clipped to d_max
i.e. a first-order low-pass of the model residual with time constant tau.
tau trades noise rejection for how fast d follows changes in the mismatch;
it should be slower than the measurement noise and faster than the
manoeuvre (0.05 .. 0.3 s). It is the observer of the standard
"integrating disturbance" offset-free MPC with the state estimate reset to
the measurement at every step.
"""
import numpy as np


class DisturbanceObserver:
    def __init__(self, f_xdot, h, tau=0.1, d_max=(3.0, 3.0, 2.0)):
        """f_xdot(x, u, z) -> [x_dot] (e.g. DoubleTrackKappaMPC.f_xdot)."""
        self.f = f_xdot
        self.h = float(h)
        self.alpha = min(1.0, self.h / float(tau))
        self.d_max = np.asarray(d_max, float)
        self.reset()

    def reset(self):
        self.d = np.zeros(3)
        self._prev = None

    def _fx(self, x, u, z):
        return np.array(self.f(x, u, z)[0]).flatten()

    def update(self, x, u, z):
        """x, z: measured now; u: input applied over the step that just ended."""
        x, z, u = (np.asarray(a, float) for a in (x, z, u))
        if self._prev is not None:
            xp, zp = self._prev
            r = (x - xp) / self.h - 0.5 * (self._fx(xp, u, zp) + self._fx(x, u, z))
            self.d += self.alpha * (r[1:] - self.d)
            self.d = np.clip(self.d, -self.d_max, self.d_max)
        self._prev = (x, z)
        return self.d.copy()
