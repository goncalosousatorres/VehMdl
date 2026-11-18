"""
Ride reference generator: a PASSIVE 7-DOF vehicle (models/ride/sevendof.py,
no actuators, u = 0) with its OWN parameter set.

Used for ride model following: at each MPC step the reference car is
initialised from the controlled car's state, simulated over the MPC
horizon under its own road and manoeuvre input, and its response is handed
to the MPC as the reference (same idea as control/reference_bicycle.py).

State mapping plant -> reference: the full 14-state vector is copied.
Both models use the same coordinates (deviations from each car's own static
equilibrium): body heave/roll/pitch, unsprung heights and their rates.

Road input: each car gets the disturbance for its OWN wheelbase from the
shared scenario (models/ride/road.py), so with different wheelbases the
rear wheels of the two cars hit a bump at different times, as they would on
the road.

Signal names and the output convention (y at node k+1 with the disturbance
of interval k) are those of models/ride/discrete.py and control/mpc_ride_7dof.py.
"""
import numpy as np

from models.ride.discrete import RidePlant, discretize, output_map
from models.ride.sevendof import build_7dof


class RideReference:
    def __init__(self, veh, dt, N, signal_names, n_sub=10):
        self.veh = veh
        self.mdl = build_7dof(veh)
        self.l = float(veh["geometry"]["l"])
        self.dt, self.N = dt, N
        self.names = list(signal_names)
        self.Ad, _, self.Gd = discretize(self.mdl, dt)
        self.Cy, _, self.Ey, self.cy = output_map(self.mdl, self.names)
        self.sim = RidePlant(self.mdl, dt, n_sub)          # for the open-loop run
        self._u0 = np.zeros(4)

    @staticmethod
    def from_plant(x_plant):
        return np.array(x_plant, float).copy()

    def outputs(self, x, d):
        return self.Cy @ x + self.Ey @ d + self.cy

    def predict(self, x0, D):
        """Reference over the horizon. D (10, N) -> R (ny, N) at nodes 1..N, X (14, N)."""
        x = np.asarray(x0, float)
        R, X = [], []
        for k in range(self.N):
            d = D[:, k]
            x = self.Ad @ x + self.Gd @ d
            R.append(self.outputs(x, d))
            X.append(x)
        return np.array(R).T, np.array(X).T

    def step(self, x, t, dist):
        """One control step with the true disturbance (substepped)."""
        return self.sim.step(x, self._u0, t, dist)
