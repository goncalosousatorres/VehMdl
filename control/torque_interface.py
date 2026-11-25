"""
Runtime link between the planar NMPC (slip-ratio inputs, every dt_mpc) and a
plant that takes steer and wheel torques (an FMU, every dt_fmu << dt_mpc).

At every MPC update:   set_mpc_input(u0)
    u0 = [delta_f, delta_r, kappa_fl, kappa_fr, kappa_rl, kappa_rr], the
    MPC's first input. It is held until the next update (as the MPC
    assumes), after a short linear ramp from the previous command
    (ramp_time) that avoids torque and steer steps at each update.

At every FMU step:     step(x_meas, z_meas, omega) -> (delta_f, delta_r, T[4]), info
    1. ramped command u_cmd (steer and slip targets)
    2. feedforward T_ff = R Fx from the MPC's model at the MEASURED state
       x_meas = [s, vx, vy, r], load-transfer accelerations z_meas = [ax, ay]
       and u_cmd: recomputed every step, so it follows speed, slip-angle and
       load changes between MPC updates
    3. wheel-centre speeds along each wheel's heading (with the commanded
       steer), slip-ratio feedback (control/slip_controller.py):
       T = sat(T_ff + PI(kappa_ref - kappa))

Requirements on the plant's signals: vx, vy, r in the body frame at the CG,
ax, ay = CG accelerations in the body frame (the model's definition:
total tyre + aero force / m), wheel speeds in rad/s. If the plant has no
ax, ay outputs, pass the MPC's predicted Z[:, 0] instead.
"""
import numpy as np

from control.slip_controller import wheel_centre_speeds


class TorqueInterface:
    def __init__(self, mpc, slip_ctrl, geometry, dt, ramp_time=0.01, feedback=True):
        self.mpc, self.ctrl, self.geom = mpc, slip_ctrl, geometry
        self.dt = float(dt)
        self.n_ramp = max(1, int(round(ramp_time / dt)))
        self.feedback = feedback
        self.reset()

    def reset(self, u0=None):
        self.u_cmd = np.zeros(6) if u0 is None else np.asarray(u0, float).copy()
        self.u_from = self.u_cmd.copy()
        self.u_to = self.u_cmd.copy()
        self.k = self.n_ramp
        self.ctrl.reset()

    def set_mpc_input(self, u0):
        """New MPC input: ramp from the current command to u0."""
        self.u_from = self.u_cmd.copy()
        self.u_to = np.asarray(u0, float).copy()
        self.k = 0

    def step(self, x_meas, z_meas, omega):
        self.k = min(self.k + 1, self.n_ramp)
        a = self.k / self.n_ramp
        self.u_cmd = (1 - a) * self.u_from + a * self.u_to
        df, dr = self.u_cmd[0], self.u_cmd[1]
        kappa_ref = self.u_cmd[2:]

        x_meas = np.asarray(x_meas, float)
        T_ff = np.array(self.mpc.f_TP(x_meas, self.u_cmd, np.asarray(z_meas, float))[0]).flatten()
        v = wheel_centre_speeds(x_meas[1], x_meas[2], x_meas[3], df, dr, self.geom)
        if self.feedback:
            T, info = self.ctrl.update(kappa_ref, T_ff, omega, v)
        else:
            lo, hi = self.ctrl.limits(omega)
            T = np.clip(T_ff, lo, hi)
            kap = self.ctrl.slip(omega, v)
            info = {"kappa": kap, "error": kappa_ref - kap, "T_fb": T - T_ff}
        info.update({"T_ff": T_ff, "kappa_ref": kappa_ref, "v_wheel": v})
        return (df, dr, T), info
