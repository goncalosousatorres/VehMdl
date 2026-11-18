"""
Road and manoeuvre inputs for the 7-DOF ride model, as the disturbance vector
d = [z_r (4), z_r_dot (4), ax, ay] of models/ride/discrete.py.

The car drives at constant speed vx along two road tracks (left, right). The
front axle is at s = vx t; the rear axle of a car with wheelbase l is at
s - l, so the rear wheels see the same road l / vx later. The left/right
track profiles do not depend on the track width, so two cars with different
geometry drive over the same road.

Road profiles (heights in m, positions in m):
    flat
    bump       1 - cos bump of height h and length L on both tracks
    bump-left  the same bump on the left track only (roll and warp input)
    random     ISO 8608 random road of class A..E, independent left/right
               tracks (sum of cosines, Gd(n) = Gd(n0) (n / n0)^-2,
               n0 = 0.1 cycle/m). Independent tracks overstate the roll
               input compared with a real road (no left/right coherence).

Manoeuvres (inertial input through ax, ay):
    none
    step-ay    smoothed step of lateral acceleration amp, on at t_on, off at t_off
    sine-ay    amp sin(2 pi f (t - t_on)) for n_periods periods
    brake      smoothed step of ax = -amp (on at t_on, off at t_off)
    accel      smoothed step of ax = +amp
"""
import numpy as np

ISO8608_GD0 = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "D": 1024e-6, "E": 4096e-6}   # [m^3]


def _smooth_step(t, t0, t1):
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s * s * (3 - 2 * s)


class _Bump:
    def __init__(self, s0, h, L):
        self.s0, self.h, self.L = s0, h, L

    def __call__(self, s):
        """height and slope dz/ds at position s."""
        xi = (s - self.s0) / self.L
        on = (xi >= 0.0) & (xi <= 1.0)
        z = np.where(on, 0.5 * self.h * (1 - np.cos(2 * np.pi * xi)), 0.0)
        dz = np.where(on, 0.5 * self.h * 2 * np.pi / self.L * np.sin(2 * np.pi * xi), 0.0)
        return z, dz


class _Flat:
    def __call__(self, s):
        return 0.0 * s, 0.0 * s


class _RandomISO:
    def __init__(self, cls, seed, n_min=0.01, n_max=10.0, n_comp=400, s_start=0.0, fade=5.0):
        rng = np.random.default_rng(seed)
        n = np.geomspace(n_min, n_max, n_comp + 1)
        nc = np.sqrt(n[:-1] * n[1:])                      # band centres [cycle/m]
        dn = np.diff(n)
        Gd = ISO8608_GD0[cls] * (nc / 0.1) ** -2
        self.amp = np.sqrt(2 * Gd * dn)
        self.k = 2 * np.pi * nc                           # [rad/m]
        self.ph = rng.uniform(0, 2 * np.pi, nc.size)
        self.s_start, self.fade = s_start, fade           # fade in over `fade` metres

    def __call__(self, s):
        s = np.asarray(s, float)
        arg = np.multiply.outer(s, self.k) + self.ph
        z0 = (self.amp * np.cos(arg)).sum(-1)
        dz0 = (-self.amp * self.k * np.sin(arg)).sum(-1)
        w = _smooth_step(s, self.s_start, self.s_start + self.fade)
        xi = np.clip((s - self.s_start) / self.fade, 0.0, 1.0)
        dw = np.where((xi > 0) & (xi < 1), 6 * xi * (1 - xi) / self.fade, 0.0)
        return w * z0, w * dz0 + dw * z0


class RideScenario:
    def __init__(self, vx, road="flat", road_h=0.05, road_L=1.0, road_t_on=0.5,
                 road_class="B", seed=0,
                 manoeuvre="none", amp=5.0, t_on=0.5, t_off=2.0, ramp=0.3,
                 freq=1.0, n_periods=2):
        self.vx = float(vx)
        s_on = self.vx * road_t_on                        # front axle reaches the event at road_t_on
        if road == "flat":
            self.left = self.right = _Flat()
        elif road == "bump":
            self.left = self.right = _Bump(s_on, road_h, road_L)
        elif road == "bump-left":
            self.left, self.right = _Bump(s_on, road_h, road_L), _Flat()
        elif road == "random":
            if road_class not in ISO8608_GD0:
                raise ValueError(f"ISO 8608 class must be one of {list(ISO8608_GD0)}")
            self.left = _RandomISO(road_class, seed, s_start=s_on)
            self.right = _RandomISO(road_class, seed + 1, s_start=s_on)
        else:
            raise ValueError(f"Unknown road '{road}'")

        if manoeuvre == "none":
            self.acc = lambda t: (0.0, 0.0)
        elif manoeuvre in ("step-ay", "brake", "accel"):
            def step(t):
                return amp * (_smooth_step(t, t_on, t_on + ramp) - _smooth_step(t, t_off, t_off + ramp))
            if manoeuvre == "step-ay":
                self.acc = lambda t: (0.0, step(t))
            elif manoeuvre == "brake":
                self.acc = lambda t: (-step(t), 0.0)
            else:
                self.acc = lambda t: (step(t), 0.0)
        elif manoeuvre == "sine-ay":
            t_end = t_on + n_periods / freq
            self.acc = lambda t: (0.0, amp * np.sin(2 * np.pi * freq * (t - t_on))
                                  if t_on <= t <= t_end else 0.0)
        else:
            raise ValueError(f"Unknown manoeuvre '{manoeuvre}'")

    def road(self, s_f, v, l):
        """Road part of d (8,): heights and vertical velocities under the four
        tyres of a car with wheelbase l whose front axle is at s_f, at speed v."""
        s_r = s_f - l
        zl_f, dzl_f = self.left(s_f)
        zr_f, dzr_f = self.right(s_f)
        zl_r, dzl_r = self.left(s_r)
        zr_r, dzr_r = self.right(s_r)
        return np.array([zl_f, zr_f, zl_r, zr_r,
                         v * dzl_f, v * dzr_f, v * dzl_r, v * dzr_r], float)

    def disturbance(self, t, l):
        """d(t) (10,) for a car with wheelbase l: corners fl, fr, rl, rr."""
        ax, ay = self.acc(t)
        return np.concatenate([self.road(self.vx * t, self.vx, l), [ax, ay]])

    def for_vehicle(self, l):
        """Callable t -> d for a car with wheelbase l."""
        return lambda t: self.disturbance(t, l)
