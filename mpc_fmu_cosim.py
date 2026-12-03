"""
Co-simulation: planar NMPC (slip-ratio model) driving a torque-input vehicle
FMU through a per-wheel slip controller.

    driver -> bicycle reference -> planar NMPC (every dt_mpc = 0.05 s)
                                        | u0 = [delta_f, delta_r, kappa x4]
                         TorqueInterface (every dt_fmu = 0.001 s):
                           ramp u0, T_ff = R Fx(model, measured state), slip PI
                                        | delta_f, delta_r, T_fl..T_rr
                                      FMU  -> s, vx, vy, r, ax, ay, omega x4

The MPC's state and the slip controller's measurements come from the FMU's
outputs. The MPC is the model-following controller of mpc_follow_bicycle.py
(the bicycle is re-initialised from the measured state every MPC step).

Plant: by default the example FMU (models/fmu_example/vehicle_fmu.py), the
same double track with wheel-speed states and torque inputs, with tyres
different from the MPC's model (--mu-scale, --Kx-scale, --Ky-scale-f,
--Ky-scale-r) to show model mismatch; --structure different makes it a
different car (mass, inertia, CG, roll-stiffness split, tyre curve shape,
steering actuator lag and compliance: models/fmu_example DIFFERENT_CAR). --fmu PATH runs a real FMI 2.0 co-simulation FMU through FMPy
instead (FmpyFMU below; needs `pip install fmpy`). Map its variable names
with --fmu-map and set its start values with --fmu-start.

Three runs are compared:
    FF only                  feedforward torque, no slip feedback
    FF + slip PI             slip-ratio feedback at the FMU rate
    FF + slip PI + d-obs     plus offset-free MPC: a disturbance observer
                             (control/disturbance_observer.py) estimates the
                             model/plant mismatch as accelerations on vx, vy, r
                             and the MPC predicts with it (--tau)

    python mpc_fmu_cosim.py --demo
    python mpc_fmu_cosim.py --demo --scenario sine --amp-deg 3 --freq 0.7
    python mpc_fmu_cosim.py --demo --fmu my_car.fmu \
        --fmu-map "delta_f=SteerFront,delta_r=SteerRear,T_fl=TqFL,...,omega_rr=WheelSpdRR" \
        --fmu-start "vx_init=20"
"""
import argparse
from pathlib import Path

import numpy as np

from control.disturbance_observer import DisturbanceObserver
from control.mpc_doubletrack_kappa import DoubleTrackKappaMPC
from control.reference_bicycle import BicycleReference, make_driver
from control.slip_controller import SlipController, WHEELS, wheel_limits_from_vehicle
from control.torque_interface import TorqueInterface
from models.fmu_example.vehicle_fmu import DIFFERENT_CAR, ExampleVehicleFMU, INPUTS, OUTPUTS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model
import mpc_follow_bicycle as fb


class FmpyFMU:
    """
    A real FMI 2.0 co-simulation FMU behind the same calls as ExampleVehicleFMU.
    name_map: our name -> the FMU's variable name (for the INPUTS and OUTPUTS
    lists); start: {FMU variable name: value} set before initialisation.
    """

    def __init__(self, path, name_map=None, start=None):
        import shutil
        from fmpy import read_model_description, extract
        from fmpy.fmi2 import FMU2Slave
        md = read_model_description(path)
        if md.coSimulation is None:
            raise ValueError(f"{path} has no co-simulation interface")
        self._rm = shutil.rmtree
        self.vr = {v.name: v.valueReference for v in md.modelVariables}
        self.map = dict(name_map or {})
        missing = [self.map.get(n, n) for n in INPUTS + OUTPUTS if self.map.get(n, n) not in self.vr]
        if missing:
            raise KeyError(f"FMU has no variables {missing}; use --fmu-map")
        self.unzip = extract(path)
        self.fmu = FMU2Slave(guid=md.guid, unzipDirectory=self.unzip,
                             modelIdentifier=md.coSimulation.modelIdentifier, instanceName="vehicle")
        self.fmu.instantiate()
        self.fmu.setupExperiment(startTime=0.0)
        if start:
            self.fmu.setReal([self.vr[k] for k in start], list(start.values()))
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()

    def _vrs(self, names):
        return [self.vr[self.map.get(n, n)] for n in names]

    def set_real(self, names, values):
        self.fmu.setReal(self._vrs(names), [float(v) for v in values])

    def get_real(self, names):
        return list(self.fmu.getReal(self._vrs(names)))

    def do_step(self, t, h):
        self.fmu.doStep(currentCommunicationPoint=t, communicationStepSize=h)
        return True

    def close(self):
        self.fmu.terminate()
        self.fmu.freeInstance()
        self._rm(self.unzip, ignore_errors=True)


def read_plant(fmu):
    y = dict(zip(OUTPUTS, fmu.get_real(OUTPUTS)))
    x = np.array([y["s"], y["vx"], y["vy"], y["r"]])
    z = np.array([y["ax"], y["ay"]])
    omega = np.array([y[f"omega_{w}"] for w in WHEELS])
    return x, z, omega


def run_cosim(mpc, fmu, iface, bic, driver, T_end, dt_fmu, observer=None, verbose=True):
    ratio = int(round(mpc.dt / dt_fmu))
    if abs(ratio * dt_fmu - mpc.dt) > 1e-9:
        raise ValueError(f"dt_fmu ({dt_fmu}) must divide the MPC dt ({mpc.dt})")
    x, z, omega = read_plant(fmu)
    u_mpc = np.zeros(6)
    iface.reset()
    mpc.reset()
    if observer is not None:
        observer.reset()
        observer.update(x, iface.u_cmd, z)
    d_hat = np.zeros(3)

    lp = {k: [] for k in ("t", "x", "u", "y", "ref1", "delta_drv", "ok", "t_solve", "T", "d")}
    lf = {k: [] for k in ("t", "kappa", "kappa_ref", "T", "T_ff", "delta")}
    for i in range(int(round(T_end / dt_fmu))):
        t = i * dt_fmu
        if i % ratio == 0:                                   # ---- MPC update
            U_drv = np.tile(driver(t), (1, mpc.N))
            Rb, _ = bic.predict(bic.from_plant(x), U_drv)
            res = mpc.solve(x, u_mpc, Rb, d=d_hat if observer is not None else None)
            if not res["success"] and verbose:
                print(f"  t={t:5.2f}s  NMPC: {res['status']} (applying best iterate)")
            u_mpc = res["u0"]
            iface.set_mpc_input(u_mpc)
            mpc_step = True
        else:
            mpc_step = False

        (df, dr, T), info = iface.step(x, z, omega)          # ---- every FMU step
        if mpc_step:
            lp["t"].append(t); lp["x"].append(x); lp["u"].append(iface.u_cmd.copy())
            lp["y"].append(np.array(mpc.f_y(x, iface.u_cmd, z)[0]).flatten())
            lp["ref1"].append(Rb[:, 0]); lp["delta_drv"].append(U_drv[0, 0])
            lp["ok"].append(res["success"]); lp["t_solve"].append(res["t_wall"]); lp["T"].append(T)
            lp["d"].append(d_hat.copy())
        lf["t"].append(t); lf["kappa"].append(info["kappa"]); lf["kappa_ref"].append(info["kappa_ref"])
        lf["T"].append(T); lf["T_ff"].append(info["T_ff"]); lf["delta"].append([df, dr])

        fmu.set_real(INPUTS, [df, dr, *T])
        fmu.do_step(t, dt_fmu)
        x, z, omega = read_plant(fmu)
        if observer is not None:                             # u_cmd was applied over this step
            d_hat = observer.update(x, iface.u_cmd, z)

    lp = {k: np.array(v) for k, v in lp.items()}
    lp["names"] = mpc.track_names
    return lp, {k: np.array(v) for k, v in lf.items()}


def plot_fast(runs, fname=None, show=True):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for col, (wi, wn) in enumerate(((0, "front left"), (2, "rear left"))):
        for name, (_, lf) in runs.items():
            axs[0, col].plot(lf["t"], lf["kappa"][:, wi], label=f"kappa, {name}")
            axs[1, col].plot(lf["t"], lf["T"][:, wi], label=f"T, {name}")
        lf = list(runs.values())[-1][1]
        axs[0, col].plot(lf["t"], lf["kappa_ref"][:, wi], "k--", lw=1, label="kappa_ref (MPC, ramped)")
        axs[1, col].plot(lf["t"], lf["T_ff"][:, wi], "k:", lw=1, label="T_ff (last run)")
        axs[0, col].set_title(wn); axs[0, col].set_ylabel("kappa"); axs[1, col].set_ylabel("T [Nm]")
        axs[1, col].set_xlabel("t [s]")
    axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=130)
    if show:
        plt.show()
    return fig


def plot_compare(runs, target, fname=None, show=True):
    """Tracking error to the open-loop bicycle for each run, and the estimated d."""
    import matplotlib.pyplot as plt
    names = list(runs.values())[0][0]["names"]
    fig, axs = plt.subplots(len(names) + 1, 1, figsize=(9, 2.2 * (len(names) + 1)), sharex=True)
    for j, n in enumerate(names):
        for name, (lp, _) in runs.items():
            k = min(len(lp["t"]), len(target))
            axs[j].plot(lp["t"][:k], lp["y"][:k, j] - target[:k, j], label=name)
        axs[j].axhline(0, color="k", lw=0.5)
        axs[j].set_ylabel(f"{n} - {n}_bicycle")
    lp = runs["FF + slip PI + d-obs"][0]
    for i, lab in enumerate(("d_vx [m/s^2]", "d_vy [m/s^2]", "d_r [rad/s^2]")):
        axs[-1].plot(lp["t"], lp["d"][:, i], label=lab)
    axs[-1].set_ylabel("estimated d"); axs[-1].set_xlabel("t [s]")
    axs[0].legend(fontsize=7); axs[-1].legend(fontsize=7)
    axs[0].set_title("Tracking error to the bicycle target")
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=130)
    if show:
        plt.show()
    return fig


def _pairs(s, cast=str):
    return {k.strip(): cast(v) for k, v in (p.split("=") for p in s.split(",") if p.strip())} if s else {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="use the demo YAMLs")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml", help="MPC model vehicle")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml")
    ap.add_argument("--ref-vehicle", default=None, help="bicycle reference vehicle YAML")
    ap.add_argument("--ref-settings", default=None)
    ap.add_argument("--scenario", choices=["step", "sine"], default="step")
    ap.add_argument("--amp-deg", type=float, default=2.0)
    ap.add_argument("--freq", type=float, default=0.5)
    ap.add_argument("--vx0", type=float, default=20.0, help="initial speed (example FMU)")
    ap.add_argument("--T", type=float, default=6.0)
    # plant
    ap.add_argument("--fmu", default=None, help="real FMI 2.0 co-simulation FMU (via FMPy)")
    ap.add_argument("--fmu-map", default=None, help="our_name=fmu_name,... for inputs/outputs")
    ap.add_argument("--fmu-start", default=None, help="fmu_name=value,... start values")
    ap.add_argument("--mu-scale", type=float, default=0.9, help="example FMU: tyre mu_x scale")
    ap.add_argument("--Kx-scale", type=float, default=0.8, help="example FMU: tyre K_x0 scale")
    ap.add_argument("--Ky-scale-f", type=float, default=0.85, help="example FMU: front K_y0 scale")
    ap.add_argument("--Ky-scale-r", type=float, default=1.0, help="example FMU: rear K_y0 scale")
    ap.add_argument("--structure", choices=["none", "different"], default="none",
                    help="example FMU: 'different' = another car (DIFFERENT_CAR in models/fmu_example)")
    ap.add_argument("--I-w", type=float, default=1.5, help="wheel + motor inertia [kg m^2]")
    # torque interface
    ap.add_argument("--dt-fmu", type=float, default=0.001)
    ap.add_argument("--kp", type=float, default=400.0, help="slip PI, normalised P gain [1/s]")
    ap.add_argument("--ki", type=float, default=1.0e5, help="slip PI, normalised I gain [1/s^2]")
    ap.add_argument("--ramp", type=float, default=0.01, help="ramp of each new MPC input [s]")
    ap.add_argument("--tau", type=float, default=0.03,
                    help="disturbance observer time constant [s] (FMU outputs are noise-free; use 0.1+ with sensor noise)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None, help="file stem: writes <stem>_planar.png, <stem>_wheels.png")
    args = ap.parse_args()

    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    root = Path(__file__).resolve().parent

    def resolve(p):
        p = Path(p)
        return str(p if (p.is_file() or p.is_absolute()) else root / p)

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
        args.ref_vehicle = args.ref_vehicle or "examples/vehicles/demo_reference_bicycle.yaml"
        args.ref_settings = args.ref_settings or "examples/settings/demo_reference_bicycle_settings.yaml"
    if args.ref_vehicle is None or args.ref_settings is None:
        ap.error("--ref-vehicle and --ref-settings are required (or use --demo)")

    veh = load_vehicle_parameters(resolve(args.vehicle))
    settings = load_model_settings(resolve(args.settings))
    veh_ref = load_vehicle_parameters(resolve(args.ref_vehicle))
    settings_ref = load_model_settings(resolve(args.ref_settings))

    cfg = dict(settings.get("mpc", {}))
    if "wheel_limits" in veh:
        cfg["wheel_limits"] = veh["wheel_limits"]
    model = build_planar_doubletrack_kappa_model(veh, settings)
    mpc = DoubleTrackKappaMPC(model, veh, settings, cfg)
    bic = BicycleReference(veh_ref, settings_ref, mpc.dt, mpc.N, mpc.track_names)
    driver = make_driver(args.scenario, amp_deg=args.amp_deg, freq=args.freq)

    R = np.array([veh["tyres"]["front" if w[0] == "f" else "rear"]["roll_rad"] for w in WHEELS])
    Td, Tb, Pd = wheel_limits_from_vehicle(veh)

    def make_plant():
        if args.fmu:
            return FmpyFMU(resolve(args.fmu), _pairs(args.fmu_map), _pairs(args.fmu_start, float))
        f = ExampleVehicleFMU(veh, settings, I_w=args.I_w, mu_scale=args.mu_scale, Kx_scale=args.Kx_scale,
                              Ky_scale_f=args.Ky_scale_f, Ky_scale_r=args.Ky_scale_r,
                              structure=DIFFERENT_CAR if args.structure == "different" else None)
        f.setup(vx0=args.vx0)
        return f

    print(f"MPC model : {resolve(args.vehicle)}  (N = {mpc.N}, dt = {mpc.dt} s, tracks {mpc.track_names})")
    print("Plant     : " + (f"FMU {resolve(args.fmu)}" if args.fmu else
                            f"example FMU, tyres mu_x x{args.mu_scale}, K_x0 x{args.Kx_scale}, "
                            f"K_y0 front x{args.Ky_scale_f} rear x{args.Ky_scale_r}, I_w {args.I_w}"
                            + (f"\n            structure: {DIFFERENT_CAR}" if args.structure == "different" else "")))
    print(f"FMU step {1e3 * args.dt_fmu:.0f} ms, MPC every {round(mpc.dt / args.dt_fmu)} FMU steps, "
          f"input ramp {1e3 * args.ramp:.0f} ms, slip PI kp_n {args.kp}, ki_n {args.ki:g}")

    runs = {}
    for name, feedback, obs in (("FF only", False, False), ("FF + slip PI", True, False),
                                ("FF + slip PI + d-obs", True, True)):
        fmu = make_plant()
        ctrl = SlipController(R, args.I_w, args.dt_fmu, kp_n=args.kp, ki_n=args.ki,
                              T_drive_max=Td, T_brake_max=Tb, P_drive_max=Pd)
        iface = TorqueInterface(mpc, ctrl, veh["geometry"], args.dt_fmu, ramp_time=args.ramp, feedback=feedback)
        print(f"\n--- {name} ---")
        observer = DisturbanceObserver(mpc.f_xdot, args.dt_fmu, tau=args.tau) if obs else None
        runs[name] = run_cosim(mpc, fmu, iface, bic, driver, args.T, args.dt_fmu, observer=observer)
        if hasattr(fmu, "close"):
            fmu.close()

    x0 = runs["FF only"][0]["x"][0]
    target = fb.bicycle_open_loop(bic, driver, x0, args.T, mpc.dt)
    for name, (lp, lf) in runs.items():
        print(f"\n=== {name} ===")
        fb.summarise(lp, target, mpc)
        e = lf["kappa"] - lf["kappa_ref"]
        print(f"Slip tracking: RMS {np.sqrt(np.mean(e**2)):.4f}, max {np.abs(e).max():.4f}; "
              f"kappa range {lf['kappa'].min():.3f} .. {lf['kappa'].max():.3f}; "
              f"peak |T - T_ff| {np.abs(lf['T'] - lf['T_ff']).max():.0f} Nm")
        if np.any(lp["d"]):
            print(f"Disturbance estimate at the end: d_vx {lp['d'][-1, 0]:+.3f} m/s^2, "
                  f"d_vy {lp['d'][-1, 1]:+.3f} m/s^2, d_r {lp['d'][-1, 2]:+.3f} rad/s^2")

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        stem = args.save_fig
        lp = runs["FF + slip PI + d-obs"][0]
        fb.plot(lp, target, None, title=f"MPC (offset-free) + slip PI on the FMU, vx0 = {args.vx0} m/s",
                fname=f"{stem}_planar.png" if stem else None, show=False)
        plot_compare(runs, target, fname=f"{stem}_compare.png" if stem else None, show=False)
        plot_fast(runs, fname=f"{stem}_wheels.png" if stem else None, show=not args.no_plot)
