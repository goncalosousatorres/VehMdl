"""
Export the slip-ratio double-track model (models/planar/doubletrack_kappa) as
an FMI 3.0 Model Exchange FMU with CasADi, import it with FMPy, and run a
step-steer manoeuvre. The FMU result is checked against the same model
simulated natively in CasADi (IDAS, exact algebraic load transfer).

    python fmu_dt_kappa.py --demo            # export + import + step steer

FMU contents
    states   s, vx, vy, r                       (start values: --vx0)
    inputs   delta_f, delta_r [rad], kappa_fl, kappa_fr, kappa_rl, kappa_rr [-]
    outputs  ax, ay [m/s^2], r_dot [rad/s^2], beta [rad]
    Vehicle parameters are baked in as constants (from the YAML used at export).

Load transfer
    The model's load-transfer accelerations z = [ax, ay] are defined by an
    algebraic loop (g_alg = 0). A Model Exchange FMU has no solver for that,
    so the loop is made explicit: n_newton unrolled Newton iterations from
    z = 0 inside the exported expressions. The script prints the remaining
    residual; with the demo car 3 iterations are at machine precision.

Requirements
    CasADi >= 3.8 (DaeBuilder.export_fmu, flagged experimental by CasADi),
    a C compiler on the PATH (--compiler gcc for MinGW-w64 gcc on Windows), FMPy (provides the FMI 3 headers and the
    importer). The FMU is compiled for THIS platform only.
"""
import argparse
import os
import zipfile
from pathlib import Path

import casadi as ca
import numpy as np

from models.planar.doubletrack_kappa.planar_doubletrack_kappa import (
    build_planar_doubletrack_kappa_model, X_NAMES, U_NAMES,
)

Y_NAMES = ["ax", "ay", "r_dot", "beta"]


# ---------------------------------------------------------------- explicit model
def explicit_model(model, veh, n_newton=3):
    """x_dot(x, u) and y(x, u) with the load-transfer loop solved by unrolled Newton."""
    from core.parameters import extract_param_vector
    p_num = ca.DM(extract_param_vector(veh, model["p_names"])) if model["p_names"] else ca.DM([])
    x, u, z, p = model["x"], model["u"], model["z"], model["p"]
    av = model["all_vars"]

    g = model["g_alg"]
    f_newton = ca.Function("f_newton", [x, u, z, p], [g, ca.jacobian(g, z)])
    f_out = ca.Function("f_out", [x, u, z, p], [model["x_dot"], ca.vertcat(*[av[n] for n in Y_NAMES]), g])

    xs, us = ca.MX.sym("x", x.shape[0]), ca.MX.sym("u", u.shape[0])
    zk = ca.MX.zeros(2)
    for _ in range(n_newton):
        gk, Jk = f_newton(xs, us, zk, p_num)
        zk = zk - ca.solve(Jk, gk)
    xdot, y, res = f_out(xs, us, zk, p_num)
    return ca.Function("dt_kappa_explicit", [xs, us], [xdot, y, res], ["x", "u"], ["xdot", "y", "res"])


# ---------------------------------------------------------------- FMU export
def compiler_options(choice="auto"):
    """
    Options for CasADi's "shell" compiler plugin used by compile_fmu.

    auto : CasADi's platform default (MSVC cl.exe on Windows, the system C
           compiler elsewhere), except on Windows without cl.exe on the PATH
           but with gcc (MinGW-w64), where gcc is used.
    gcc  : gcc for compiling and linking, with all flags set explicitly so
           CasADi's MSVC defaults on Windows are not used. On Windows this
           needs a 64-bit MinGW-w64 gcc (to match 64-bit Python/FMPy);
           libgcc is linked statically so the DLL has no MinGW runtime
           dependency.
    msvc : CasADi's default (cl.exe); run from a VS developer prompt.
    """
    import shutil
    import sys
    is_win = sys.platform.startswith("win")
    if choice == "auto":
        if is_win and shutil.which("cl") is None and shutil.which("gcc") is not None:
            choice = "gcc"
        else:
            return {}
    if choice == "msvc":
        return {}
    if choice == "gcc":
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("--compiler gcc: no 'gcc' on the PATH")
        return {
            "compiler": "gcc",
            "linker": "gcc",
            "compiler_setup": "-c -O2" + ("" if is_win else " -fPIC"),
            "linker_setup": "-shared" + (" -static-libgcc" if is_win else ""),
            "compiler_include_flag": "-I",
            "compiler_output_flag": "-o ",
            "linker_output_flag": "-o ",
        }
    raise ValueError(f"Unknown compiler choice '{choice}'")


def export_fmu(f_expl, name, out_dir, x0, include_dirs, compiler="auto"):
    """Build a DaeBuilder from the explicit model and export/compile/pack an FMU."""
    db = ca.DaeBuilder(name)
    xs = [db.add(n, "local", {}) for n in X_NAMES]
    us = [db.add(n, "input", {}) for n in U_NAMES]
    ys = [db.add(n, "output", {}) for n in Y_NAMES]

    xdot, y, _ = f_expl(ca.vertcat(*xs), ca.vertcat(*us))
    for i, xi in enumerate(xs):
        db.eq(db.der(xi), xdot[i], {})
    for i, yi in enumerate(ys):
        db.eq(yi, y[i], {})

    for n, v in zip(X_NAMES, x0):
        db.set_start(n, float(v))
    for n in U_NAMES:
        db.set_start(n, 0.0)
    # Units go into the descriptions: CasADi 3.8.2 writes unit attributes
    # without the UnitDefinitions block, which makes the FMU fail FMI validation.
    for n, unit in zip(X_NAMES + U_NAMES + Y_NAMES,
                       ["m", "m/s", "m/s", "rad/s", "rad", "rad", "-", "-", "-", "-",
                        "m/s^2", "m/s^2", "rad/s^2", "rad"]):
        db.set_description(n, f"[{unit}]")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(out_dir)                      # export/compile write into the cwd
    try:
        files = db.export_fmu({"no_warning": True})
        copts = {"include_dirs": [str(d) for d in include_dirs]}
        shell_opts = compiler_options(compiler)
        if shell_opts:
            copts["compiler_options"] = shell_opts
        files = db.compile_fmu(files, copts)
        cwd_after = Path(os.getcwd()).resolve()
        if cwd_after != out_dir:
            print(f"  note: compile_fmu changed the working folder to {cwd_after}")
        os.chdir(out_dir)

        # Resolve every generated file to an absolute path. CasADi returns
        # names relative to the working folder; on a Windows/gcc run
        # pack_fmu could not open buildDescription.xml although it had been
        # generated, so do not rely on relative paths at packing time.
        resolved = {}
        for local, arc in files.items():
            pl = Path(local)
            cands = [pl] if pl.is_absolute() else [out_dir / pl, cwd_after / pl]
            found = next((c for c in cands if c.is_file()), None)
            if found is None:
                hits = [h for h in out_dir.rglob(pl.name) if h.is_file()]
                found = hits[0] if hits else None
            if found is None:
                raise RuntimeError(f"Generated file not found: {local!r} (looked in {out_dir} and {cwd_after})")
            resolved[found.resolve()] = arc.replace("\\", "/")

        # Pack with Python's zipfile rather than DaeBuilder.pack_fmu (failed
        # on Windows with "could not open buildDescription.xml").
        fmu_path = out_dir / f"{name}.fmu"
        if fmu_path.exists():
            fmu_path.unlink()
        with zipfile.ZipFile(fmu_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for src, arc in resolved.items():
                zf.write(src, arc)
        for src in resolved:
            try:
                os.remove(src)
            except OSError:
                pass        # e.g. the DLL may still be loaded on Windows
    finally:
        os.chdir(cwd)
    check_fmu(fmu_path, name)
    return fmu_path


def check_fmu(fmu_path, name):
    """Fail loudly if the archive lacks the model description or the binary."""
    with zipfile.ZipFile(fmu_path) as zf:
        entries = {i.filename: i.file_size for i in zf.infolist()}
    print(f"FMU contents ({fmu_path.stat().st_size / 1e3:.0f} kB):")
    for e, size in sorted(entries.items()):
        print(f"    {size:>9d}  {e}")
    binaries = [e for e in entries if e.startswith("binaries/")
                and e.rsplit("/", 1)[-1].startswith(name) and e.endswith((".so", ".dll", ".dylib"))]
    problems = []
    if "modelDescription.xml" not in entries:
        problems.append("no modelDescription.xml")
    if not binaries:
        problems.append("no compiled binary under binaries/<platform>/ - compilation did not produce it")
    if problems:
        raise RuntimeError(f"Incomplete FMU {fmu_path}: " + "; ".join(problems)
                           + ". Check the compiler output above (try --compiler gcc on Windows).")


# ---------------------------------------------------------------- manoeuvre
def step_steer(t, amp_deg=2.0, t_on=1.0, ramp=0.2):
    s = np.clip((t - t_on) / ramp, 0.0, 1.0)
    return np.deg2rad(amp_deg) * s * s * (3 - 2 * s)


def simulate_fmu(fmu_path, T, dt, u_fun, rel_tol=1e-8):
    """Import the FMU with FMPy and simulate it. u_fun(t) -> 6 inputs.
    FMPy (CVode) updates the inputs at its communication points (every dt)."""
    import fmpy
    t = np.arange(0.0, T + dt / 2, dt)
    sig = np.zeros(len(t), dtype=[("time", np.float64)] + [(n, np.float64) for n in U_NAMES])
    sig["time"] = t
    U = np.array([u_fun(ti) for ti in t])
    for i, n in enumerate(U_NAMES):
        sig[n] = U[:, i]
    return fmpy.simulate_fmu(str(fmu_path), start_time=0.0, stop_time=T, solver="CVode",
                             output_interval=dt, input=sig, output=X_NAMES + Y_NAMES,
                             relative_tolerance=rel_tol)


def compare(res, Xn, Yn):
    n = min(len(res), len(Xn))
    out = {nm: np.abs(res[nm][:n] - Xn[:n, i]).max() for i, nm in enumerate(X_NAMES) if nm != "s"}
    out.update({nm: np.abs(res[nm][:n] - Yn[:n, i]).max() for i, nm in enumerate(Y_NAMES)})
    return out


def simulate_native(model, veh, x0, T, dt, u_fun):
    """Same model in CasADi: DAE with exact algebraic load transfer (IDAS).
    Inputs are held constant over each step (zero-order hold): FMPy updates
    FMU inputs only at its communication points, so this makes the two
    simulations see the same input signal."""
    from core.parameters import extract_param_vector
    p_num = ca.DM(extract_param_vector(veh, model["p_names"])) if model["p_names"] else ca.DM([])
    x, u, z, p = model["x"], model["u"], model["z"], model["p"]
    av = model["all_vars"]
    dae = {"x": x, "z": z, "p": u, "ode": ca.substitute(model["x_dot"], p, p_num),
           "alg": ca.substitute(model["g_alg"], p, p_num)}
    F = ca.integrator("F", "idas", dae, 0.0, dt / 10, {"abstol": 1e-10, "reltol": 1e-10})
    f_y = ca.Function("y", [x, u, z, p], [ca.vertcat(*[av[n] for n in Y_NAMES])])

    rf = ca.rootfinder("rf", "newton", ca.Function("g", [z, ca.vertcat(x, u)], [dae["alg"]]))
    t = np.arange(0.0, T + dt / 2, dt)
    xk, zk = np.asarray(x0, float), np.zeros(2)
    X, Y = [], []
    for ti in t:
        uk = u_fun(ti)
        zk = np.array(rf(zk, ca.vertcat(xk, uk))).flatten()
        X.append(xk.copy()); Y.append(np.array(f_y(xk, uk, zk, p_num)).flatten())
        for j in range(10):                     # input held over the step (zero-order hold),
            sol = F(x0=xk, z0=zk, p=uk)         # like FMPy's input handling at dt = output_interval
            xk, zk = np.array(sol["xf"]).flatten(), np.array(sol["zf"]).flatten()
    return t, np.array(X), np.array(Y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="use examples/vehicles/demo_4wd.yaml")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml")
    ap.add_argument("--out", default="build/fmu", help="output folder for the FMU")
    ap.add_argument("--name", default="dt_kappa")
    ap.add_argument("--vx0", type=float, default=20.0)
    ap.add_argument("--amp-deg", type=float, default=2.0, help="front steer step [deg]")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--n-newton", type=int, default=3)
    ap.add_argument("--compiler", choices=["auto", "gcc", "msvc"], default="auto",
                    help="C compiler for the FMU binary (auto: gcc on Windows if cl.exe is not found)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None)
    args = ap.parse_args()

    import fmpy
    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    root = Path(__file__).resolve().parent

    def resolve(p):
        p = Path(p)
        return p if (p.is_file() or p.is_absolute()) else root / p

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
    veh = load_vehicle_parameters(str(resolve(args.vehicle)))
    settings = load_model_settings(str(resolve(args.settings)))
    model = build_planar_doubletrack_kappa_model(veh, settings)
    x0 = [0.0, args.vx0, 0.0, 0.0]

    # 1) explicit model + residual check of the unrolled Newton
    f_expl = explicit_model(model, veh, args.n_newton)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        xr = [0.0, rng.uniform(5, 40), rng.uniform(-1, 1), rng.uniform(-0.6, 0.6)]
        ur = np.r_[rng.uniform(-0.2, 0.2, 2), rng.uniform(-0.1, 0.1, 4)]
        worst = max(worst, float(ca.norm_inf(f_expl(xr, ur)[2])))
    print(f"Load-transfer loop: {args.n_newton} Newton iterations, worst residual "
          f"{worst:.1e} m/s^2 over 200 random states/inputs")

    # 2) export
    fmu_path = export_fmu(f_expl, args.name, resolve(args.out), x0,
                          [Path(fmpy.__file__).parent / "c-code"], args.compiler)
    print(f"FMU written: {fmu_path}")
    md = fmpy.read_model_description(str(fmu_path))
    print(f"  FMI {md.fmiVersion}, model exchange: {md.modelExchange is not None}, "
          f"variables: {[v.name for v in md.modelVariables]}")

    # 3) exactness check: constant inputs (input timing cannot matter here)
    def u_const(t):
        u = np.zeros(6); u[0] = np.deg2rad(args.amp_deg); u[4] = u[5] = 0.01
        return u
    res_c = simulate_fmu(fmu_path, 2.0, 0.01, u_const, rel_tol=1e-10)
    _, Xc, Yc = simulate_native(model, veh, x0, 2.0, 0.01, u_const)
    err_c = compare(res_c, Xc, Yc)
    print("Exactness check, constant inputs (FMU vs native CasADi, max abs diff): "
          + ", ".join(f"{k} {v:.1e}" for k, v in err_c.items()))

    # 4) step steer through the imported FMU
    def u_step(t):
        u = np.zeros(6); u[0] = step_steer(t, args.amp_deg)
        return u
    res = simulate_fmu(fmu_path, args.T, 0.01, u_step)
    print(f"Step steer {args.amp_deg} deg via FMPy: final vx {res['vx'][-1]:.3f} m/s, "
          f"r {res['r'][-1]:.4f} rad/s, ay {res['ay'][-1]:.3f} m/s^2, beta {np.rad2deg(res['beta'][-1]):.3f} deg")
    t, Xn, Yn = simulate_native(model, veh, x0, args.T, 0.01, u_step)
    err = compare(res, Xn, Yn)
    print("  vs native (input held per 10 ms step in both): "
          + ", ".join(f"{k} {v:.1e}" for k, v in err.items()))
    print("  (differences are only in the steering ramp: FMPy's input timing within a"
          " communication step; see the constant-input check above)")

    if not args.no_plot or args.save_fig:
        import matplotlib
        if args.no_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
        axs[0].plot(t, np.rad2deg(step_steer(t, args.amp_deg)), "k"); axs[0].set_ylabel(r"$\delta_f$ [deg]")
        for a, nm, scale, lab in ((axs[1], "r", 1, "r [rad/s]"), (axs[2], "ay", 1, r"$a_y$ [m/s$^2$]"),
                                  (axs[3], "beta", 180 / np.pi, r"$\beta$ [deg]")):
            a.plot(res["time"], res[nm] * scale, lw=2.5, alpha=0.6, label="FMU (FMPy)")
            j = X_NAMES.index(nm) if nm in X_NAMES else None
            yn = Xn[:, j] if j is not None else Yn[:, Y_NAMES.index(nm)]
            a.plot(t, yn * scale, "k--", lw=1, label="native CasADi")
            a.set_ylabel(lab); a.legend(fontsize=8)
        axs[-1].set_xlabel("t [s]")
        axs[0].set_title(f"Step steer {args.amp_deg} deg @ {args.vx0} m/s - exported FMU vs native model")
        plt.tight_layout()
        if args.save_fig:
            fig.savefig(args.save_fig, dpi=130)
        if not args.no_plot:
            plt.show()
