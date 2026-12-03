# VehMdl – Vehicle Dynamics & Inverse Modelling Toolkit

VehMdl is a Python-based research framework for vehicle dynamics, inverse modelling, and state/parameter estimation, developed as part of a PhD project focused on tyre force reconstruction, model identification, and lap time simulation.

The project aims to create a modular, extensible codebase capable of supporting:
- Forward vehicle simulation
- Inverse dynamics (tyre forces and slips from telemetry)
- Parameter and state estimation
- Optimal-control-based lap time simulation
- Integration with FMU/Modelica models

---

## Project Goals

### Core Objectives
- Compute tyre forces and slips from telemetry (inverse dynamics)
- Estimate tyre and vehicle parameters
- Build a reliable planar/3D vehicle model in Python
- Replace MATLAB-heavy workflows with Python/C++
- Prepare the basis for optimal control lap time simulation (CasADi)
- Enable FMU-based workflows (Modelica ↔ Python)

---

## Repository Structure

VehMdl/
  models/               – Vehicle and tyre model implementations
  utils/                – Math, geometry, helper tools
  notebooks/            – Development notebooks and experiments
      experiments.ipynb
      test_models.ipynb
  main.py               – Main entry script
  test_env.py           – Simple environment test
  requirements.txt      – (to be created)

---

## Features

### Implemented
- Base repository structure
- Initial modelling utilities
- Notebook playgrounds
- Test environment script

### In Development
- Planar vehicle model
- Tyre model (Magic Formula / simplified MF)
- Slip angle and slip ratio calculation from telemetry
- Aerodynamic terms using ClA and CdA
- Parameter estimation tools
- Telemetry loader

### Planned
- Complete inverse dynamics pipeline
- Forward simulation engine
- Optimal lap time solver (CasADi-based)
- FMU export and FMI integration
- Python/C++ performance modules
- Validation datasets and automated tests
- Example simulations and documentation

---

## Installation

### 1. Create a Python environment

Using conda:
conda create -n vehmdl python=3.10
conda activate vehmdl

Using venv:
python -m venv venv
source venv/bin/activate    (macOS/Linux)
venv\Scripts\activate       (Windows)

### 2. Install dependencies

Once requirements.txt is created:
pip install -r requirements.txt

Optional:
pip install casadi

---

## Running the Code

Quick test:
python test_env.py

Run main:
python main.py

Use notebooks:
jupyter notebook

---

## Testing (planned structure)

tests/
  test_vehicle_model.py
  test_tyre_model.py
  test_utils.py

---

## Academic Context

This repository contributes to PhD research on:
- Inverse dynamics for tyre force and slip reconstruction
- Parameter estimation from telemetry
- Reduced vehicle models for real-time applications
- Lap time optimisation and optimal control
- Integration with FMUs, Modelica, and industry tools

---

## License

MIT License (subject to change)

---

## Slip-ratio double-track model and acceleration envelope (4WD, front/rear steer)

- `models/planar/doubletrack_kappa/` – planar double-track model with the four
  slip ratios and front/rear steer angles as inputs (no powertrain, no wheel
  speed states; wheel torque recovered as `T = R·Fx`). Includes longitudinal and
  lateral load transfer driven by algebraic accelerations `z = [ax_lt, ay_lt]`;
  consumers must enforce `g_alg = 0`.
- `acc_envelope_dt_kappa.py` – for a given state `(vx, vy, r)`, maximises the
  attainable acceleration along a direction in `(ax, ay, L·r_dot)` space, with
  optional per-wheel motor torque/power and brake limits. Sweeps directions with
  warm starts and plots the 3D envelope.
- `examples/vehicles/demo_4wd.yaml` + `examples/settings/demo_4wd_settings.yaml` – placeholder vehicle (not a real car) and settings so the script
  runs without `data/`: `python acc_envelope_dt_kappa.py --demo --vx 20 --r 0.3`.

## 7-DOF ride model and active-suspension envelope

- `models/ride/sevendof.py` – linear full-car ride model (heave, roll, pitch +
  4 unsprung masses) with one force actuator per corner, springs, dampers,
  anti-roll bars, linear tyres, roll-centre and unsprung load transfer from
  (ax, ay). No anti-dive/anti-squat geometry.
- `ride_envelope_7dof.py` – for a given state, (ax, ay) and road input, the
  attainable (z_dd, phi_dd, theta_dd) along any direction. Over a horizon `dt`
  the model is propagated exactly (matrix exponential) and tyre-load and
  stroke limits are enforced; each direction is an LP, so results are global
  and the envelope is a convex polytope. `--dt 0` gives the instantaneous one.
  `python ride_envelope_7dof.py --demo --ay 8 --dt 0.05`

## NMPC on the slip-ratio double-track model

- `control/mpc_doubletrack_kappa.py` – nonlinear MPC (CasADi Opti + IPOPT,
  multiple shooting, RK4) on `doubletrack_kappa`: front/rear steering and four
  wheel slip ratios as inputs, actuator rate limits, steer/slip bounds, slip
  angle and wheel-load limits, per-wheel motor torque/power limits, optional
  friction ellipse. Tracks any set of model outputs (configured in
  `settings.mpc.track`) against an external reference.
- `mpc_dt_kappa.py` – closed-loop simulation. Reference from `--ref file.csv`
  or `.npz` (column `t` plus one column per tracked signal, SI units, rad);
  without `--ref` a synthetic yaw-rate step at zero sideslip is used.
  `python mpc_dt_kappa.py --demo`

## Model following: double track + MPC matching a bicycle reference

- `control/reference_bicycle.py` – runs the existing single-track model with
  its own parameter set as a reference generator: initialised from the plant
  state (vx, vy, r), simulated over the MPC horizon under the driver's inputs,
  returns the reference for the tracked signals. Driver scenarios: step, sine,
  or CSV (`t, delta [rad], r_pedal`).
- `mpc_follow_bicycle.py` – closed loop: bicycle → reference → MPC → plant →
  re-initialise the bicycle from the plant, every step. Options: `--no-reset`
  (bicycle open loop), `--preview` (future driver input known; default holds
  the current input), `--no-rear-steer`. Compares against the bicycle's own
  open-loop response and the double track without MPC.
  `python mpc_follow_bicycle.py --demo --scenario sine`
- Demo reference: `examples/vehicles/demo_reference_bicycle.yaml` (near-neutral
  steer, lower Iz; one tyre per axle, so axle stiffnesses) and
  `examples/settings/demo_reference_bicycle_settings.yaml`.

## FMU export / import example

- `fmu_dt_kappa.py` – exports the slip-ratio double-track model as an FMI 3.0
  Model Exchange FMU with CasADi (`DaeBuilder.export_fmu`, CasADi >= 3.8,
  flagged experimental by CasADi), imports it with FMPy and runs a step steer.
  Inputs: `delta_f, delta_r, kappa_fl..rr`; states `s, vx, vy, r`; outputs
  `ax, ay, r_dot, beta`; vehicle parameters baked in. The algebraic
  load-transfer loop is made explicit by unrolled Newton iterations.
  Needs a C compiler; the FMU is built for the current platform only and is
  written to `build/fmu/` (gitignored).
  `python fmu_dt_kappa.py --demo`

## Ride model following: active suspension + MPC matching a passive reference car

- `control/mpc_ride_7dof.py` – linear MPC on the 7-DOF ride model with four
  corner force actuators, built with CasADi `Opti("conic")` (single shooting,
  compiled once with `opti.to_function`, qpOASES by default): actuator force,
  power (at the current deflection rate) and rate limits, soft stroke and
  no-wheel-lift limits. Tracks any ride
  signal (`z, phi, theta`, their rates and accelerations, deflections, tyre
  loads; see `models/ride/discrete.py`) configured in `ride_mpc.track`.
- `control/reference_ride.py` – passive 7-DOF reference car with its own
  parameter set (no actuators).
- `models/ride/discrete.py` – exact ZOH discretisation (CasADi CVODES), output maps,
  and the substepped plant. `models/ride/road.py` – road (flat, bump,
  one-sided bump, ISO 8608 random) and manoeuvre (step/sine ay, braking,
  acceleration) inputs; each car's rear wheels see the road after its own
  wheelbase.
- `mpc_follow_ride.py` – closed loop: reference car → reference → MPC → plant.
  By default the reference car runs open loop and the MPC tracks its
  trajectory; `--reset` re-initialises it from the plant every step (as in
  `mpc_follow_bicycle.py`, works less well for ride). `--preview none|wheelbase|full`
  sets what the MPC knows of the road/manoeuvre ahead. Compares against the
  reference car's own response and the controlled car with actuators off.
  `python mpc_follow_ride.py --demo --road bump`,
  `python mpc_follow_ride.py --demo --road none --manoeuvre step-ay --amp 6`
- Demo: `examples/vehicles/demo_reference_ride.yaml` (softer heave, flatter
  roll than `demo_4wd.yaml`) and `examples/settings/demo_ride_follow_settings.yaml`.
- ax, ay are prescribed inputs: the ride models are not coupled to the planar
  models, and the actuators are ideal force sources.

## Full model following: handling + ride (cascade, one-way coupling)

- `mpc_follow_full.py` – the two followers in cascade. The planar NMPC
  (every 0.05 s) makes the double track follow the bicycle; the double-track
  plant is integrated every ride step (0.01 s) and its `ax`, `ay` and
  travelled distance drive BOTH ride models: the passive reference 7-DOF
  (ride target) and the controlled car's 7-DOF, whose ride MPC tracks the
  target with the four actuators. Over the ride horizon, `ax`/`ay` come from the
  planar NMPC's prediction (`--acc-preview planar`, default) or are held
  (`hold`); the road preview is `--road-preview none|wheelbase|full`, as in
  `mpc_follow_ride.py`.
  `python mpc_follow_full.py --demo`,
  `python mpc_follow_full.py --demo --road random --road-class C --road-preview full`
- Target car: `examples/vehicles/demo_reference_full.yaml`, ONE file with the
  bicycle sections and the ride section (shared mass and geometry).
- One-way coupling: the planar plant's tyre loads come from its own
  quasi-static load transfer, so the actuators do not affect handling yet.

## MPC on a torque-input FMU: slip controller + offset-free MPC

- `mpc_fmu_cosim.py` – the planar NMPC (slip-ratio inputs, every 0.05 s)
  driving a plant whose inputs are front/rear steer and four wheel torques,
  stepped every 1 ms. `control/torque_interface.py` sits in between: it
  ramps and holds the MPC input, recomputes the feedforward torque
  `T_ff = R Fx` at the measured state every step, and closes a slip-ratio PI
  per wheel (`control/slip_controller.py`).
  `python mpc_fmu_cosim.py --demo`, `python mpc_fmu_cosim.py --demo --scenario sine --freq 0.7`
- Plant: `models/fmu_example/vehicle_fmu.py`, an example "FMU" (double track +
  wheel-speed states, torque inputs) whose tyres differ from the MPC's model
  (`--mu-scale`, `--Kx-scale`, `--Ky-scale-f`, `--Ky-scale-r`), or is a
  different car altogether with `--structure different` (mass, inertia, CG,
  roll-stiffness split, tyre curve shape, plus steering actuator lag and
  compliance, which the MPC's model does not have). The observer removes
  static (parameter) mismatch well; the unmodelled steering lag leaves
  transient errors it cannot remove. A real FMI 2.0
  co-simulation FMU runs through FMPy with `--fmu my.fmu --fmu-map ... --fmu-start ...`.
- Offset-free MPC: `control/disturbance_observer.py` estimates the
  model/plant mismatch as accelerations `d` on (vx, vy, r) (low-pass of the
  model residual, `--tau`); the MPC predicts with `f + [0, d]` (inside the
  integrator and in the load-transfer accelerations) via
  `mpc.solve(x, u_prev, ref, d=d_hat)`. Without it the MPC has no integral
  action and settles at the wrong model's steady state.
- Three runs are compared: FF torque only, FF + slip PI, FF + slip PI + observer.
  Slip PI alone tracks kappa exactly but, with softer plant tyres, makes LESS
  force than the model expects (vx drifts); the observer removes that and the
  understeer mismatch (step steer: r RMS error 0.018 -> 0.003 rad/s).
- `slip_control_demo.py` – the slip loop alone with a prescribed kappa_ref
  (drive and braking; the FF-only braking case locks the wheels on the
  lower-friction plant).
