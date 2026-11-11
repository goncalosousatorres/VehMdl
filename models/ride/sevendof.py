"""
Linear 7-DOF ride model (full car) with one force actuator per corner.

Generalised coordinates (deviations from static equilibrium, small angles):
    q = [z, phi, theta, zu_fl, zu_fr, zu_rl, zu_rr]
    z      sprung-mass heave at the CG, + up                     [m]
    phi    roll,  + about body x (x fwd, y left, z up) -> left side up   [rad]
    theta  pitch, + about body y -> nose down                    [rad]
    zu_i   unsprung-mass vertical displacement, + up             [m]

State x = [q, q_dot] (14). Inputs:
    u  (4) actuator forces, acting between body and wheel, + pushes body up
    w  (9) [z_r (4), z_r_dot (4), 1]  road heights/velocities under each
           tyre and a constant channel for the inertial moments from ax, ay

    x_dot = A x + B u + E w
    Fz    = C_fz x + D_fz w                (absolute tyre loads, incl. static)
    defl  = C_defl x                       (suspension deflection, + compression)
    vrel  = C_vrel x                       (deflection rate)

Corner forces on the body:
    F_i = -k_i d_i - c_i d_i_dot + ARB_i + u_i,   d_i = z_b,i - zu_i
    (d_i < 0 is compression; C_defl reports compression as +)

Load transfer from ax, ay:
  - Sprung-mass roll moment about the roll axis: m_s ay (hCG - h_ra), via springs.
  - Geometric (roll-centre) part m_s,axle ay h_rc,axle and the unsprung part
    go straight to the tyre loads (quasi-static, not through the dynamics).
  - Pitch moment on the sprung mass: -m_s ax hCG (NO anti-dive/anti-squat
    geometry; all longitudinal transfer goes through the springs).

Assumptions / limitations
  - Linear springs, dampers, ARBs and point-contact linear tyres. The tyre
    model is only valid while Fz > 0 (no lift-off).
  - Sprung CG at the vehicle xCG and hCG (unsprung masses not subtracted from
    the CG location).
  - Actuators are ideal force sources (no actuator dynamics).
"""
import numpy as np

G = 9.81
CORNERS = ("fl", "fr", "rl", "rr")


def build_7dof(veh):
    rd = veh["ride"]
    geom = veh["geometry"]
    m = veh["mass"]["m"]
    lf = geom["xCG"]
    l = geom["l"]
    lr = l - lf
    tf, tr = geom["tf"], geom["tr"]
    hcg = geom.get("hCG", geom.get("h_cg"))
    if hcg is None:
        raise KeyError("geometry.hCG is required")

    m_uf, m_ur = rd["m_unsprung_f"], rd["m_unsprung_r"]          # per corner
    m_s = m - 2 * m_uf - 2 * m_ur
    Ixx, Iyy = rd["Ixx_s"], rd["Iyy_s"]

    pos = {"fl": (lf, tf / 2), "fr": (lf, -tf / 2), "rl": (-lr, tr / 2), "rr": (-lr, -tr / 2)}
    ax_ = {"fl": "f", "fr": "f", "rl": "r", "rr": "r"}
    k = np.array([rd[f"k_spring_{ax_[c]}"] for c in CORNERS])
    c = np.array([rd[f"c_damper_{ax_[c]}"] for c in CORNERS])
    kt = np.array([rd[f"k_tyre_{ax_[c]}"] for c in CORNERS])
    ct = np.array([rd.get(f"c_tyre_{ax_[c]}", 0.0) for c in CORNERS])
    mu = np.array([m_uf, m_uf, m_ur, m_ur])

    # q -> suspension extension d_i = z_b,i - zu_i
    Gm = np.zeros((4, 7))
    for i, cn in enumerate(CORNERS):
        x, y = pos[cn]
        Gm[i, 0:3] = (1.0, y, -x)
        Gm[i, 3 + i] = -1.0

    # Suspension stiffness incl. anti-roll bars (wheel-rate, per axle)
    Ks = np.diag(k)
    for (iL, iR, key) in ((0, 1, "k_arb_f"), (2, 3, "k_arb_r")):
        ka = rd.get(key, 0.0)
        # F_L = -ka (d_L - d_R), F_R = +ka (d_L - d_R)
        Ks[iL, iL] += ka; Ks[iL, iR] -= ka
        Ks[iR, iL] -= ka; Ks[iR, iR] += ka
    Cs = np.diag(c)

    M = np.diag(np.r_[m_s, Ixx, Iyy, mu])
    Kt = np.zeros((7, 7)); Kt[3:, 3:] = np.diag(kt)
    Ct = np.zeros((7, 7)); Ct[3:, 3:] = np.diag(ct)

    K = Gm.T @ Ks @ Gm + Kt
    C = Gm.T @ Cs @ Gm + Ct
    Bq = Gm.T                                   # actuator forces -> generalised forces
    Eq_road = np.zeros((7, 8))
    Eq_road[3:, 0:4] = np.diag(kt)
    Eq_road[3:, 4:8] = np.diag(ct)

    Minv = np.linalg.inv(M)
    A = np.block([[np.zeros((7, 7)), np.eye(7)], [-Minv @ K, -Minv @ C]])
    B = np.vstack([np.zeros((7, 4)), Minv @ Bq])
    E_road = np.vstack([np.zeros((7, 8)), Minv @ Eq_road])

    # Static tyre loads (whole vehicle)
    Fz0 = np.array([m * G * lr / l / 2] * 2 + [m * G * lf / l / 2] * 2)

    # Tyre load = Fz0 + transfer + kt (z_r - zu) + ct (z_r_dot - zu_dot)
    C_fz = np.zeros((4, 14))
    D_fz = np.zeros((4, 8))
    for i in range(4):
        C_fz[i, 3 + i] = -kt[i]
        C_fz[i, 7 + 3 + i] = -ct[i]
        D_fz[i, i] = kt[i]
        D_fz[i, 4 + i] = ct[i]

    C_defl = np.hstack([-Gm, np.zeros((4, 7))])     # + compression
    C_vrel = np.hstack([np.zeros((4, 7)), -Gm])

    h_rc_f, h_rc_r = rd.get("h_rc_f", 0.0), rd.get("h_rc_r", 0.0)
    h_ra = h_rc_f + (h_rc_r - h_rc_f) * lf / l      # roll-axis height under the CG
    h_u = rd.get("h_unsprung", veh["tyres"]["front"].get("roll_rad", 0.3))
    m_sf, m_sr = m_s * lr / l, m_s * lf / l

    def w_const(ax, ay):
        """Generalised inertial forces on the sprung mass from (ax, ay) -> x_dot column."""
        Q = np.zeros(7)
        Q[1] = m_s * ay * (hcg - h_ra)       # roll moment, ay>0 lifts the left side
        Q[2] = -m_s * ax * hcg               # pitch moment, ax>0 lifts the nose
        return np.r_[np.zeros(7), Minv @ Q]

    def fz_transfer(ax, ay):
        """Quasi-static transfer not carried by the springs (roll centre + unsprung)."""
        dF = np.zeros(4)
        dF_f = (m_sf * ay * h_rc_f + 2 * m_uf * ay * h_u) / tf
        dF_r = (m_sr * ay * h_rc_r + 2 * m_ur * ay * h_u) / tr
        dF += np.array([-dF_f, dF_f, -dF_r, dF_r])
        dF_long = (2 * m_uf + 2 * m_ur) * ax * h_u / l / 2
        dF += np.array([-dF_long, -dF_long, dF_long, dF_long])
        return dF

    return {
        "A": A, "B": B, "E_road": E_road,
        "C_fz": C_fz, "D_fz": D_fz, "Fz0": Fz0,
        "C_defl": C_defl, "C_vrel": C_vrel,
        "w_const": w_const, "fz_transfer": fz_transfer,
        "m_s": m_s, "Ixx": Ixx, "Iyy": Iyy,
        "x_names": ["z", "phi", "theta", "zu_fl", "zu_fr", "zu_rl", "zu_rr"]
                   + ["z_dot", "phi_dot", "theta_dot", "zu_fl_dot", "zu_fr_dot", "zu_rl_dot", "zu_rr_dot"],
    }
