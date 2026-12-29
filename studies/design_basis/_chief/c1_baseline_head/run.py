"""c1 - chief-engineer check: the imaging head as it will be built.

The panel memos give the plate field and the one-frequency SNR for cubes that touch, with the magnet
face 6.0 mm behind the skin.  The design basis fixes a real stack: cubes on a 12.75 mm pitch (0.05 mm
insulating joints, verifier item VI-001 / system SYS-14) and the magnet face 7.0 mm behind the skin
(the gradient board sits between RF shield and magnet).  This script recomputes, for the three
cassettes that fit the same frame (6, 7 or 8 cubes along B0, 8 across, 1 deep):

  V  validation: my use of the imaging panel's calculator (sslib) and of magpylib against numbers
     that the panel verifier confirmed with independent code (touching cubes, 6.0 mm);
  A  on-axis field, gradient and Larmor frequency of the as-designed stack; joint and remanence
     sensitivity;
  B  one-frequency CPMG operating point per depth (passive ring-down, 100 W peak, 1.0 W average,
     75 K preamplifier, diffusion factor 1.3): SNR per root second, echo spacing, slice, tank
     voltage, gradient x echo spacing, fluid/muscle train-decay ratio; slice depth extent at 10 mm;
     the same with 60 W and with a 30 W amplifier, with Q damping (Q/4, Q/2) and with a 22 K receiver.
     The panel searched the pulse length on a grid of ratio 1.43 (their results move in steps of
     about 19 %); here the grid has ratio 1.09 (53 lengths), the validation V keeps the panel's grid.
     The calculator assumes rectangular pulses and white noise.  With the finer grid its optimum sits at
     the shortest pulse it allows (3 Q / w0), where the tuned coil rounds the pulses most, so the pulse
     length is chosen here on the product of the calculator's SNR and the tank-shape factor of
     imaging/s10_tank_transient (matched transmitter, full Q on receive, off-resonance preamplifier
     noise), re-implemented below and checked against the panel's numbers.  "Derated" then means the
     remaining 0.80 (interference) x 0.98 (front-end loss) of the imaging memo, section 4.5.5;
  C  dipole moment, 0.5 mT distances, largest field on the skin plane, wall thickness for 400 mT,
     pull towards a steel table, torque in a scanner, keep-out distance of the maser module;
  D  head mass budget (component masses of the system memo, magnet from the cube count);
  E  forces for assembly and cube retention (chains of cubes along B0 pressed side by side).

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c1_baseline_head/run.py   (about 3 min, 2 threads)
Writes results.json and fig_cassettes.png next to this file.
"""
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import magpylib as magpy
from scipy import optimize
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(os.path.dirname(os.path.dirname(OUT)), "imaging")
sys.path.insert(0, IMG)
sys.path.insert(0, os.path.join(IMG, "s02b_purity"))
import sslib as ss       # noqa: E402  imaging panel calculator (read only)
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402
from run import slice_origin   # noqa: E402  (imaging/s02b_purity/run.py)

mm = 1e-3
MU0 = 4e-7 * math.pi
CUBE = 12.7 * mm
BR = 1.45                     # T, N52 typical (L in the imaging memo: 1.42 / 1.45 / 1.48)
CUBE_MASS_G = 15.37           # g, vendor value quoted in the system memo (L there)
DEPTHS = (5, 10, 15, 20)
DERATE = 0.7                  # imaging memo 4.5.5: 0.88 (rounded pulses) x 0.80 x 0.98; used for rectangular-pulse rows only
REST = 0.80 * 0.98            # interference left at 1.25 x thermal noise; 0.15 dB ahead of the first transistor
JOINT = 0.05 * mm             # design value of the insulating joint
STANDOFF = 7.0 * mm           # skin to magnet face with the gradient board in the stack
NY = 8
t0 = time.time()
res = {"script": "studies/design_basis/_chief/c1_baseline_head/run.py",
       "conventions": dict(cube_mm=12.7, br_T=BR, joint_mm=JOINT / mm, standoff_mm=STANDOFF / mm, ny=NY, derate=DERATE,
                           derate_after_tank_shape=REST,
                           snr="rows with tank_factor: calculator SNR x tank-shape factor, pulse length chosen on the product; "
                               "snr_rt_s_derated = snr_rt_s x 0.784.  Rows of rectangular pulses: snr_rt_s_derated = snr_rt_s x 0.7",
                           window="disc 15 mm x 2 mm of muscle on the axis", depths_mm=DEPTHS)}


def plate(nx, ny=NY, joint=JOINT, standoff=STANDOFF, br=BR):
    """nx cubes along B0 (x) by ny across (y), one deep, all polarised +x; top face at z = -standoff."""
    p = CUBE + joint
    parts = [magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(CUBE, CUBE, CUBE),
                                 position=((i - (nx - 1) / 2) * p, (j - (ny - 1) / 2) * p, -standoff - CUBE / 2))
             for i in range(nx) for j in range(ny)]
    return magpy.Collection(*parts), parts


def axis_field(col, depths=DEPTHS, h=0.05 * mm):
    z = np.array(depths, float) * mm
    f = lambda zz: np.linalg.norm(col.getB(np.stack([0 * zz, 0 * zz, zz], 1)), axis=1)
    b = f(z)
    g = (f(z + h) - f(z - h)) / (2 * h)
    return b, g


FLUID = dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)      # free fluid as defined in imaging/s05_capability


def train_decay_s(tissue, grad, te, b0, nz2, eta=1.3):
    if tissue == "free_fluid":
        t1, t2, d = FLUID["t1"], FLUID["t2"], FLUID["d"]
    else:
        t = ss.TISSUES[tissue]
        t1, t2, d = ss.tissue_t1(tissue, b0), t["t2"], t["d"]
    return 1.0 / ((1 - nz2) / t2 + nz2 / t1 + eta * (ss.GAMMA * grad * te) ** 2 * d / 12.0)


T180_FINE = np.geomspace(6e-6, 600e-6, 53)       # ratio 1.09; the panel's default grid has 14 lengths (ratio 1.43)

# ---------------------------------------------------------------------------------------------- tank-shaped pulses
# Model of imaging/s10_tank_transient: one slice on the coil axis, isochromats over the offset delta, asymptotic
# CPMG echo with the pulses integrated in small steps under the tank-shaped envelope, matched-filter SNR with
# the preamplifier noise rising off resonance as 1 + x^2/2, x = 2 Q df / f0.  Times in units of t180.
DELTA = np.linspace(-8.0, 8.0, 1601)
N_PHI = 48
DT_STEP = 0.01
T_COIL = 300.0


def envelope(t, t_p, tau):
    if tau <= 0:
        return ((t >= 0) & (t < t_p)).astype(float)
    rise = 1.0 - np.exp(-np.clip(t, 0, None) / tau)
    fall = (1.0 - math.exp(-t_p / tau)) * np.exp(-np.clip(t - t_p, 0, None) / tau)
    return np.where(t < t_p, rise, fall)


def pulse_quaternion(t_p, tau, axis):
    length = t_p + (14.0 * tau if tau > 0 else 0.0)
    n = int(math.ceil(length / DT_STEP))
    dt = length / n
    a = envelope((np.arange(n) + 0.5) * dt, t_p, tau)
    if tau > 0:
        a *= t_p / (a.sum() * dt)                    # pulse area exact despite the truncated tail
    q = np.zeros((DELTA.size, 4))
    q[:, 0] = 1.0
    d = DELTA * np.pi
    for ak in a:
        w1 = ak * np.pi
        om = np.sqrt(w1**2 + d**2) + 1e-300
        ax = np.zeros((DELTA.size, 3))
        ax[:, 0 if axis == "x" else 1] = w1 / om
        ax[:, 2] = d / om
        q = ss._q_mul(ss._q_axis(om * dt, ax), q)
    return q, length


def cycle(tau_tx):
    zax = np.zeros((DELTA.size, 3))
    zax[:, 2] = 1.0
    d = DELTA * np.pi
    q90, l90 = pulse_quaternion(0.5, tau_tx, "x")
    q180, l180 = pulse_quaternion(1.0, tau_tx, "y")
    m90 = ss._q_rot(q90, np.tile(np.array([0.0, 0.0, 1.0]), (DELTA.size, 1)))
    m90 = ss._q_rot(ss._q_axis(d * (tau_tx - (l90 - 0.5)), zax), m90)
    c1 = d * (-0.5 - tau_tx)
    c2 = d * (-0.5 + tau_tx - (l180 - 1.0))
    axes = np.zeros((N_PHI, DELTA.size, 3))
    for i, phi in enumerate((np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI):
        qc = ss._q_mul(ss._q_axis(phi + c2, zax), ss._q_mul(q180, ss._q_axis(phi + c1, zax)))
        u = qc[:, 1:]
        axes[i] = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    return m90, axes


def asymptote(cyc, eps):
    m90, axes = cyc
    ang = DELTA * np.pi * eps
    c, s = np.cos(ang), np.sin(ang)
    m_start = np.stack([c * m90[:, 0] - s * m90[:, 1], s * m90[:, 0] + c * m90[:, 1], m90[:, 2]], axis=1)
    acc = (axes * np.sum(axes * m_start[None], axis=2, keepdims=True)).mean(axis=0)
    return acc[:, 0] + 1j * acc[:, 1]


def snr2(m, t180, f0, q_rx, t_pre):
    x = 2.0 * q_rx * (DELTA / (2.0 * t180)) / f0
    return float(np.sum(np.abs(m) ** 2 / (T_COIL + t_pre * (1.0 + 0.5 * x**2))))


def fwhm(m):
    a = np.abs(m)
    above = np.nonzero(a >= 0.5 * a.max())[0]
    return float(DELTA[above[-1]] - DELTA[above[0]])


M_LIB, _ = ss.cpmg_asymptote(DELTA, np.ones_like(DELTA), 0.5, N_PHI)
M_RECT = asymptote(cycle(0.0), -1.0 / np.pi)
_CYC, _TANK = {}, {}


def tank_factor(f0, q, t180, t_pre, q_tx_over_q=0.5):
    """(relative SNR, relative slice width) of tank-shaped pulses against rectangular pulses and white noise.

    Transmit: loaded quality factor q_tx_over_q x Q (0.5 = power-matched source); receive: full Q.
    """
    key = (round(f0), round(q, 2), round(t180 * 1e10), round(t_pre, 1), q_tx_over_q)
    if key not in _TANK:
        tau_tx = round(2.0 * q_tx_over_q * q / (2 * math.pi * f0) / t180, 6)
        if tau_tx not in _CYC:
            _CYC[tau_tx] = cycle(tau_tx)
        ref = snr2(M_RECT, t180, f0, 0.0, t_pre)
        best = None
        for eps in np.linspace(-1.2, 1.2, 97) - 1.0 / np.pi:      # excitation delay re-calibrated, as on the instrument
            m = asymptote(_CYC[tau_tx], eps)
            val = snr2(m, t180, f0, q, t_pre)
            if best is None or val > best[0]:
                best = (val, m)
        _TANK[key] = (math.sqrt(best[0] / ref), fwhm(best[1]) / fwhm(M_LIB))
    return _TANK[key]


def operating_points(col, name, lim_kw, fine=True, tank=True):
    """One-frequency protocol optimum at the four depths with the 18 mm, 5-turn solid spiral.

    tank=True: the pulse length maximises (calculator SNR) x (tank-shape factor); tank=False: the calculator alone.
    """
    coil = st.spiral(st.UNIVERSAL_R_OUT)
    probe = ss.Probe(mg.b0_of(col), coil, name)
    rows = []
    for d in DEPTHS:
        lim = ss.Limits(**lim_kw)
        r = ss.sequence_optimum(probe, d * mm, "muscle", lim, t180_list=T180_FINE if fine else None, full_output=tank)
        k, wrel, snr_rect_opt, t180_rect_opt = 1.0, 1.0, r["snr_rt_s"], r["t180"]
        if tank:
            per_t = {}
            for row in r.pop("rows"):
                if row["t180"] not in per_t or row["snr_rt_s"] > per_t[row["t180"]]["snr_rt_s"]:
                    per_t[row["t180"]] = row
            best = None
            for t, row in per_t.items():
                if t < 0.999 * t180_rect_opt or t > 3.0 * t180_rect_opt:      # shorter pulses lose on both factors
                    continue
                kk, ww = tank_factor(r["f0"], r["Q"], t, lim.t_pre)
                if best is None or row["snr_rt_s"] * kk > best[0]:
                    best = (row["snr_rt_s"] * kk, row, kk, ww)
            r.update(best[1])
            k, wrel = best[2], best[3]
        w0 = 2 * math.pi * r["f0"]
        rc = coil.resistances(r["f0"])
        tm = train_decay_s("muscle", r["grad"], r["te"], r["b0"], r["nz2"])
        tf = train_decay_s("free_fluid", r["grad"], r["te"], r["b0"], r["nz2"])
        g_ = rc["R_total"] / (rc["R_total"] ** 2 + (w0 * rc["L"]) ** 2)          # two-capacitor match to 50 ohm (as imaging/s05)
        b_ = w0 * rc["L"] / (rc["R_total"] ** 2 + (w0 * rc["L"]) ** 2)
        x_ = -math.sqrt(max(g_ / 50.0 - g_ * g_, 0.0))
        snr = r["snr_rt_s"] * k
        der = REST if tank else DERATE
        rows.append(dict(depth_mm=d, b0_mT=r["b0"] * 1e3, grad_T_per_m=abs(r["grad"]), f0_MHz=r["f0"] / 1e6,
                         C_parallel_nF=(b_ + x_) / w0 * 1e9, C_series_pF=g_ / (-x_ * 50.0 * w0) * 1e12,
                         b1p_uT_per_A=r["b1p_per_a"] * 1e6, R_total_mohm=r["R_total"] * 1e3, Q=r["Q"],
                         L_uH=rc["L"] * 1e6, coil_bandwidth_kHz=r["f0"] / r["Q"] / 1e3,
                         t180_us=r["t180"] * 1e6, t_acq_us=r["t_acq"] * 1e6, te_us=r["te"] * 1e6, t_dead_us=r["t_dead"] * 1e6,
                         n_echo=r["n_echo"], tr_ms=r["tr"] * 1e3,
                         slice_fwhm_mm=r["slice_fwhm"] * wrel / mm, slice_fwhm_rectangular_pulses_mm=r["slice_fwhm"] / mm,
                         slice_bw_kHz=ss.GAMMA_BAR * abs(r["grad"]) * r["slice_fwhm"] * wrel / 1e3,
                         p_peak_W=r["p_peak"], i_peak_A=r["i_peak"], tank_voltage_V=r["i_peak"] * w0 * rc["L"],
                         p_avg_W=r["p_avg"], g_te_mT_s_per_m=abs(r["grad"]) * r["te"] * 1e3,
                         tank_factor=k if tank else None, snr_rt_s_rectangular_pulses=r["snr_rt_s"],
                         t180_rectangular_optimum_us=t180_rect_opt * 1e6, snr_rt_s_rectangular_optimum=snr_rect_opt,
                         snr_rt_s=snr, snr_rt_s_derated=snr * der,
                         t_snr20_s_derated=(20.0 / (snr * der)) ** 2,
                         train_decay_muscle_ms=tm * 1e3, train_decay_fluid_ms=tf * 1e3, fluid_over_muscle=tf / tm))
    return probe, rows


# ---------------------------------------------------------------------------------------------- V validation
V = []
# V1 field of touching cubes at 6.0 mm against the verifier's closed-form values (their v01) and s09
ref_b0 = {6: (98.08, 86.43, 74.84, 64.06), 8: (70.796, 65.165, 59.109, 52.997)}
ref_g = {6: (2.268, 2.355, 2.254, 2.046), 8: (1.056, 1.182, 1.228, 1.208)}
for nx in (6, 8):
    col, _ = plate(nx, joint=0.0, standoff=6.0 * mm)
    b, g = axis_field(col)
    V.append(dict(check=f"{nx}x8x1 touching cubes, face 6.0 mm: on-axis B0 (mT) against the verified table",
                  model=(b * 1e3).round(3).tolist(), reference=list(ref_b0[nx]),
                  max_rel_error=float(np.max(np.abs(b * 1e3 / np.array(ref_b0[nx]) - 1)))))
    V.append(dict(check=f"{nx}x8x1 touching cubes, face 6.0 mm: gradient (T/m) against the verified table",
                  model=np.abs(g).round(4).tolist(), reference=list(ref_g[nx]),
                  max_rel_error=float(np.max(np.abs(np.abs(g) / np.array(ref_g[nx]) - 1)))))
col6, parts6 = plate(6, joint=0.0, standoff=6.0 * mm)
mom6 = float(np.linalg.norm(mg.dipole_moment(col6)))
V.append(dict(check="6x8x1 dipole moment (A m2) against the verifier (113.45)", model=mom6, reference=113.45,
              max_rel_error=abs(mom6 / 113.45 - 1)))
# V2 one-frequency SNR per root second with the memo's settings (3 W average, 6.0 mm, touching cubes)
ref_snr = {6: (42.86, 14.97, 6.63, 2.07), 8: (42.60, 18.66, 8.41, 2.75)}
ref_ver = {6: {10: 14.87, 15: 6.61}, 8: {10: 18.42, 15: 8.37}}       # verifier's independent protocol search (v09)
for nx in (6, 8):
    col, _ = plate(nx, joint=0.0, standoff=6.0 * mm)
    _, rows = operating_points(col, f"V{nx}", dict(n_slices_max=1, eta_diff=1.3), fine=False, tank=False)
    s = [r["snr_rt_s"] for r in rows]
    V.append(dict(check=f"{nx}x8x1 one-frequency SNR per root second, memo settings, against the memo table (s09)",
                  model=np.round(s, 3).tolist(), reference=list(ref_snr[nx]),
                  max_rel_error=float(np.max(np.abs(np.array(s) / np.array(ref_snr[nx]) - 1)))))
    sv = [s[1], s[2]]
    rv = [ref_ver[nx][10], ref_ver[nx][15]]
    V.append(dict(check=f"{nx}x8x1 the same at 10 and 15 mm against the verifier's independent search (v09)",
                  model=np.round(sv, 3).tolist(), reference=rv,
                  max_rel_error=float(np.max(np.abs(np.array(sv) / np.array(rv) - 1)))))
# V3 tank-shape model: stepped rectangular pulses against the library, and the panel's s10 table (matched transmitter)
V.append(dict(check="tank-shape model, rectangular limit: echo energy against sslib.cpmg_asymptote", model=float(np.sum(np.abs(M_RECT) ** 2)),
              reference=float(np.sum(np.abs(M_LIB) ** 2)), max_rel_error=abs(float(np.sum(np.abs(M_RECT) ** 2) / np.sum(np.abs(M_LIB) ** 2)) - 1)))
s10 = [(4.1758e6, 100.1377, 12.1855e-6, 0.8249, 0.7547), (3.6798e6, 93.9809, 17.3656e-6, 0.8758, 0.8302),
       (3.1866e6, 87.3231, 17.3656e-6, 0.8646, 0.8113), (2.7276e6, 80.5419, 35.2681e-6, 0.9417, 0.9340)]
tk = [tank_factor(f, q, t, 75.0) for f, q, t, _, _ in s10]
V.append(dict(check="tank-shape factor (matched transmitter, full Q on receive, 75 K) at the four operating points of imaging/s10 (6x8x1 plate)",
              model=[round(a, 4) for a, _ in tk], reference=[x[3] for x in s10],
              max_rel_error=float(max(abs(a / x[3] - 1) for (a, _), x in zip(tk, s10)))))
V.append(dict(check="relative slice width of the same four cases against imaging/s10", model=[round(b, 4) for _, b in tk],
              reference=[x[4] for x in s10], max_rel_error=float(max(abs(b / x[4] - 1) for (_, b), x in zip(tk, s10)))))
res["V_validation"] = V
for v in V:
    print("V", v["check"][:86], "| max rel err %.2e" % v["max_rel_error"], flush=True)


# ---------------------------------------------------------------------------------------------- helpers for C and E
def contour_distance(col, centre, direction, level=0.5e-3):
    d = np.array(direction, float)
    g = lambda r: float(np.linalg.norm(col.getB((centre + r * d)[None, :])) - level)
    rr = np.geomspace(0.08, 3.0, 60)
    vals = [g(r) for r in rr]
    idx = [i for i in range(len(rr) - 1) if vals[i] > 0 >= vals[i + 1]]
    return float(optimize.brentq(g, rr[idx[-1]], rr[idx[-1] + 1]))


def max_on_plane(col, axis, coord, half_a, half_b, n=121):
    """Largest |B| on the plane (axis = coord) over a rectangle that covers the magnet outline plus 10 mm."""
    a = np.linspace(-half_a, half_a, n)
    b = np.linspace(-half_b, half_b, n)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    pts = np.zeros((aa.size, 3))
    others = [k for k in range(3) if k != axis]
    pts[:, axis] = coord
    pts[:, others[0]] = aa.ravel()
    pts[:, others[1]] = bb.ravel()
    return float(np.linalg.norm(col.getB(pts), axis=1).max())


def copy_of(c, shift=(0, 0, 0)):
    return magpy.magnet.Cuboid(polarization=c.polarization, dimension=c.dimension,
                               position=tuple(np.array(c.position) + np.array(shift)))


def force_on(sources, targets, meshing=(3, 3, 3)):
    f, t = magpy.getFT(sources, magpy.Collection(*[copy_of(c) for c in targets]), meshing=meshing)
    return np.asarray(f).reshape(-1, 3).sum(axis=0), np.asarray(t).reshape(-1, 3).sum(axis=0)


def image_force(parts, plane_axis, plane_pos):
    """Force on the magnet from a high-permeability half space whose surface is the plane axis = plane_pos."""
    imgs = []
    for c in parts:
        pos, pol = np.array(c.position, float), np.array(c.polarization, float)
        pos_i = pos.copy()
        pos_i[plane_axis] = 2 * plane_pos - pos[plane_axis]
        pol_i = -pol
        pol_i[plane_axis] = pol[plane_axis]
        imgs.append(magpy.magnet.Cuboid(polarization=tuple(pol_i), dimension=c.dimension, position=tuple(pos_i)))
    f, _ = force_on(imgs, parts)
    return f


def head_mass_g(nx):
    """Component list of the system memo (s4_partition) with the magnet, tray, joints and housing scaled to nx."""
    scale_area = nx / 6.0
    # housing of the system memo: 118 mm across the 101.6 mm width, 100 mm along B0 for 6 cubes, 38 mm deep;
    # only the dimension along B0 grows with the number of cubes along B0
    box = lambda L: 2 * (L * 118 + L * 38 + 118 * 38)
    scale_housing = box(100 + (nx - 6) * 12.75) / box(100)
    items = {"magnet": nx * NY * CUBE_MASS_G, "tray_and_lid_glass_filled_plastic": 64.0 * scale_area,
             "joint_film_and_glue": 6.0 * scale_area, "coil": 3.0, "former_cast_epoxy": 15.0, "screen_and_cover_insert": 6.0,
             "shield_and_gradient_board": 27.0, "front_end_board_with_can": 35.0, "housing_polycarbonate": 148.2 * scale_housing,
             "fasteners": 25.0, "strain_relief_wiring_sensors_reference_coil": 50.0, "tether_carried_0p4_m": 119.7}
    items["total"] = float(sum(items.values()))
    items["total_with_aluminium_tray_and_alumina_former"] = items["total"] + (115.8 - 64.0) * scale_area + (29.7 - 15.0)
    return items


# ---------------------------------------------------------------------------------------------- A to E per cassette
LIM_BASE = dict(n_slices_max=1, eta_diff=1.3, p_avg=1.0, p_peak=100.0, t_pre=75.0)
cass = {}
for nx in (6, 7, 8):
    key = f"{nx}x8x1"
    col, parts = plate(nx)
    c = {"cubes": nx * NY, "magnet_mass_kg": nx * NY * CUBE_MASS_G * 1e-3,
         "outline_mm": [nx * 12.75 - 0.05, NY * 12.75 - 0.05, 12.7]}
    # A fields
    b, g = axis_field(col)
    c["A_axis"] = dict(b0_mT=(b * 1e3).tolist(), grad_T_per_m=np.abs(g).tolist(), f0_MHz=(ss.GAMMA_BAR * b / 1e6).tolist(),
                       kHz_per_mm=(ss.GAMMA_BAR * np.abs(g) / 1e6).tolist())
    zz = np.arange(1, 26) * mm
    bz, _ = axis_field(col, depths=zz / mm)
    c["A_axis_profile"] = dict(z_mm=(zz / mm).tolist(), b0_mT=(bz * 1e3).tolist())
    sens = {}
    for label, kw in (("touching_cubes", dict(joint=0.0)), ("joint_0p10_mm", dict(joint=0.10 * mm)),
                      ("br_1p42_T", dict(br=1.42)), ("br_1p48_T", dict(br=1.48)), ("face_6p0_mm", dict(standoff=6.0 * mm))):
        bb, gg = axis_field(plate(nx, **kw)[0])
        sens[label] = dict(b0_mT=(bb * 1e3).tolist(), grad_T_per_m=np.abs(gg).tolist(),
                           b0_rel_change_at_10mm=float(bb[1] / b[1] - 1), grad_rel_change_at_10mm=float(abs(gg[1]) / abs(g[1]) - 1))
    c["A_sensitivity"] = sens
    # off-axis frequency offsets at 10 mm depth (depth warp, IMG-038)
    p0 = np.array([[0, 0, 10 * mm], [10 * mm, 0, 10 * mm], [0, 10 * mm, 10 * mm]])
    bo = np.linalg.norm(col.getB(p0), axis=1)
    c["A_offaxis_10mm_kHz"] = dict(x_10mm=float(ss.GAMMA_BAR * (bo[1] - bo[0]) / 1e3), y_10mm=float(ss.GAMMA_BAR * (bo[2] - bo[0]) / 1e3))
    # B operating points
    probe, rows = operating_points(col, key, LIM_BASE)
    c["B_one_frequency_passive"] = rows
    o = slice_origin(probe, 10 * mm, rows[1]["t180_us"] * 1e-6)
    c["B_slice_at_10mm"] = dict(fraction_within_pm1mm=o["purity_2mm"], z10_mm=o["z10_mm"], z90_mm=o["z90_mm"],
                                extent_10_90_mm=o["z90_mm"] - o["z10_mm"], r80_mm=o["r80_mm"])
    _, rows_j = operating_points(col, key, dict(LIM_BASE, t_pre=22.0))
    c["B_one_frequency_passive_jfet_22K_snr_rt_s"] = [r["snr_rt_s"] for r in rows_j]
    _, rows_c = operating_points(col, key, LIM_BASE, fine=False, tank=False)
    c["B_one_frequency_passive_panel_grid_snr_rt_s"] = [r["snr_rt_s"] for r in rows_c]
    _, rows_r = operating_points(col, key, LIM_BASE, tank=False)
    c["B_one_frequency_passive_rectangular_pulses"] = [dict(depth_mm=r["depth_mm"], t180_us=r["t180_us"], snr_rt_s=r["snr_rt_s"],
                                                            snr_rt_s_derated_0p7=r["snr_rt_s_derated"]) for r in rows_r]
    if nx == 8:
        P30 = 30.0 * 10 ** (-0.01)       # the one verified amplifier delivers 30 W; 0.1 dB allowed to the coil
        _, rows_p = operating_points(col, key, dict(LIM_BASE, p_peak=P30))
        c["B_one_frequency_passive_30W_amplifier"] = rows_p
        _, rows_p6 = operating_points(col, key, dict(LIM_BASE, p_peak=60.0))
        c["B_one_frequency_passive_60W_snr_rt_s"] = [r["snr_rt_s"] for r in rows_p6]
        for label, kw in (("Q_over_4_transient_10us", dict(k_damp=4.0, t_fix=10e-6)), ("Q_over_4_transient_30us", dict(k_damp=4.0, t_fix=30e-6)),
                          ("Q_over_2_transient_10us", dict(k_damp=2.0, t_fix=10e-6)),
                          ("Q_over_4_transient_10us_30W_amplifier", dict(k_damp=4.0, t_fix=10e-6, p_peak=P30))):
            _, rows_d = operating_points(col, key, dict(LIM_BASE, **kw))
            c[f"B_one_frequency_{label}"] = [dict(depth_mm=r["depth_mm"], snr_rt_s=r["snr_rt_s"], gain_over_passive=r["snr_rt_s"] / q["snr_rt_s"],
                                                  t180_us=r["t180_us"], tank_factor=r["tank_factor"], p_peak_W=r["p_peak_W"],
                                                  te_us=r["te_us"], g_te_mT_s_per_m=r["g_te_mT_s_per_m"], fluid_over_muscle=r["fluid_over_muscle"],
                                                  p_avg_W=r["p_avg_W"], slice_fwhm_mm=r["slice_fwhm_mm"]) for r, q in zip(rows_d, rows)]
    # C static field and safety
    centre = np.array([0, 0, -STANDOFF - CUBE / 2])
    mom = float(np.linalg.norm(mg.dipole_moment(col)))
    hx, hy = nx * 12.75 * mm / 2, NY * 12.75 * mm / 2
    C = {"dipole_moment_Am2": mom,
         "d_0p5mT_m": dict(along_b0=contour_distance(col, centre, (1, 0, 0)), across=contour_distance(col, centre, (0, 1, 0)),
                           normal=contour_distance(col, centre, (0, 0, 1))),
         "largest_B_on_skin_plane_mT": 1e3 * max_on_plane(col, 2, 0.0, hx + 10 * mm, hy + 10 * mm),
         "torque_in_1p5T_scanner_Nm": mom * 1.5}
    wall = {}
    for label, axis, face, ha, hb in (("pole_end", 0, hx, hy + 5 * mm, 12 * mm), ("back", 2, -STANDOFF - CUBE, hx + 5 * mm, hy + 5 * mm)):
        sgn = 1.0 if label == "pole_end" else -1.0
        if label == "pole_end":   # plane x = hx + t, rectangle in (y, z) around the magnet mid-plane
            fmax = lambda t: 1e3 * float(np.linalg.norm(col.getB(np.array(
                [[face + t, y, centre[2] + z] for y in np.linspace(-ha, ha, 81) for z in np.linspace(-hb, hb, 41)])), axis=1).max())
        else:                     # plane z = back face - t
            fmax = lambda t: 1e3 * max_on_plane(col, 2, face - t, ha, hb, n=101)
        wall[label] = dict(B_at_0p2_mm_mT=fmax(0.2 * mm), B_at_3_mm_mT=fmax(3 * mm),
                           wall_for_400_mT_mm=float(optimize.brentq(lambda t: fmax(t) - 400.0, 0.2 * mm, 30 * mm) / mm))
    C["housing_wall"] = wall
    C["pull_to_steel_face_down_N"] = {f"{gap} mm from the magnet face": float(image_force(parts, 2, -STANDOFF + gap * mm)[2])
                                      for gap in (7.0, 30.0, 35.0, 40.0)}
    C["pull_to_steel_pole_end_N"] = {f"{gap} mm from the pole face": float(image_force(parts, 0, hx - 0.025 * mm + gap * mm)[0])
                                     for gap in (5.0, 30.0, 35.0)}
    swing = lambda d, s=1.0: 4e-7 * mom / d**3 / s
    C["maser_module_distance_m_for_2p3uT_swing"] = {f"shield_factor_{s}": float((4e-7 * mom / (s * 2.3e-6)) ** (1 / 3)) for s in (1.0, 4.1, 6.2)}
    C["swing_uT_on_head_reversal"] = {"at_2.0_m_factor_4.1": swing(2.0, 4.1) * 1e6, "at_3.0_m_no_can": swing(3.0) * 1e6,
                                      "at_3.2_m_no_can": swing(3.2) * 1e6}
    c["C_static_field"] = C
    # D mass
    c["D_head_mass_g"] = head_mass_g(nx)
    # E assembly: chains of nx cubes along x, NY chains side by side
    chains = [[parts[i * NY + j] for i in range(nx)] for j in range(NY)]
    fl = [force_on([o_ for k, o_ in enumerate(parts) if k != i], [cb], meshing=(4, 4, 4)) for i, cb in enumerate(parts)]
    fa = np.array([f for f, t in fl])
    ta = np.array([t for f, t in fl])
    chain_f = np.array([force_on([cb for jj in range(NY) if jj != j for cb in chains[jj]], chains[j])[0] for j in range(NY)])
    ins = dict(push=0.0, lateral=0.0, torque=0.0)
    placed = []
    for j in (3, 4, 2, 5, 1, 6, 0, 7):
        if placed:
            src = [cb for jj in placed for cb in chains[jj]]
            for hgt in (40, 30, 20, 15, 12, 9, 6, 4, 2, 1, 0.0):
                f_, t_ = force_on(src, [copy_of(cb, (0, 0, -hgt * mm)) for cb in chains[j]])
                ins["push"] = max(ins["push"], float(-f_[2]))
                ins["lateral"] = max(ins["lateral"], float(np.hypot(f_[0], f_[1])))
                ins["torque"] = max(ins["torque"], float(np.linalg.norm(t_)))
        placed.append(j)
    end_pull = abs(force_on(chains[0][:nx - 1], [copy_of(chains[0][nx - 1], (0.05 * mm, 0, 0))], meshing=(4, 4, 4))[0][0])
    c["E_assembly"] = dict(largest_force_on_a_cube_N=float(np.linalg.norm(fa, axis=1).max()), largest_torque_on_a_cube_Nm=float(np.linalg.norm(ta, axis=1).max()),
                           sideways_force_on_each_chain_N=chain_f[:, 1].tolist(), largest_chain_force_N=float(np.linalg.norm(chain_f, axis=1).max()),
                           chain_insertion_centre_outwards=ins, pull_to_take_end_cube_off_a_chain_N=float(end_pull))
    cass[key] = c
    r10 = rows[1]
    print(f"{key}: B0 {np.round(b * 1e3, 2)} mT  G {np.round(np.abs(g), 3)} T/m  f0 {np.round(ss.GAMMA_BAR * b / 1e6, 3)} MHz | "
          f"SNR/rt-s {[round(r['snr_rt_s'], 2) for r in rows]} | G.TE {[round(r['g_te_mT_s_per_m'], 2) for r in rows]} | "
          f"fluid/muscle {[round(r['fluid_over_muscle'], 2) for r in rows]} | slice {[round(r['slice_fwhm_mm'], 2) for r in rows]} mm | "
          f"extent {c['B_slice_at_10mm']['extent_10_90_mm']:.2f} mm | head {c['D_head_mass_g']['total']:.0f} g | m {mom:.1f} A m2 | "
          f"t={time.time() - t0:.0f}s", flush=True)
res["cassettes"] = cass
# time for a depth profile of the selected cassette (8 along): SNR 20 at each station, log-linear interpolation in depth
ts = np.log([r["t_snr20_s_derated"] for r in cass["8x8x1"]["B_one_frequency_passive"]])
stations = np.arange(4, 19, 2)
t_st = np.exp(np.interp(stations, DEPTHS, ts, left=None, right=None))
t_st[0] = math.exp(ts[0] + (ts[1] - ts[0]) / 5.0 * (4 - 5))                       # extrapolate to 4 mm
res["profile_time_8x8x1_passive_75K"] = dict(stations_mm=stations.tolist(), t_snr20_s=t_st.tolist(),
                                             total_to_12mm_s=float(t_st[stations <= 12].sum()), total_to_16mm_s=float(t_st[stations <= 16].sum()),
                                             total_to_18mm_s=float(t_st.sum()), note="E: interpolation between the four computed depths")
# the 6x8x1 assembly forces reproduce the system memo (108 N, 83.8 N, 25.6 N for touching cubes at 6.0 mm)?
e6 = cass["6x8x1"]["E_assembly"]
res["V_validation"].append(dict(check="6x8x1 assembly forces (largest cube force, outer-chain sideways force, chain push) against the system memo "
                                      "(108 / 83.8 / 25.6 N for touching cubes); here with 0.05 mm joints",
                                model=[e6["largest_force_on_a_cube_N"], max(abs(v) for v in e6["sideways_force_on_each_chain_N"]),
                                       e6["chain_insertion_centre_outwards"]["push"]], reference=[108.0, 83.8, 25.6],
                                max_rel_error=float(max(abs(e6["largest_force_on_a_cube_N"] / 108.0 - 1),
                                                        abs(max(abs(v) for v in e6["sideways_force_on_each_chain_N"]) / 83.8 - 1),
                                                        abs(e6["chain_insertion_centre_outwards"]["push"] / 25.6 - 1)))))
print("V", res["V_validation"][-1]["check"][:60], res["V_validation"][-1]["model"], flush=True)

# ---------------------------------------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for key, c in cass.items():
    ax[0].plot(c["A_axis_profile"]["z_mm"], np.array(c["A_axis_profile"]["b0_mT"]) * ss.GAMMA_BAR / 1e9, label=key)
    ax[1].semilogy(DEPTHS, [r["snr_rt_s_derated"] for r in c["B_one_frequency_passive"]], "o-", label=key)
    ax[2].plot(DEPTHS, [r["fluid_over_muscle"] for r in c["B_one_frequency_passive"]], "o-", label=key)
ax[0].axhspan(3.5, 4.0, color="0.85", label="80 m amateur band")
ax[0].set(xlabel="depth from the skin (mm)", ylabel="Larmor frequency (MHz)", title="frequency selects depth")
ax[1].set(xlabel="depth (mm)", ylabel="SNR per root second, derated 0.784", title="passive ring-down, coil-rounded pulses")
ax[2].axhline(2.0, color="k", lw=0.8, ls="--")
ax[2].set(xlabel="depth (mm)", ylabel="train decay time, fluid / muscle", title="contrast (needs 2 or more)")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_cassettes.png"), dpi=130)

res["runtime_s"] = time.time() - t0
ss.dump_json(os.path.join(OUT, "results.json"), res)
print("done in %.0f s" % res["runtime_s"])
