"""c1 - chief-engineer check: the imaging head as it will be built (re-issue DB-2026-12-29-R1).

Inputs: studies/design_basis/_chief/inputs.py (stack, coil, limits, mass list), copied into results.json.
The script recomputes, for the three cassettes that fit the same frame (6, 7 or 8 cubes along B0, 8 across):

  V  validation of every solver used here, against closed forms, the panel's tables that the first verifiers
     confirmed, and the independent numbers of the second verification (VBS signal, VBB safety, VBD document);
  A  on-axis field, gradient and Larmor frequency of the as-designed stack; joint and remanence sensitivity;
  B  one-frequency CPMG operating point per depth (passive ring-down, 100 W peak, 99 % of the 1.0 W average
     limit so that the excitation pulse is inside it, 75 K preamplifier): SNR per root second, echo spacing, slice, tank, duty, acquisition window, receiver
     estimates, SAR per watt, receive resonance and what its offset costs; the same with 60 W, with the 30 W
     amplifier, with Q damping, with a 22 K receiver;
  C  dipole moment, 0.5 mT and 3 mT distances, largest field on the skin plane, housing walls for 400 mT at
     the typical and at the highest remanence, pull towards steel, torque in a scanner, maser-module distance;
  D  head mass budget, and the masses of the 7- and 6-along cassettes in the same frame;
  E  forces for assembly and cube retention, in closed form;
  G  the gradient board: efficiency of each coil on its own copper layer, resistance, fault power, and the largest
     switched field on the skin plane (dB/dt of REQ-SAF-010).

What changed against the first issue (c1 of DB-2026-12-29, kept in ../first_issue/c1_results.json):
  * coil losses, inductance and B1 follow the eddy-current network of VBS (s1): the panel's first-order
    formulas are calibrated on it term by term (proximity and curvature, 35 um foil, inductance, B1 with the
    real current distribution).  The network was solved for the wire centre 1.2 mm behind the skin and the
    foil 4.5 mm behind it; the re-issued stack moves coil and foil together by 0.13 mm, which leaves the
    conductor losses unchanged and moves B1 (filaments) and the tissue loss, both computed here;
  * the reported train decay times use the diffusion factor and mixing weight of the explicit trains of VBS (s5);
  * forces come from the closed form of Akoun and Yonnet instead of a coarse mesh; walls are computed from
    the cube faces on a fine grid, edges included, and for the highest remanence of the N52 band;
  * head masses: one mass list for the frame of the first build, cubes exchanged for end spacers.
The SNR chain itself (calculator of the imaging panel, pulse length chosen on the product with the tank-shape
factor, derating 0.784) is unchanged: VBS reproduced it like for like within 1.5 %, and section V repeats that
comparison for the corrected coil.

Changed after the review of the re-issue: the small formulas of section B and G (receive resonance, SAR per
watt, body current, receiver noise, acquisition window, gradient r.m.s. current) are functions, and section V
calls the same functions with the inputs of the verifiers; the rows that only reproduce the data the coil model
was calibrated on are kept apart (V_calibration_reproduced) and are not counted as validation; the switched
field of the gradient coils is computed for the re-issued layers; the average RF power with the excitation
pulse is reported next to the calculator's, which counts the refocusing pulses, and a protocol plans 99 % of the
limit in force, so that the average with the excitation pulse stays inside the limit.

Run:    .venv/Scripts/python.exe studies/design_basis/_chief/c1_baseline_head/run.py            (about 4 min, 2 threads)
Quick:  .venv/Scripts/python.exe studies/design_basis/_chief/c1_baseline_head/run.py --quick    (under a minute; 8-along
        cassette only, coarse pulse grid; writes to the system temporary folder, never over results.json)
Writes results.json and fig_cassettes.png next to this file.  Deterministic: no random numbers are used.
"""
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import scipy
import magpylib as magpy
from scipy import optimize
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
CHIEF = os.path.dirname(OUT)
STUDIES = os.path.dirname(CHIEF)
IMG = os.path.join(STUDIES, "imaging")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


IN = _load("inputs", os.path.join(CHIEF, "inputs.py"))
cl = _load("c1lib", os.path.join(OUT, "c1lib.py"))
sys.path.insert(0, IMG)
sys.path.insert(0, os.path.join(IMG, "s02b_purity"))
import sslib as ss       # noqa: E402  imaging panel calculator (read only)
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402
from run import slice_origin   # noqa: E402  (imaging/s02b_purity/run.py)

QUICK = "--quick" in sys.argv
mm = 1e-3
MU0 = 4e-7 * math.pi
KB = 1.380649e-23
CUBE = IN.CUBE_EDGE_M
BR = IN.REMANENCE_T
CUBE_MASS_G = IN.CUBE_MASS_KG * 1e3
DEPTHS = tuple(int(round(d / mm)) for d in IN.DEPTHS_M)
DERATE = IN.DERATING_RECTANGULAR_PULSES      # used for rectangular-pulse rows only
REST = IN.DERATING
JOINT = IN.JOINT_M
STANDOFF = IN.FACE_TO_SKIN_M
NY = IN.CUBES_ACROSS
PITCH = CUBE + JOINT
t0 = time.time()
S1_PATH = os.path.join(STUDIES, "_verify_basis_signal", "s1_coil", "results.json")
res = {"script": "studies/design_basis/_chief/c1_baseline_head/run.py", "basis_id": IN.BASIS_ID, "quick": QUICK, "seed": None,
       "versions": dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, magpylib=magpy.__version__),
       "inputs": IN.as_record(),
       "input_files": {"studies/design_basis/_verify_basis_signal/s1_coil/results.json": hashlib.sha256(open(S1_PATH, "rb").read().replace(b"\r\n", b"\n")).hexdigest()},
       "conventions": dict(cube_mm=CUBE / mm, br_T=BR, joint_mm=JOINT / mm, standoff_mm=STANDOFF / mm, ny=NY, derate=DERATE,
                           derate_after_tank_shape=REST,
                           snr="rows with tank_factor: calculator SNR x tank-shape factor, pulse length chosen on the product; "
                               "snr_rt_s_derated = snr_rt_s x 0.784.  Rows of rectangular pulses: snr_rt_s_derated = snr_rt_s x 0.7",
                           window="disc 15 mm x 2 mm of muscle on the axis", depths_mm=DEPTHS)}


def plate(nx, ny=NY, joint=JOINT, standoff=STANDOFF, br=BR, joint_across=None):
    """nx cubes along B0 (x) by ny across (y), one deep, all polarised +x; top face at z = -standoff."""
    px = CUBE + joint
    py = CUBE + (joint if joint_across is None else joint_across)
    parts = [magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(CUBE, CUBE, CUBE),
                                 position=((i - (nx - 1) / 2) * px, (j - (ny - 1) / 2) * py, -standoff - CUBE / 2))
             for i in range(nx) for j in range(ny)]
    return magpy.Collection(*parts), parts


def axis_field(col, depths=DEPTHS, h=0.05 * mm):
    z = np.array(depths, float) * mm
    f = lambda zz: np.linalg.norm(col.getB(np.stack([0 * zz, 0 * zz, zz], 1)), axis=1)
    b = f(z)
    g = (f(z + h) - f(z - h)) / (2 * h)
    return b, g


FLUID = dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)      # free fluid as defined in imaging/s05_capability


def train_decay_s(tissue, grad, te, b0, eta=None, nz2=IN.TRAIN_MIXING_WEIGHT):
    """Decay time of the echo train: mixing of 1/T2 and 1/T1 plus diffusion in the static gradient.

    Diffusion factor over the train and mixing weight are those of the explicit trains of VBS (s5), see V.
    """
    if tissue == "free_fluid":
        t1, t2, d = FLUID["t1"], FLUID["t2"], FLUID["d"]
        eta = IN.TRAIN_DIFFUSION_FACTOR_FLUID if eta is None else eta
    else:
        t = ss.TISSUES[tissue]
        t1, t2, d = ss.tissue_t1(tissue, b0), t["t2"], t["d"]
        eta = IN.TRAIN_DIFFUSION_FACTOR_MUSCLE if eta is None else eta
    return 1.0 / ((1 - nz2) / t2 + nz2 / t1 + eta * (ss.GAMMA * grad * te) ** 2 * d / 12.0)


T180_FINE = np.geomspace(6e-6, 600e-6, 14 if QUICK else 53)       # ratio 1.09; the panel's default grid has 14 lengths (ratio 1.43)

# ---------------------------------------------------------------------------------------------- the coil
# The panel's calculator models the winding with first-order proximity formulas over a perfect image and the foil
# as thick copper.  VBS (s1) solved the five turns over the real 35 um foil as an eddy-current network at the
# twelve station frequencies of the three cassettes.  The calibration below carries its results into the
# calculator: one factor per loss term and for the inductance, interpolated in frequency, and one factor for B1
# on the axis, interpolated in the distance from the wire plane.
_S1 = json.load(open(S1_PATH))
_REF = ss.spiral_coil(IN.COIL_RADIUS_INNER_M, IN.COIL_RADIUS_OUTER_M, IN.COIL_TURNS, -IN.FIRST_ISSUE_WIRE_CENTRE_M,
                      ("solid", IN.COIL_WIRE_DIAMETER_M), -IN.FIRST_ISSUE_FOIL_FRONT_M, name="first-issue stack, panel model")
_cal = []
for _key in ("coil_8x8x1_stations", "coil_7x8x1_stations_foil_35um", "coil_6x8x1_stations_foil_35um"):
    _rows = _S1[_key]["foil_35um"] if _key == "coil_8x8x1_stations" else _S1[_key]
    for _r in _rows:
        _f = _r["f_MHz"] * 1e6
        _sk, _px = _REF.r_conductor(_f)
        _cal.append((_f, _r["R_proximity_and_curvature_mohm"] * 1e-3 / _px, _r["R_foil_mohm"] * 1e-3 / _REF.r_shield(_f),
                     _r["L_uH"] * 1e-6 / _REF.inductance(), _r["R_skin_isolated_wire_mohm"] * 1e-3 / _sk))
_cal.sort()
CAL_F = np.array([c[0] for c in _cal])
CAL_PROX = np.array([c[1] for c in _cal])
CAL_FOIL = np.array([c[2] for c in _cal])
CAL_L = np.array([c[3] for c in _cal])
_zax = np.array([[0.0, 0.0, d * mm] for d in DEPTHS])
_b1_fil = _REF.b1(_zax)[:, 2]
_b1_net = np.array([_S1["coil_8x8x1_stations"]["foil_35um"][i]["b1_axis_uT_per_A"][i] * 1e-6 for i in range(4)])
CAL_ZREL = np.array([d * mm + IN.FIRST_ISSUE_WIRE_CENTRE_M for d in DEPTHS])
CAL_B1 = _b1_net / _b1_fil
res["coil_calibration"] = dict(
    source="eddy-current network of VBS, studies/design_basis/_verify_basis_signal/s1_coil/results.json (wire centre 1.2 mm, foil 5.7 mm behind the skin)",
    f_MHz=(CAL_F / 1e6).tolist(), proximity_and_curvature_over_first_order=CAL_PROX.tolist(), foil_35um_over_thick_copper_integral=CAL_FOIL.tolist(),
    inductance_over_filament_formula=CAL_L.tolist(), skin_term_network_over_bessel=[c[4] for c in _cal],
    b1_axis_distance_from_wire_plane_mm=(CAL_ZREL / mm).tolist(), b1_real_current_over_filaments=CAL_B1.tolist())


class CorrectedCoil(ss.Coil):
    """The panel's coil with the losses, inductance and B1 of the eddy-current network (see above)."""

    def b1(self, xyz):
        xyz = np.asarray(xyz, float)
        k = np.interp(xyz[:, 2] - self.turns[0][2], CAL_ZREL, CAL_B1)
        return super().b1(xyz) * k[:, None]

    def inductance(self):
        return super().inductance() * float(np.mean(CAL_L))

    def resistances(self, f, sigma_body=IN.TISSUE_CONDUCTIVITY_S_PER_M, z_skin=0.0, q_cap=2000.0, r_lead=0.010):
        r_skin, r_prox = self.r_conductor(f)
        r_prox *= float(np.interp(f, CAL_F, CAL_PROX))
        r_sh = self.r_shield(f) * float(np.interp(f, CAL_F, CAL_FOIL))
        w = 2 * np.pi * f
        r_body = sigma_body * w * w * self.body_integral(z_skin)
        ind = super().inductance() * float(np.interp(f, CAL_F, CAL_L))
        r_circ = w * ind / q_cap + r_lead
        r_tot = r_skin + r_prox + r_sh + r_circ + r_body
        return dict(f=f, R_skin=r_skin, R_prox=r_prox, R_shield=r_sh, R_circ=r_circ, R_body=r_body, R_total=r_tot,
                    L=ind, Q=w * ind / r_tot, Q_unloaded=w * ind / (r_tot - r_body))


def make_coil(wire_centre=IN.WIRE_CENTRE_M, foil_front=IN.FOIL_FRONT_M, name="re-issued stack"):
    radii = np.linspace(IN.COIL_RADIUS_INNER_M, IN.COIL_RADIUS_OUTER_M, IN.COIL_TURNS)
    return CorrectedCoil([(0.0, 0.0, -wire_centre, float(r), 1.0) for r in radii], ("solid", IN.COIL_WIRE_DIAMETER_M), -foil_front, name)


# ---------------------------------------------------------------------------------------------- tank-shaped pulses
# Model of imaging/s10_tank_transient: one slice on the coil axis, isochromats over the offset delta, asymptotic
# CPMG echo with the pulses integrated in small steps under the tank-shaped envelope, matched-filter SNR with
# the preamplifier noise rising off resonance as 1 + x^2/2, x = 2 Q df / f0.  Times in units of t180.
DELTA = np.linspace(-8.0, 8.0, 1601)
N_PHI = 48
DT_STEP = 0.01
T_COIL = IN.COIL_NOISE_TEMPERATURE_MODEL_K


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


# ---------------------------------------------------------------------------------------------- small formulas
# Each of these is used for the numbers of sections B and G and is called in section V with the inputs of a
# verifier, so that a slip in the line that produces a number of the basis fails the validation.
def l_match(r_total, x_l, w0, r_source=50.0):
    """(C across the coil, C in series) that match the lossy coil to r_source at w0 (as imaging/s05)."""
    g_ = r_total / (r_total ** 2 + x_l ** 2)
    b_ = x_l / (r_total ** 2 + x_l ** 2)
    x_ = -math.sqrt(max(g_ / r_source - g_ * g_, 0.0))
    return (b_ + x_) / w0, g_ / (-x_ * r_source * w0)


def tank_input_impedance(r_total, ind, c_par, c_ser, f):
    """Impedance at the feed of the matched tank: the series capacitor, then the capacitor across the lossy coil."""
    w = 2 * math.pi * f
    return 1.0 / (1j * w * c_ser) + 1.0 / (1j * w * c_par + 1.0 / (r_total + 1j * w * ind))


def receive_resonance_offset_hz(ind, c_par, c_ser, f0):
    """Resonance of the tank against f0 in the two receive states (Hz; positive is above f0)."""
    return dict(transmit_branch_open=1.0 / (2 * math.pi * math.sqrt(ind * c_par)) - f0,
                series_capacitor_grounded=1.0 / (2 * math.pi * math.sqrt(ind * (c_par + c_ser))) - f0)


def detuned_receive_snr_factor(offset_hz, f0, q, t_pre):
    """SNR on resonance over SNR with the receive resonance offset_hz away, noise law of the panel:
    T_coil + T_pre (1 + x^2 / 2), x = 2 Q df / f0 (the signal and the coil noise pass the same tank)."""
    x = 2.0 * q * offset_hz / f0
    return math.sqrt((T_COIL + t_pre) / (T_COIL + t_pre * (1.0 + 0.5 * x * x)))


def sar_10g_per_watt(w0, a10, r_total):
    """Local 10 g SAR per watt of average power into coil and tank (W/kg per W)."""
    return IN.TISSUE_CONDUCTIVITY_S_PER_M * w0 ** 2 * a10 / (IN.TISSUE_DENSITY_KG_PER_M3 * r_total)


def body_current_rms_a(w0, c_effective, tank_voltage_peak):
    """Capacitive current into the body in a pulse without screen (A r.m.s.)."""
    return w0 * c_effective * tank_voltage_peak / math.sqrt(2.0)


def receiver_noise_k(r_tank, devices, with_losses=True):
    """Noise temperature of `devices` input transistors in parallel on the tank resistance, with the loss ahead
    of them and the later stages (K)."""
    t_dev = IN.PREAMP_VOLTAGE_NOISE_V_PER_RTHZ ** 2 / (4 * KB * r_tank) / devices
    if not with_losses:
        return t_dev
    return t_dev + T_COIL * (10 ** (IN.FRONT_END_LOSS_DB / 10.0) - 1.0) + IN.LATER_STAGES_K


def acquisition_after_midpoint_s(t_acq, q, w0):
    """Latest opening of the window after the midpoint between two bursts: half the window plus one ring time 2Q/w0."""
    return 0.5 * t_acq + 2.0 * q / w0


def gradient_rms_current_a(i_operating, pulse, rise, repetition):
    """R.m.s. current of one trapezoid (flat top `pulse`, two ramps `rise`) per repetition."""
    return i_operating * math.sqrt((pulse + 2.0 * rise / 3.0) / repetition)


def largest_switched_field_per_ampere(kind, z_layer, gkw, half=(45e-3, 40e-3)):
    """Largest |B| per ampere of a gradient coil on the skin plane z = 0 (T/A): 0.5 mm grid, refined to 0.05 mm."""
    p0, p1 = cl.gradient_coil(kind, -z_layer, **gkw)
    lo, hi, best = (-half[0], -half[1]), half, 0.0
    for step in (0.5e-3, 0.05e-3):
        xs = np.arange(lo[0], hi[0] + step / 2, step)
        ys = np.arange(lo[1], hi[1] + step / 2, step)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
        mag = np.concatenate([np.linalg.norm(cl.segment_field(pts[i:i + 4000], p0, p1), axis=1) for i in range(0, len(pts), 4000)])
        k = int(np.argmax(mag))
        best = max(best, float(mag[k]))
        lo, hi = (pts[k, 0] - 1.5e-3, pts[k, 1] - 1.5e-3), (pts[k, 0] + 1.5e-3, pts[k, 1] + 1.5e-3)
    return best


def operating_points(col, name, lim_kw, fine=True, tank=True, coil=None):
    """One-frequency protocol optimum at the four depths with the 18 mm, 5-turn solid spiral.

    tank=True: the pulse length maximises (calculator SNR) x (tank-shape factor); tank=False: the calculator alone.
    coil=None: the corrected coil in the re-issued stack.
    """
    coil = COIL if coil is None else coil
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
        tm = train_decay_s("muscle", r["grad"], r["te"], r["b0"])
        tf = train_decay_s("free_fluid", r["grad"], r["te"], r["b0"])
        c_par, c_ser = l_match(rc["R_total"], w0 * rc["L"], w0)                    # two-capacitor match to 50 ohm
        snr = r["snr_rt_s"] * k
        der = REST if tank else DERATE
        shortest = 3.0 * r["Q"] / w0
        # receiver estimates of the basis (REQ-RCV-002, -006), evaluated on this coil
        r_tank = r["Q"] * w0 * rc["L"]
        bw_one = 0.509 * r["f0"] * math.sqrt(4 * KB * T_COIL * rc["R_total"]) / IN.PREAMP_VOLTAGE_NOISE_V_PER_RTHZ
        offs = receive_resonance_offset_hz(rc["L"], c_par, c_ser, r["f0"])
        z_in = tank_input_impedance(rc["R_total"], rc["L"], c_par, c_ser, r["f0"])
        a10 = coil.sar_10g_factor()[0]
        tank_v = r["i_peak"] * w0 * rc["L"]
        c_scale = IN.CAPACITANCE_TOTAL_AT_1P33_MM_F / IN.CAPACITANCE_TOTAL_AT_1P20_MM_F if abs(coil.turns[0][2] + IN.WIRE_CENTRE_M) < 1e-9 else 1.0
        rows.append(dict(depth_mm=d, b0_mT=r["b0"] * 1e3, grad_T_per_m=abs(r["grad"]), f0_MHz=r["f0"] / 1e6,
                         C_parallel_nF=c_par * 1e9, C_series_pF=c_ser * 1e12, C_series_each_balanced_pF=2 * c_ser * 1e12,
                         b1p_uT_per_A=r["b1p_per_a"] * 1e6, R_total_mohm=r["R_total"] * 1e3, Q=r["Q"],
                         L_uH=rc["L"] * 1e6, coil_bandwidth_kHz=r["f0"] / r["Q"] / 1e3,
                         R_terms_mohm=dict(skin=rc["R_skin"] * 1e3, proximity_and_curvature=rc["R_prox"] * 1e3, foil=rc["R_shield"] * 1e3,
                                           capacitors_and_joints=rc["R_circ"] * 1e3, tissue=rc["R_body"] * 1e3),
                         t180_us=r["t180"] * 1e6, t_acq_us=r["t_acq"] * 1e6, te_us=r["te"] * 1e6, t_dead_us=r["t_dead"] * 1e6,
                         n_echo=r["n_echo"], tr_ms=r["tr"] * 1e3,
                         shortest_allowed_pulse_us=shortest * 1e6, t180_over_shortest_allowed=r["t180"] / shortest,
                         acquisition_after_midpoint_us=acquisition_after_midpoint_s(r["t_acq"], r["Q"], w0) * 1e6,
                         duty_fraction=(r["n_echo"] + 0.5) * r["t180"] / r["tr"],
                         slice_fwhm_mm=r["slice_fwhm"] * wrel / mm, slice_fwhm_rectangular_pulses_mm=r["slice_fwhm"] / mm,
                         slice_bw_kHz=ss.GAMMA_BAR * abs(r["grad"]) * r["slice_fwhm"] * wrel / 1e3,
                         p_peak_W=r["p_peak"], i_peak_A=r["i_peak"], tank_voltage_V=tank_v,
                         p_avg_W=r["p_avg"], p_avg_with_excitation_W=r["p_avg"] * (r["n_echo"] + 0.5) / r["n_echo"],
                         g_te_mT_s_per_m=abs(r["grad"]) * r["te"] * 1e3,
                         tank_factor=k if tank else None, snr_rt_s_rectangular_pulses=r["snr_rt_s"],
                         t180_rectangular_optimum_us=t180_rect_opt * 1e6, snr_rt_s_rectangular_optimum=snr_rect_opt,
                         snr_rt_s=snr, snr_rt_s_derated=snr * der,
                         t_snr20_s_derated=(20.0 / (snr * der)) ** 2,
                         train_decay_muscle_ms=tm * 1e3, train_decay_fluid_ms=tf * 1e3, fluid_over_muscle=tf / tm,
                         depth_shift_per_K_mm=abs(IN.REMANENCE_TEMPERATURE_COEFFICIENT_PER_K) * r["b0"] / abs(r["grad"]) / mm,
                         larmor_shift_per_K_kHz=IN.REMANENCE_TEMPERATURE_COEFFICIENT_PER_K * r["f0"] / 1e3,
                         receive_resonance_offset_kHz={k_: v_ / 1e3 for k_, v_ in offs.items()},
                         tank_input_impedance_at_f0_ohm=[z_in.real, z_in.imag],
                         receive_snr_factor=dict(
                             series_capacitor_grounded=detuned_receive_snr_factor(offs["series_capacitor_grounded"], r["f0"], r["Q"], lim.t_pre),
                             at_the_receive_tolerance=detuned_receive_snr_factor(IN.RF_TANK_RECEIVE_RESONANCE_TOLERANCE_HZ, r["f0"], r["Q"], lim.t_pre),
                             transmit_branch_open=detuned_receive_snr_factor(offs["transmit_branch_open"], r["f0"], r["Q"], lim.t_pre)),
                         tank_resistance_ohm=r_tank, receiver_one_device_K=receiver_noise_k(r_tank, 1, with_losses=False),
                         receiver_two_devices_with_losses_K=receiver_noise_k(r_tank, IN.PREAMP_DEVICES_PARALLEL),
                         receiver_one_device_with_losses_K=receiver_noise_k(r_tank, 1),
                         snr_bandwidth_one_device_kHz=bw_one / 1e3, snr_bandwidth_two_devices_kHz=bw_one * math.sqrt(2.0) / 1e3,
                         sar_10g_W_per_kg_per_W=sar_10g_per_watt(w0, a10, rc["R_total"]),
                         body_current_unscreened_single_ended_mA=body_current_rms_a(w0, IN.CAPACITANCE_EFFECTIVE_SINGLE_ENDED_F * c_scale, tank_v) * 1e3,
                         body_current_unscreened_balanced_mA=body_current_rms_a(w0, IN.CAPACITANCE_EFFECTIVE_BALANCED_F * c_scale, tank_v) * 1e3,
                         p_peak_at_rated_tank_voltage_W=0.5 * (IN.RF_TANK_VOLTAGE_RATING_V / (w0 * rc["L"])) ** 2 * rc["R_total"],
                         p_peak_at_rated_coil_current_W=0.5 * IN.RF_COIL_CURRENT_MAX_A ** 2 * rc["R_total"],
                         Q_with_switched_bank=w0 * rc["L"] / (rc["R_total"] + IN.BANK_ADDED_RESISTANCE_OHM)))
    return probe, rows


def brief(rows, *keys):
    return [dict(depth_mm=r["depth_mm"], **{k: r[k] for k in keys}) for r in rows]


# ---------------------------------------------------------------------------------------------- V validation
V = []
V_CAL = []          # the model returns the data it was calibrated on, or two forms of one formula agree: no validation


def val(check, model, reference, tol, source, calibration=False):
    model_l = np.atleast_1d(np.asarray(model, float))
    ref_l = np.atleast_1d(np.asarray(reference, float))
    err = float(np.max(np.abs(model_l / ref_l - 1)))
    (V_CAL if calibration else V).append(dict(check=check, model=model_l.round(6).tolist(), reference=ref_l.tolist(), max_rel_error=err, tolerance=tol, passed=bool(err <= tol), source=source))
    print("%s %-4s %.2e (tol %.1e) %s" % ("C" if calibration else "V", "ok" if err <= tol else "FAIL", err, tol, check[:110]), flush=True)


# V1 field of touching cubes at 6.0 mm against the verifier's closed-form values (their v01) and s09
ref_b0 = {6: (98.08, 86.43, 74.84, 64.06), 8: (70.796, 65.165, 59.109, 52.997)}
ref_g = {6: (2.268, 2.355, 2.254, 2.046), 8: (1.056, 1.182, 1.228, 1.208)}
for nx in (6, 8):
    col, _ = plate(nx, joint=0.0, standoff=6.0 * mm)
    b, g = axis_field(col)
    val(f"{nx}x8x1 touching cubes, face 6.0 mm: on-axis B0 (mT) against the verified table", b * 1e3, ref_b0[nx], 1e-4, "VI v01, IMG s09")
    val(f"{nx}x8x1 touching cubes, face 6.0 mm: gradient (T/m) against the verified table", np.abs(g), ref_g[nx], 1e-3, "VI v01, IMG s09")
col6, parts6 = plate(6, joint=0.0, standoff=6.0 * mm)
val("6x8x1 dipole moment (A m2) against the first verifier", float(np.linalg.norm(mg.dipole_moment(col6))), 113.45, 1e-4, "VI")
# as-designed plate against the closed form of VBS and VBB (charged rectangles), five digits printed
col8, parts8 = plate(8)
b8, g8 = axis_field(col8)
val("8x8x1 as designed: on-axis B0 (mT) against the second verification", b8 * 1e3, (68.969280954, 63.332015739, 57.337597615, 51.341887560), 1e-8, "VBB b07, VBS s8")
val("8x8x1 as designed: gradient (T/m) against the second verification", np.abs(g8), (1.0613166996, 1.1769532446, 1.2090518330, 1.1808685222), 1e-6, "VBB b07")
if not QUICK:
    # V2 one-frequency SNR per root second with the memo's settings (3 W average, 6.0 mm, touching cubes, panel coil model)
    ref_snr = {6: (42.86, 14.97, 6.63, 2.07), 8: (42.60, 18.66, 8.41, 2.75)}
    ref_ver = {6: {10: 14.87, 15: 6.61}, 8: {10: 18.42, 15: 8.37}}       # verifier's independent protocol search (v09)
    for nx in (6, 8):
        col, _ = plate(nx, joint=0.0, standoff=6.0 * mm)
        _, rows = operating_points(col, f"V{nx}", dict(n_slices_max=1, eta_diff=1.3), fine=False, tank=False, coil=st.spiral(st.UNIVERSAL_R_OUT))
        s = [r["snr_rt_s"] for r in rows]
        val(f"{nx}x8x1 one-frequency SNR per root second, memo settings and panel coil, against the memo table (s09)", s, ref_snr[nx], 3e-3, "IMG s09")
        val(f"{nx}x8x1 the same at 10 and 15 mm against the first verifier's independent search (v09)", [s[1], s[2]], [ref_ver[nx][10], ref_ver[nx][15]], 1.5e-2, "VI v09")
# V3 tank-shape model: stepped rectangular pulses against the library, and the panel's s10 table (matched transmitter)
val("tank-shape model, rectangular limit: echo energy against sslib.cpmg_asymptote", float(np.sum(np.abs(M_RECT) ** 2)), float(np.sum(np.abs(M_LIB) ** 2)), 1e-3, "closed limit")
s10 = [(4.1758e6, 100.1377, 12.1855e-6, 0.8249, 0.7547), (3.6798e6, 93.9809, 17.3656e-6, 0.8758, 0.8302),
       (3.1866e6, 87.3231, 17.3656e-6, 0.8646, 0.8113), (2.7276e6, 80.5419, 35.2681e-6, 0.9417, 0.9340)]
tk = [tank_factor(f, q, t, 75.0) for f, q, t, _, _ in s10]
val("tank-shape factor (matched transmitter, full Q on receive, 75 K) at the four operating points of imaging/s10 (6x8x1 plate)", [a for a, _ in tk], [x[3] for x in s10], 1e-3, "IMG s10")
val("relative slice width of the same four cases against imaging/s10", [b for _, b in tk], [x[4] for x in s10], 1e-3, "IMG s10")
ref_tank = (0.8266, 0.8185, 0.8267, 0.9037)       # VBS s3 A: own time-domain simulation of the same four first-issue operating points
c1_first = json.load(open(os.path.join(CHIEF, "first_issue", "c1_results.json")))["cassettes"]
fi = c1_first["8x8x1"]["B_one_frequency_passive"]
val("tank-shape factor at the four operating points of the first issue against the independent simulation of the second verification",
    [tank_factor(r["f0_MHz"] * 1e6, r["Q"], r["t180_us"] * 1e-6, 75.0)[0] for r in fi], ref_tank, 2e-3, "VBS s3 A")
# V4 the corrected coil: at the stack the network was solved for it must return the network's totals
coil_fi = make_coil(IN.FIRST_ISSUE_WIRE_CENTRE_M, IN.FIRST_ISSUE_FOIL_FRONT_M, "first-issue stack")
s1_tot, s1_q, own_tot, own_q = [], [], [], []
for key in ("coil_8x8x1_stations", "coil_7x8x1_stations_foil_35um", "coil_6x8x1_stations_foil_35um"):
    for r_ in (_S1[key]["foil_35um"] if key == "coil_8x8x1_stations" else _S1[key]):
        rc = coil_fi.resistances(r_["f_MHz"] * 1e6)
        s1_tot.append(r_["R_total_mohm"])
        s1_q.append(r_["Q"])
        own_tot.append(rc["R_total"] * 1e3)
        own_q.append(rc["Q"])
val("calibration reproduced: corrected coil at the first-issue stack, total resistance at the twelve station frequencies, against the eddy-current network it is calibrated on", own_tot, s1_tot, 1e-3, "VBS s1", calibration=True)
val("calibration reproduced: the same, Q", own_q, s1_q, 1e-3, "VBS s1", calibration=True)
val("calibration reproduced: the same, B1 on the axis at 5 / 10 / 15 / 20 mm (uT/A)", coil_fi.b1(_zax)[:, 2] * 1e6, (107.599, 61.426, 33.541, 18.844), 1e-4, "VBS s1", calibration=True)
val("one formula on both sides: skin term, Bessel solution of the calculator against the network at the twelve frequencies", [c[4] for c in _cal], np.ones(len(_cal)), 1e-3, "VBS s1", calibration=True)
net_ratio = [a["R_foil_mohm"] / b["R_foil_mohm"] for a, b in zip(_S1["coil_8x8x1_stations"]["foil_35um"], _S1["coil_8x8x1_stations"]["thick_copper"])]
val("35 um foil over thick copper: the network's ratio against the plane-wave closed form (sinh 2x + sin 2x) / (cosh 2x - cos 2x)",
    net_ratio, [cl.foil_factor(IN.FOIL_THICKNESS_M, r_["f_MHz"] * 1e6, ss.RHO_CU) for r_ in _S1["coil_8x8x1_stations"]["foil_35um"]], 1e-2, "closed form")
COIL = make_coil()
val("re-issued stack (wire centre 1.33 mm, foil 5.83 mm): change of the filament B1 on the axis against the safety verifier (relative change)",
    ss.Coil.b1(COIL, _zax)[:, 2] / ss.Coil.b1(coil_fi, _zax)[:, 2] - 1, np.array((-1.1824260225, -1.5401439785, -1.5331445583, -1.4335265217)) * 1e-2, 1e-3, "VBB b07")
res["b1_change_by_the_stack_correction"] = (COIL.b1(_zax)[:, 2] / coil_fi.b1(_zax)[:, 2] - 1).tolist()
res["coil_first_issue_stack_corrected"] = [dict(f_MHz=r_["f0_MHz"], **{k: v for k, v in coil_fi.resistances(r_["f0_MHz"] * 1e6).items() if k != "f"}) for r_ in fi]
# V5 the SNR chain with the corrected coil at the first-issue stack against the independent chain of VBS (its coil, Monte
# Carlo Bloch trains in the 3D window).  Like for like: the SNR expression of this script at the protocol of VBS
# (pulse, acquisition window, echo spacing, echo count, repetition time), so that only the model form differs.
P_AVG_PLAN = IN.RF_AVERAGE_POWER_PLANNING_FRACTION * IN.RF_AVERAGE_POWER_W          # the calculator counts the refocusing pulses only
LIM_BASE = dict(n_slices_max=1, eta_diff=IN.DIFFUSION_FACTOR_SNR, p_avg=P_AVG_PLAN, p_peak=IN.RF_PEAK_POWER_W, t_pre=IN.PREAMP_NOISE_BUDGET_K)
if not QUICK:
    VBS3 = (dict(t180=13.313894e-6, t_acq=19.620475e-6, n=158, tr=0.418577, snr=38.6832681158), dict(t180=13.313894e-6, t_acq=19.620475e-6, n=150, tr=0.404674, snr=16.6793360333),
            dict(t180=17.365597e-6, t_acq=25.591406e-6, n=137, tr=0.388646, snr=6.9187229908), dict(t180=29.543296e-6, t_acq=43.537489e-6, n=120, tr=0.371929, snr=2.6581462988))
    probe_v5 = ss.Probe(mg.b0_of(col8), coil_fi, "V5")
    like, te_like = [], []
    for d, rf in zip(DEPTHS, VBS3):
        r = ss.sequence_optimum(probe_v5, d * mm, "muscle", ss.Limits(**LIM_BASE), t180_list=T180_FINE, full_output=True)
        x = next(row for row in r["rows"] if abs(row["t180"] / rf["t180"] - 1) < 1e-4 and abs(row["t_acq"] / rf["t_acq"] - 1) < 1e-3)
        q = math.exp(-2 * x["te"] * x["r2eff"])
        rec = 1 - math.exp(-(rf["tr"] - rf["n"] * x["te"]) / r["t1"])
        like.append(x["snr_echo"] * math.sqrt(q * (1 - q ** rf["n"]) / (1 - q)) * rec / math.sqrt(rf["tr"]) * tank_factor(r["f0"], r["Q"], x["t180"], IN.PREAMP_NOISE_BUDGET_K)[0])
        te_like.append(x["te"] * 1e6)
    val("SNR per root second, corrected coil at the first-issue stack, like for like at the protocol of the second verification, against its independent chain (Monte Carlo Bloch trains in the 3D window)",
        like, [rf["snr"] for rf in VBS3], 3e-2, "VBS s4 III")
    val("the same: echo spacing that follows from pulse, dead time and window (us)", te_like, (390.428183, 402.320716, 426.381528, 472.309747), 1e-4, "VBS s4 III")
    _, rows_v5 = operating_points(col8, "V5", LIM_BASE, coil=coil_fi)
    res["V5_own_protocol_optimum_at_the_first_issue_stack"] = dict(
        rows=brief(rows_v5, "snr_rt_s", "t180_us", "te_us", "n_echo", "tr_ms", "p_peak_W", "p_avg_W", "Q", "R_total_mohm", "b1p_uT_per_A"),
        like_for_like_snr_rt_s=like, second_verification_snr_rt_s=[rf["snr"] for rf in VBS3],
        own_optimum_over_second_verification=[r_["snr_rt_s"] / rf["snr"] for r_, rf in zip(rows_v5, VBS3)],
        note="information: the calculator searches the repetition time on a coarse grid (recovery 1.26 or 1.8 T1), the second verification takes 1.5 T1, which is 0.7 % better at 5 mm")
# V6 train decay with the diffusion factors and mixing weight of the explicit trains, on the protocols of the first issue
ref_decay = {"8x8x1": dict(muscle=(39.5, 38.4, 37.4, 36.5), fluid=(149.0, 124.0, 113.0, 101.0), ratio=(3.77, 3.23, 3.01, 2.76)),
             "7x8x1": dict(ratio=(2.67, 2.31, 2.13, 2.08)), "6x8x1": dict(ratio=(1.87, 1.65, 1.64, 1.57))}
for key, ref in ref_decay.items():
    rows_fi = c1_first[key]["B_one_frequency_passive"]
    tm = [train_decay_s("muscle", r["grad_T_per_m"], r["te_us"] * 1e-6, r["b0_mT"] * 1e-3) * 1e3 for r in rows_fi]
    tf = [train_decay_s("free_fluid", r["grad_T_per_m"], r["te_us"] * 1e-6, r["b0_mT"] * 1e-3) * 1e3 for r in rows_fi]
    if "muscle" in ref:
        val(f"{key} train decay time of muscle (ms), protocols of the first issue, against explicit trains", tm, ref["muscle"], 1.5e-2, "VBS s5")
        val(f"{key} train decay time of free fluid (ms), the same", tf, ref["fluid"], 4e-2, "VBS s5")
    val(f"{key} ratio fluid over muscle, the same", np.array(tf) / np.array(tm), ref["ratio"], 5e-2, "VBS s5")
# V7 closed-form forces
a_, m_ = CUBE, BR * CUBE**3 / MU0
val("cuboid force, dipole limit head to tail at 0.3 m", cl.cuboid_force([0, 0, 0], [a_] * 3, BR, [0.3, 0, 0], [a_] * 3, BR)[0], -3 * MU0 * m_ * m_ / (2 * math.pi * 0.3**4), 1e-5, "closed form")
val("cuboid force, dipole limit side by side at 0.3 m", cl.cuboid_force([0, 0, 0], [a_] * 3, BR, [0, 0.3, 0], [a_] * 3, BR)[1], 3 * MU0 * m_ * m_ / (4 * math.pi * 0.3**4), 1e-5, "closed form")
cub = lambda pos: magpy.magnet.Cuboid(polarization=(BR, 0, 0), dimension=(a_, a_, a_), position=pos)
for pos in ((a_ + 1 * mm, 0, 0), (3 * mm, a_ + 2 * mm, 1 * mm)):
    fm, _ = magpy.getFT(cub((0, 0, 0)), cub(pos), meshing=(12, 12, 12))
    fc = cl.cuboid_force([0, 0, 0], [a_] * 3, BR, list(pos), [a_] * 3, BR)
    k = int(np.argmax(np.abs(fc)))
    val(f"cuboid force against magpylib getFT with 12 cells per edge, offset {tuple(round(p / mm, 2) for p in pos)} mm", fc[k], np.asarray(fm).ravel()[k], 1e-3, "independent method")
# V9 gradient coils and segment field
p0_, p1_ = np.array([[-50.0, 0, 0]]), np.array([[50.0, 0, 0]])
val("field of a long straight wire at 10 mm", cl.segment_field([[0, 0.01, 0]], p0_, p1_)[0, 2], MU0 / (2 * math.pi * 0.01), 1e-6, "closed form")
gkw = dict(turns=IN.GRAD_TURNS, pitch=IN.GRAD_PITCH_M, gx_section=IN.GRAD_GX_SECTION_M, gy_section=IN.GRAD_GY_SECTION_M)
dz_ = np.array(IN.DEPTHS_M)
val("Gx efficiency with the coil in the plane 6.4 mm behind the skin (mT/m/A) against the safety verifier", cl.gradient_efficiency("Gx", -6.4 * mm, dz_, **gkw) * 1e3, (9.22, 5.19, 2.61, 1.20), 5e-3, "VBB b06")
val("Gy efficiency, the same", cl.gradient_efficiency("Gy", -6.4 * mm, dz_, **gkw) * 1e3, (16.23, 7.95, 4.19, 2.32), 5e-3, "VBB b06")
r_gx = IN.COPPER_RESISTIVITY_OHM_M * cl.track_length("Gx", **gkw) / (IN.GRAD_TRACK_M[0] * IN.GRAD_TRACK_M[1])
r_gy = IN.COPPER_RESISTIVITY_OHM_M * cl.track_length("Gy", **gkw) / (IN.GRAD_TRACK_M[0] * IN.GRAD_TRACK_M[1])
val("resistance of the Gx and Gy coils at 20 C (ohm) against the safety verifier", [r_gx, r_gy], (0.980, 1.384), 1e-3, "VBB b06")
val("largest switched field on the skin plane with both coils in the plane 6.4 mm behind the skin (mT/A, Gx / Gy) against the safety verifier",
    [largest_switched_field_per_ampere(k_, 6.4 * mm, gkw) * 1e3 for k_ in ("Gx", "Gy")], (0.2669, 0.3223), 2e-3, "VBB b06")
val("r.m.s. current of one gradient pulse per repetition, 8 A, 300 us flat, 30 us ramps, repetition 474 ms (A) against the hand value 8 x sqrt(320e-6 / 0.474)",
    gradient_rms_current_a(8.0, 300e-6, 30e-6, 0.474), 0.20786, 1e-4, "closed form")
val("opening of the acquisition window after the midpoint, window 19.62 us, Q 77.86 at 2.9365 MHz (us) against the hand value 9.810 + 8.440",
    acquisition_after_midpoint_s(19.62e-6, 77.86, 2 * math.pi * 2.9365e6) * 1e6, 18.250, 2e-4, "closed form")
res["V_validation"] = V


# ---------------------------------------------------------------------------------------------- helpers for C and E
def contour_distance(col, centre, direction, level=0.5e-3):
    d = np.array(direction, float)
    g = lambda r: float(np.linalg.norm(col.getB((centre + r * d)[None, :])) - level)
    rr = np.geomspace(0.08, 3.0, 60)
    vals = [g(r) for r in rr]
    idx = [i for i in range(len(rr) - 1) if vals[i] > 0 >= vals[i + 1]]
    return float(optimize.brentq(g, rr[idx[-1]], rr[idx[-1] + 1]))


def max_on_plane(col, axis, coord, lo, hi, step, refine=()):
    """Largest |B| on the plane (axis = coord) over the rectangle lo..hi of the two other coordinates.

    The rectangle is searched with `step`; each entry of `refine` then searches a window of +-4 of the previous
    steps around the maximum with that finer step (the window stays inside the rectangle).
    """
    others = [k for k in range(3) if k != axis]
    best = None
    for st_ in (step,) + tuple(refine):
        a = np.arange(lo[0], hi[0] + st_ / 2, st_)
        b = np.arange(lo[1], hi[1] + st_ / 2, st_)
        aa, bb = np.meshgrid(a, b, indexing="ij")
        pts = np.zeros((aa.size, 3))
        pts[:, axis] = coord
        pts[:, others[0]] = aa.ravel()
        pts[:, others[1]] = bb.ravel()
        mag = np.linalg.norm(col.getB(pts), axis=1)
        k = int(np.argmax(mag))
        best = float(mag[k]) if best is None else max(best, float(mag[k]))
        pa, pb = pts[k, others[0]], pts[k, others[1]]
        lo = (max(lo[0], pa - 4 * st_), max(lo[1], pb - 4 * st_))
        hi = (min(hi[0], pa + 4 * st_), min(hi[1], pb + 4 * st_))
    return best


def cuboids_of(parts):
    pos = np.array([c.position for c in parts], float)
    dim = np.array([c.dimension for c in parts], float)
    pol = np.array([c.polarization[0] for c in parts], float)
    return pos, dim, pol


def image_pull(parts, plane_axis, plane_pos):
    """Force on the magnet from a high-permeability half space whose surface is the plane axis = plane_pos.

    Image of a cube polarised along x: mirrored position; the polarisation keeps its normal component and reverses
    its tangential ones, so it stays along x with the sign +1 for a plane normal to x and -1 otherwise.
    """
    pos, dim, pol = cuboids_of(parts)
    ipos = pos.copy()
    ipos[:, plane_axis] = 2 * plane_pos - pos[:, plane_axis]
    ipol = pol if plane_axis == 0 else -pol
    return cl.force_between(ipos, dim, ipol, pos, dim, pol)


def head_mass_g(nx, spacer=None):
    """Mass list of the re-issue (inputs.py) for the frame of the first build; nx < 8: cubes exchanged for end spacers."""
    items = {"magnet": nx * NY * CUBE_MASS_G}
    for name, grams, _ in IN.HEAD_MASS_ITEMS_G:
        items[name] = grams
    items["tether carried by the hand, 0.4 m"] = IN.TETHER_MASS_PER_LENGTH_KG_PER_M * IN.TETHER_CARRIED_M * 1e3
    if nx < IN.CUBES_ALONG:
        items["end spacers"] = (IN.CUBES_ALONG - nx) * spacer
    items["total"] = float(sum(items.values()))
    return items


# ---------------------------------------------------------------------------------------------- A to E per cassette
cass = {}
for nx in ((8,) if QUICK else (6, 7, 8)):
    key = f"{nx}x8x1"
    col, parts = plate(nx)
    c = {"cubes": nx * NY, "magnet_mass_kg": nx * NY * CUBE_MASS_G * 1e-3,
         "outline_mm": [(nx * PITCH - JOINT) / mm, (NY * PITCH - JOINT) / mm, CUBE / mm]}
    # A fields
    b, g = axis_field(col)
    c["A_axis"] = dict(b0_mT=(b * 1e3).tolist(), grad_T_per_m=np.abs(g).tolist(), f0_MHz=(ss.GAMMA_BAR * b / 1e6).tolist(),
                       kHz_per_mm=(ss.GAMMA_BAR * np.abs(g) / 1e6).tolist())
    zz = np.arange(1, 26) * mm
    bz, gz = axis_field(col, depths=zz / mm)
    c["A_axis_profile"] = dict(z_mm=(zz / mm).tolist(), b0_mT=(bz * 1e3).tolist())
    zf = np.linspace(5, 20, 301)
    bf, gf = axis_field(col, depths=zf)
    c["A_gradient_5_to_20mm"] = dict(min_T_per_m=float(np.abs(gf).min()), max_T_per_m=float(np.abs(gf).max()), depth_of_max_mm=float(zf[int(np.argmax(np.abs(gf)))]),
                                     min_kHz_per_mm=float(ss.GAMMA_BAR * np.abs(gf).min() / 1e6), max_kHz_per_mm=float(ss.GAMMA_BAR * np.abs(gf).max() / 1e6))
    sens = {}
    for label, kw in (("touching_cubes", dict(joint=0.0)), ("joint_0p10_mm", dict(joint=0.10 * mm)),
                      ("joint_along_b0_0p10_mm", dict(joint=0.10 * mm, joint_across=JOINT)), ("joint_between_chains_0p15_mm", dict(joint=JOINT, joint_across=0.15 * mm)),
                      ("joint_between_chains_0p25_mm", dict(joint=JOINT, joint_across=0.25 * mm)),
                      ("br_1p42_T", dict(br=1.42)), ("br_1p48_T", dict(br=1.48)), ("face_6p0_mm", dict(standoff=6.0 * mm)), ("face_8p0_mm", dict(standoff=8.0 * mm))):
        bb, gg = axis_field(plate(nx, **kw)[0])
        sens[label] = dict(b0_mT=(bb * 1e3).tolist(), grad_T_per_m=np.abs(gg).tolist(),
                           b0_rel_change=(bb / b - 1).tolist(), grad_rel_change=(np.abs(gg) / np.abs(g) - 1).tolist(),
                           b0_rel_change_at_10mm=float(bb[1] / b[1] - 1), grad_rel_change_at_10mm=float(abs(gg[1]) / abs(g[1]) - 1))
    c["A_sensitivity"] = sens
    # off-axis frequency offsets at 10 mm depth (depth warp, IMG-038)
    p0 = np.array([[0, 0, 10 * mm], [10 * mm, 0, 10 * mm], [0, 10 * mm, 10 * mm]])
    bo = np.linalg.norm(col.getB(p0), axis=1)
    c["A_offaxis_10mm_kHz"] = dict(x_10mm=float(ss.GAMMA_BAR * (bo[1] - bo[0]) / 1e3), y_10mm=float(ss.GAMMA_BAR * (bo[2] - bo[0]) / 1e3))
    c["A_offaxis_warp_at_10mm_mm"] = dict(x_10mm=float((bo[1] - bo[0]) / abs(g[1]) / mm), y_10mm=float((bo[2] - bo[0]) / abs(g[1]) / mm))
    c["A_depth_of_2p5_MHz_mm"] = float(np.interp(-2.5, -ss.GAMMA_BAR * bz / 1e6, zz / mm))
    # B operating points
    probe, rows = operating_points(col, key, LIM_BASE)
    c["B_one_frequency_passive"] = rows
    o = slice_origin(probe, 10 * mm, rows[1]["t180_us"] * 1e-6)
    c["B_slice_at_10mm"] = dict(fraction_within_pm1mm=o["purity_2mm"], z10_mm=o["z10_mm"], z90_mm=o["z90_mm"],
                                extent_10_90_mm=o["z90_mm"] - o["z10_mm"], r80_mm=o["r80_mm"])
    if not QUICK:
        _, rows_j = operating_points(col, key, dict(LIM_BASE, t_pre=22.0))
        c["B_one_frequency_passive_jfet_22K_snr_rt_s"] = [r["snr_rt_s"] for r in rows_j]
        _, rows_c = operating_points(col, key, LIM_BASE, fine=False, tank=False)
        c["B_one_frequency_passive_panel_grid_snr_rt_s"] = [r["snr_rt_s"] for r in rows_c]
        _, rows_r = operating_points(col, key, LIM_BASE, tank=False)
        c["B_one_frequency_passive_rectangular_pulses"] = [dict(depth_mm=r["depth_mm"], t180_us=r["t180_us"], snr_rt_s=r["snr_rt_s"],
                                                                snr_rt_s_derated_0p7=r["snr_rt_s_derated"]) for r in rows_r]
    if nx == 8 and not QUICK:
        P30 = IN.RF_PEAK_POWER_BRING_UP_W * 10 ** (-IN.RF_BRING_UP_LOSS_TO_COIL_DB / 10.0)       # the one verified amplifier delivers 30 W; 0.1 dB allowed to the coil
        _, rows_p = operating_points(col, key, dict(LIM_BASE, p_peak=P30))
        c["B_one_frequency_passive_30W_amplifier"] = rows_p
        _, rows_p6 = operating_points(col, key, dict(LIM_BASE, p_peak=60.0))
        c["B_one_frequency_passive_60W_snr_rt_s"] = [r["snr_rt_s"] for r in rows_p6]
        _, rows_ls = operating_points(col, key, dict(LIM_BASE, p_avg=IN.RF_AVERAGE_POWER_PLANNING_FRACTION * IN.RF_AVERAGE_POWER_LONG_SESSION_W))
        c["B_one_frequency_passive_long_session_power"] = brief(rows_ls, "snr_rt_s", "snr_rt_s_derated", "t180_us", "te_us", "n_echo", "tr_ms", "p_avg_W", "p_avg_with_excitation_W", "t_snr20_s_derated")
        for label, kw in (("Q_over_4_transient_10us", dict(k_damp=4.0, t_fix=10e-6)), ("Q_over_4_transient_30us", dict(k_damp=4.0, t_fix=30e-6)),
                          ("Q_over_2_transient_10us", dict(k_damp=2.0, t_fix=10e-6)),
                          ("Q_over_4_transient_10us_30W_amplifier", dict(k_damp=4.0, t_fix=10e-6, p_peak=P30))):
            _, rows_d = operating_points(col, key, dict(LIM_BASE, **kw))
            c[f"B_one_frequency_{label}"] = [dict(depth_mm=r["depth_mm"], snr_rt_s=r["snr_rt_s"], gain_over_passive=r["snr_rt_s"] / q["snr_rt_s"],
                                                  t180_us=r["t180_us"], tank_factor=r["tank_factor"], p_peak_W=r["p_peak_W"],
                                                  te_us=r["te_us"], t_dead_us=r["t_dead_us"], g_te_mT_s_per_m=r["g_te_mT_s_per_m"], fluid_over_muscle=r["fluid_over_muscle"],
                                                  p_avg_W=r["p_avg_W"], slice_fwhm_mm=r["slice_fwhm_mm"], duty_fraction=r["duty_fraction"]) for r, q in zip(rows_d, rows)]
        # information for REQ-RFC-011 and REQ-SEQ-010: what a planning share that also holds a tolerance of the power trip would cost
        p_alt = IN.RF_AVERAGE_POWER_PLANNING_FRACTION_WITH_TRIP_TOLERANCE * IN.RF_AVERAGE_POWER_W
        _, rows_a = operating_points(col, key, dict(LIM_BASE, p_avg=p_alt))
        _, rows_ad = operating_points(col, key, dict(LIM_BASE, p_avg=p_alt, k_damp=4.0, t_fix=10e-6))
        c["B_planning_share_with_trip_tolerance"] = dict(
            share=IN.RF_AVERAGE_POWER_PLANNING_FRACTION_WITH_TRIP_TOLERANCE,
            passive=brief(rows_a, "snr_rt_s", "tr_ms", "p_avg_W", "p_avg_with_excitation_W", "t_snr20_s_derated"),
            passive_snr_over_this_issue=[a_["snr_rt_s"] / q_["snr_rt_s"] for a_, q_ in zip(rows_a, rows)],
            damping_Q_over_4_transient_10us_gain_over_passive=[d_["snr_rt_s"] / a_["snr_rt_s"] for d_, a_ in zip(rows_ad, rows_a)],
            damping_Q_over_4_transient_10us_p_avg_W=[d_["p_avg_W"] for d_ in rows_ad])
        # the same head with the stack of the first issue (wire centre 1.2 mm, foil 5.7 mm): what the stack correction alone costs
        _, rows_s = operating_points(col, key, LIM_BASE, coil=coil_fi)
        c["B_one_frequency_passive_corrected_coil_first_issue_stack"] = brief(rows_s, "snr_rt_s", "snr_rt_s_derated", "b1p_uT_per_A", "R_total_mohm", "Q", "t180_us", "te_us", "p_peak_W", "p_avg_W")
    # C static field and safety
    centre = np.array([0, 0, -STANDOFF - CUBE / 2])
    mom = float(np.linalg.norm(mg.dipole_moment(col)))
    hx, hy = (nx * PITCH - JOINT) / 2, (NY * PITCH - JOINT) / 2          # cube faces, not the pitch envelope
    C = {"dipole_moment_Am2": mom,
         "d_0p5mT_m": dict(along_b0=contour_distance(col, centre, (1, 0, 0)), across=contour_distance(col, centre, (0, 1, 0)),
                           normal=contour_distance(col, centre, (0, 0, 1))),
         "d_3mT_m": dict(along_b0=contour_distance(col, centre, (1, 0, 0), 3e-3), across=contour_distance(col, centre, (0, 1, 0), 3e-3),
                         normal=contour_distance(col, centre, (0, 0, 1), 3e-3)),
         "largest_B_on_skin_plane_mT": 1e3 * max_on_plane(col, 2, 0.0, (0.0, 0.0), (hx + 10 * mm, hy + 10 * mm), 0.5 * mm, (0.1 * mm,)),
         "torque_in_1p5T_scanner_Nm": mom * 1.5}
    if nx == 8:
        # housing walls: largest field on the planes at the distance t from the cube faces, edges of the plate included
        # (one quadrant by symmetry).  The field is proportional to the remanence, so one geometry serves both.
        z_back, z_mid = -STANDOFF - CUBE, -STANDOFF - CUBE / 2
        fine = (0.1 * mm, 0.02 * mm)
        f_pole = lambda t, step=0.5 * mm: 1e3 * max_on_plane(col, 0, hx + t, (0.0, z_back - 8 * mm), (hy + 8 * mm, 0.0), step, fine)
        f_back = lambda t, step=0.5 * mm: 1e3 * max_on_plane(col, 2, z_back - t, (0.0, 0.0), (hx + 8 * mm, hy + 8 * mm), step, fine)
        f_side = lambda t, step=0.5 * mm: 1e3 * max_on_plane(col, 1, hy + t, (0.0, z_back - 8 * mm), (hx + 8 * mm, 0.0), step, fine)
        wall = {"search": "0.5 mm grid over one quadrant of the plane, edges of the plate included, refined to 0.1 and 0.02 mm around the maximum"}
        for label, fmax in (("pole_end", f_pole), ("back", f_back), ("side", f_side)):
            w = {"B_at_0p2_mm_T": fmax(0.2 * mm, 0.1 * mm) / 1e3}
            for br_case in (BR, IN.REMANENCE_RANGE_T[1]):
                w[f"wall_for_400_mT_mm_at_Br_{br_case:.2f}_T"] = float(optimize.brentq(lambda t: fmax(t) * br_case / BR - 1e3 * IN.STATIC_FIELD_LIMIT_T, 0.5 * mm, 30 * mm, xtol=1e-6) / mm)
            wall[label] = w
        wall["requirement_mm"] = dict(
            pole_end=math.ceil((wall["pole_end"][f"wall_for_400_mT_mm_at_Br_{IN.REMANENCE_RANGE_T[1]:.2f}_T"] + IN.WALL_TOLERANCE_M / mm) * 10 - 1e-9) / 10,
            other_faces=math.ceil((wall["back"][f"wall_for_400_mT_mm_at_Br_{IN.REMANENCE_RANGE_T[1]:.2f}_T"] + IN.WALL_TOLERANCE_M / mm) * 10 - 1e-9) / 10,
            rule="distance for 400 mT at the highest remanence of the band plus 0.1 mm of housing tolerance, rounded up to 0.1 mm")
        wp, wo = wall["requirement_mm"]["pole_end"] * mm, wall["requirement_mm"]["other_faces"] * mm
        wall["field_at_the_required_walls_mT"] = {f"Br_{brc:.2f}_T": dict(pole_end=f_pole(wp) * brc / BR, back=f_back(wo) * brc / BR, side=f_side(wo) * brc / BR)
                                                  for brc in (BR, IN.REMANENCE_RANGE_T[1])}
        wall["field_at_the_first_issue_walls_5p0_and_2p6_mm_mT"] = {f"Br_{brc:.2f}_T": dict(pole_end=f_pole(5.0 * mm) * brc / BR, back=f_back(2.6 * mm) * brc / BR)
                                                                    for brc in (BR, IN.REMANENCE_RANGE_T[1])}
        C["housing_wall"] = wall
        hd = [(IN.HOUSING_OUTLINE_M[0] - 2 * hx) / 2, (IN.HOUSING_OUTLINE_M[1] - 2 * hy) / 2, IN.HOUSING_OUTLINE_M[2] - STANDOFF - CUBE]
        C["housing_distance_magnet_to_surface_mm"] = dict(pole_end=hd[0] / mm, side=hd[1] / mm, back=hd[2] / mm, note="E: outline of the system memo")
        pull = lambda axis, plane: image_pull(parts, axis, plane)
        C["pull_to_steel_N"] = {
            "face, steel on the skin plane (7.0 mm from the magnet)": float(pull(2, 0.0)[2]),
            "face, steel 30 mm from the magnet": float(pull(2, -STANDOFF + 30 * mm)[2]),
            "face, steel 35 mm from the magnet": float(pull(2, -STANDOFF + 35 * mm)[2]),
            "face, steel 40 mm from the magnet": float(pull(2, -STANDOFF + 40 * mm)[2]),
            "face, a 15 mm finger between housing face and steel (22 mm from the magnet)": float(pull(2, -STANDOFF + 22 * mm)[2]),
            "pole end, steel 5.0 mm from the magnet (first-issue wall)": float(pull(0, hx + 5.0 * mm)[0]),
            "pole end, steel at the required wall": float(pull(0, hx + wp)[0]),
            "pole end, steel on the housing as drawn": float(pull(0, hx + hd[0])[0]),
            "pole end, steel 35 mm from the magnet": float(pull(0, hx + 35 * mm)[0]),
            "side, steel on the housing as drawn": float(pull(1, hy + hd[1])[1]),
            "side, steel 35 mm from the magnet": float(pull(1, hy + 35 * mm)[1]),
            "back, steel 2.6 mm from the magnet (first-issue wall)": float(-pull(2, z_back - 2.6 * mm)[2]),
            "back, steel at the required wall": float(-pull(2, z_back - wo)[2]),
            "back, steel on the housing as drawn": float(-pull(2, z_back - hd[2])[2]),
            "back, steel 35 mm from the magnet": float(-pull(2, z_back - 35 * mm)[2])}
    swing = lambda d, s=1.0: 4e-7 * mom / d**3 / s
    C["maser_module_distance_m_for_2p3uT_swing"] = {f"shield_factor_{s}": float((4e-7 * mom / (s * 2.3e-6)) ** (1 / 3)) for s in (1.0, 4.1, 6.2)}
    C["swing_uT_on_head_reversal"] = {"at_2.0_m_factor_4.1": swing(2.0, 4.1) * 1e6, "at_3.0_m_no_can": swing(3.0) * 1e6,
                                      "at_3.2_m_no_can": swing(3.2) * 1e6}
    c["C_static_field"] = C
    # D mass: the frame of the first build with this cassette
    if nx == IN.CUBES_ALONG:
        c["D_head_mass_g"] = head_mass_g(nx)
    else:
        lo, hi = (head_mass_g(nx, s) for s in IN.END_SPACER_PER_ROW_G)
        c["D_head_mass_g"] = dict(lo, total_with_solid_spacers=hi["total"], end_spacers_solid=hi["end spacers"])
    # E assembly: chains of nx cubes along x, NY chains side by side; closed-form forces
    pos, dim, pol = cuboids_of(parts)
    fpair = cl.cuboid_force(pos[:, None, :], dim[:, None, :], pol[:, None], pos[None, :, :], dim[None, :, :], pol[None, :])       # [source, target]
    idx = np.arange(len(parts))
    fpair[idx, idx] = 0.0
    fa = fpair.sum(axis=0)                                # force on each cube from all others
    chain_of = idx % NY                                   # parts are ordered i (along x) outer, j (across) inner
    chains = [idx[chain_of == j] for j in range(NY)]
    chain_f = np.array([fpair[np.ix_(idx[chain_of != j], chains[j])].sum(axis=(0, 1)) for j in range(NY)])
    kmax = int(np.argmax(np.linalg.norm(fa, axis=1)))
    ins = dict(push=0.0, lateral=0.0, displacement_of_largest_push_mm=0.0, push_at_9_mm=0.0)
    placed = []
    for j in (3, 4, 2, 5, 1, 6, 0, 7):
        if placed:
            src = np.concatenate([chains[jj] for jj in placed])
            for hgt in np.arange(0.0, 20.01, 0.25):          # chain displaced out of plane, mm
                f_ = cl.force_between(pos[src], dim[src], pol[src], pos[chains[j]] + np.array([0, 0, -hgt * mm]), dim[chains[j]], pol[chains[j]])
                if -f_[2] > ins["push"]:
                    ins["push"], ins["displacement_of_largest_push_mm"] = float(-f_[2]), float(hgt)
                if abs(hgt - 9.0) < 1e-9:
                    ins["push_at_9_mm"] = max(ins["push_at_9_mm"], float(-f_[2]))
                ins["lateral"] = max(ins["lateral"], float(np.hypot(f_[0], f_[1])))
        placed.append(j)
    ch0 = chains[0][np.argsort(pos[chains[0], 0])]          # one chain, ordered along x
    end_pull = {f"gap_{gap_mm:g}_mm": float(abs(cl.force_between(pos[ch0[:-1]], dim[ch0[:-1]], pol[ch0[:-1]], pos[ch0[-1:]] + np.array([(gap_mm * mm - JOINT), 0, 0]), dim[ch0[-1:]], pol[ch0[-1:]])[0]))
                for gap_mm in (0.05, 0.10, 0.5, 1.0)}
    c["E_assembly"] = dict(largest_force_on_a_cube_N=float(np.linalg.norm(fa[kmax])), largest_force_on_a_cube_vector_N=fa[kmax].tolist(),
                           sideways_force_on_each_chain_N=chain_f[:, 1].tolist(), largest_chain_force_N=float(np.linalg.norm(chain_f, axis=1).max()),
                           sum_of_all_forces_N=float(np.linalg.norm(fa.sum(axis=0))),
                           chain_insertion_centre_outwards=ins, pull_to_take_end_cube_off_a_chain_N=end_pull["gap_0.05_mm"], end_cube_against_its_gap_N=end_pull,
                           method="closed form of Akoun and Yonnet for rigid polarisation; recoil permeability is not in it")
    cass[key] = c
    print(f"{key}: B0 {np.round(b * 1e3, 2)} mT  G {np.round(np.abs(g), 3)} T/m | Q {[round(r['Q'], 1) for r in rows]} | "
          f"SNR/rt-s {[round(r['snr_rt_s'], 2) for r in rows]} | t180 {[round(r['t180_us'], 1) for r in rows]} | G.TE {[round(r['g_te_mT_s_per_m'], 2) for r in rows]} | "
          f"fluid/muscle {[round(r['fluid_over_muscle'], 2) for r in rows]} | slice {[round(r['slice_fwhm_mm'], 2) for r in rows]} mm | "
          f"extent {c['B_slice_at_10mm']['extent_10_90_mm']:.2f} mm | head {c['D_head_mass_g']['total']:.0f} g | m {mom:.1f} A m2 | "
          f"t={time.time() - t0:.0f}s", flush=True)
res["cassettes"] = cass
c8 = cass["8x8x1"]
# time for a depth profile of the selected cassette (8 along): SNR 20 at each station, log-linear interpolation in depth
ts = np.log([r["t_snr20_s_derated"] for r in c8["B_one_frequency_passive"]])
stations = np.arange(4, 19, 2)
t_st = np.exp(np.interp(stations, DEPTHS, ts, left=None, right=None))
t_st[0] = math.exp(ts[0] + (ts[1] - ts[0]) / 5.0 * (4 - 5))                       # extrapolate to 4 mm
res["profile_time_8x8x1_passive_75K"] = dict(stations_mm=stations.tolist(), t_snr20_s=t_st.tolist(),
                                             total_to_12mm_s=float(t_st[stations <= 12].sum()), total_to_16mm_s=float(t_st[stations <= 16].sum()),
                                             total_to_18mm_s=float(t_st.sum()), total_four_card_stations_s=float(np.exp(ts).sum()),
                                             note="E: interpolation between the four computed depths; acquisition time only")

# ---------------------------------------------------------------------------------------------- G gradient board
rows8 = c8["B_one_frequency_passive"]
G = {}
for kind, z_layer, r20 in (("Gx", IN.GX_LAYER_M, r_gx), ("Gy", IN.GY_LAYER_M, r_gy)):
    eff = cl.gradient_efficiency(kind, -z_layer, dz_, **gkw)
    r60 = r20 * (1 + 0.0039 * 40)
    i_rms_use = gradient_rms_current_a(IN.GRAD_CURRENT_OPERATING_A, IN.GRAD_PULSE_S, IN.GRAD_RISE_S, rows8[1]["tr_ms"] * 1e-3)
    b_skin = largest_switched_field_per_ampere(kind, z_layer, gkw)
    G[kind] = dict(layer_behind_skin_mm=z_layer / mm, efficiency_mT_per_m_per_A=(eff * 1e3).tolist(),
                   efficiency_in_one_plane_at_6p4_mm_mT_per_m_per_A=(cl.gradient_efficiency(kind, -6.4 * mm, dz_, **gkw) * 1e3).tolist(),
                   resistance_at_20_C_ohm=r20, resistance_at_60_C_ohm=r60, track_length_m=cl.track_length(kind, **gkw),
                   power_at_the_current_limit_W=IN.GRAD_CURRENT_LIMIT_A**2 * r20, power_at_the_operating_current_W=IN.GRAD_CURRENT_OPERATING_A**2 * r20,
                   power_at_the_rms_limit_W=IN.GRAD_RMS_CURRENT_LIMIT_A**2 * r20, power_at_the_rms_limit_60_C_W=IN.GRAD_RMS_CURRENT_LIMIT_A**2 * r60,
                   rms_current_one_pulse_per_repetition_at_10mm_A=i_rms_use, average_power_one_pulse_per_repetition_W=i_rms_use**2 * r20,
                   largest_field_on_the_skin_plane_mT_per_A=b_skin * 1e3,
                   dbdt_at_the_operating_current_and_the_shortest_rise_T_per_s=b_skin * IN.GRAD_CURRENT_OPERATING_A / IN.GRAD_RISE_S,
                   energy_in_the_rms_window_at_the_limit_J=IN.GRAD_RMS_CURRENT_LIMIT_A**2 * r20 * IN.GRAD_RMS_WINDOW_S)
res["G_gradient_board"] = G
res["stack_mm"] = dict(layers=[[n, t / mm] for n, t in IN.STACK], wire_centre=IN.WIRE_CENTRE_M / mm, foil_front=IN.FOIL_FRONT_M / mm,
                       gx_layer=IN.GX_LAYER_M / mm, gy_layer=IN.GY_LAYER_M / mm, board_back=IN.BOARD_BACK_M / mm, magnet_face=IN.FACE_TO_SKIN_M / mm)

# ---------------------------------------------------------------------------------------------- validation that needs the cassettes
if not QUICK:
    e8 = c8["E_assembly"]
    val("8x8x1 largest force on a cube; sideways force on the outer chain; end cube against its 0.05 mm joint; insertion push of a chain 9 mm before home (N), against the closed forms of the safety verifier",
        [e8["largest_force_on_a_cube_N"], max(abs(v) for v in e8["sideways_force_on_each_chain_N"]), e8["pull_to_take_end_cube_off_a_chain_N"], e8["chain_insertion_centre_outwards"]["push_at_9_mm"]],
        (109.2, 87.2, 116.0, 25.5), 5e-3, "VBB b02")
    e6 = cass["6x8x1"]["E_assembly"]
    val("6x8x1 largest cube force, outer-chain sideways force, chain push against the system memo (108 / 83.8 / 25.6 N for touching cubes, coarse mesh); here 0.05 mm joints, closed form",
        [e6["largest_force_on_a_cube_N"], max(abs(v) for v in e6["sideways_force_on_each_chain_N"]), e6["chain_insertion_centre_outwards"]["push"]], (108.0, 83.8, 25.6), 5e-2, "SYS s6")
    pl = c8["C_static_field"]["pull_to_steel_N"]
    val("pull to steel (N): face at 7 mm and at 35 mm; pole end at 5.0 mm and at 35 mm; back at 2.6 mm; side at 35 mm, against the safety verifier",
        [pl["face, steel on the skin plane (7.0 mm from the magnet)"], pl["face, steel 35 mm from the magnet"], pl["pole end, steel 5.0 mm from the magnet (first-issue wall)"],
         pl["pole end, steel 35 mm from the magnet"], pl["back, steel 2.6 mm from the magnet (first-issue wall)"], pl["side, steel 35 mm from the magnet"]],
        (254.6, 36.0, 297.0, 21.3, 451.0, 8.5), 6e-3, "VBB b02")
    w8 = c8["C_static_field"]["housing_wall"]
    val("walls for 400 mT (mm): pole end and back at 1.45 T and at 1.48 T, against the document and the safety verifier",
        [w8["pole_end"]["wall_for_400_mT_mm_at_Br_1.45_T"], w8["back"]["wall_for_400_mT_mm_at_Br_1.45_T"], w8["pole_end"]["wall_for_400_mT_mm_at_Br_1.48_T"], w8["back"]["wall_for_400_mT_mm_at_Br_1.48_T"]],
        (5.013, 2.617, 5.20, 2.73), 5e-3, "VBD d7, VBB b03")
    cs8 = c8["C_static_field"]
    val("0.5 mT distance along B0, across, normal (m); 3 mT along B0; field on the skin plane (T); dipole moment (A m2), against the safety verifier",
        [cs8["d_0p5mT_m"]["along_b0"], cs8["d_0p5mT_m"]["across"], cs8["d_0p5mT_m"]["normal"], cs8["d_3mT_m"]["along_b0"], cs8["largest_B_on_skin_plane_mT"] * 1e-3, cs8["dipole_moment_Am2"]],
        (0.3947, 0.3128, 0.3061, 0.220, 0.2291, 151.27), 3e-3, "VBB b03")
    # SAR per watt and receive resonance on the coil of the first issue (the numbers the verifiers computed)
    w_fi = [2 * math.pi * r["f0_MHz"] * 1e6 for r in fi]
    a10_fi = _REF.sar_10g_factor()[0]
    val("local 10 g SAR per watt of average power on the first-issue coil (W/kg per W) against the safety verifier",
        [sar_10g_per_watt(w, a10_fi, r["R_total_mohm"] * 1e-3) for w, r in zip(w_fi, fi)], (0.219, 0.192, 0.165, 0.139), 6e-2, "VBB b05")
    l_fi = fi[0]["L_uH"] * 1e-6
    val("receive resonance of the first-issue cards, transmit branch open (kHz above the station frequency), against the signal verifier",
        [receive_resonance_offset_hz(l_fi, r["C_parallel_nF"] * 1e-9, r["C_series_pF"] * 1e-12, r["f0_MHz"] * 1e6)["transmit_branch_open"] / 1e3 for r in fi], (69.0, 61.7, 54.2, 46.9), 2e-2, "VBS s2")
    val("the same with the series capacitor grounded (kHz below)",
        [-receive_resonance_offset_hz(l_fi, r["C_parallel_nF"] * 1e-9, r["C_series_pF"] * 1e-12, r["f0_MHz"] * 1e6)["series_capacitor_grounded"] / 1e3 for r in fi], (4.4, 4.5, 4.7, 4.9), 4e-2, "VBS s2")
    val("capacitive current in a pulse without screen, single-ended, first-issue tank voltages (mA) against the safety verifier",
        [body_current_rms_a(2 * math.pi * r["f0_MHz"] * 1e6, IN.CAPACITANCE_EFFECTIVE_SINGLE_ENDED_F, r["tank_voltage_V"]) * 1e3 for r in fi], (30.1, 43.8, 59.9, 50.4), 2e-2, "VBB b05")
    val("receiver estimates on the corrected coil at the first-issue stack: two devices with losses (K) against the signal verifier",
        [receiver_noise_k(r_["Q"] * 2 * math.pi * r_["f"] * r_["L"], 2) for r_ in (coil_fi.resistances(x["f0_MHz"] * 1e6) for x in fi)], (19.4, 20.6, 22.2, 24.4), 1e-2, "VBS s8 L12")
    val("SNR factor of the receive state on the cards of the first issue with the series capacitor grounded (noise law of the panel) against the chain of the signal verifier",
        [detuned_receive_snr_factor(receive_resonance_offset_hz(l_fi, r["C_parallel_nF"] * 1e-9, r["C_series_pF"] * 1e-12, r["f0_MHz"] * 1e6)["series_capacitor_grounded"], r["f0_MHz"] * 1e6, r["Q"], IN.PREAMP_NOISE_BUDGET_K)
         for r in fi], (0.993, 0.993, 0.993, 0.993), 5e-3, "VBS s4 IV (printed as 0.6 % and x 0.993)")
    z8 = np.array([r["tank_input_impedance_at_f0_ohm"] for r in rows8])
    val("re-issued cards: impedance at the feed of the tank with its two capacitors at the station frequency, 50 ohm plus the reactance left over (ohm, as 50 + |X|) against 50 ohm",
        z8[:, 0] + np.abs(z8[:, 1]), (50.0, 50.0, 50.0, 50.0), 1e-6, "closed form")
    val("average RF power with the excitation pulse over the calculator's (refocusing pulses only) at the four stations against 1 + 1 / (2 x echo count)",
        [r["p_avg_with_excitation_W"] / r["p_avg_W"] for r in rows8], [1.0 + 0.5 / n_ for n_ in (159, 151, 141, 128)], 1e-9, "closed form, echo counts of table 8.1")
    val("largest average RF power of the protocols with the excitation pulse against the hardware limit, as limit over (limit + excess above it)",
        IN.RF_AVERAGE_POWER_W / (IN.RF_AVERAGE_POWER_W + max(0.0, max(r["p_avg_with_excitation_W"] for r in rows8) - IN.RF_AVERAGE_POWER_W)), 1.0, 1e-12, "limit of REQ-RFC-011")
res["V_validation"] = V
res["V_calibration_reproduced"] = V_CAL
res["V_all_passed"] = bool(all(v["passed"] for v in V + V_CAL))

# ---------------------------------------------------------------------------------------------- figure
if not QUICK:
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
    fig.savefig(os.path.join(OUT, "fig_cassettes.png"), dpi=130, metadata={"Software": None})

res["runtime_s"] = time.time() - t0
target = os.path.join(tempfile.gettempdir(), "c1_baseline_head_quick_results.json") if QUICK else os.path.join(OUT, "results.json")
ss.dump_json(target, res)
print("validation: %d checks and %d calibration rows, all passed: %s" % (len(V), len(V_CAL), res["V_all_passed"]))
print("written %s in %.0f s" % ("to the temporary folder (quick run)" if QUICK else "results.json", res["runtime_s"]))
sys.exit(0 if res["V_all_passed"] else 1)
