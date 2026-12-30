"""S02: end-to-end virtual scans of the imaging head with an explicit Bloch simulation.

    python studies/validation/S02_virtual_scan/run.py [--quick] [--fresh] [--only PART[,PART]]

Parts (each writes out/<part>.json and is skipped when that file is current):
  checks    the simulator against closed forms and against the imaging calculator of the design basis
  sensor    the one published single-sided sensor with a measured image SNR, under both readings of its field of view
  snr       protocols and SNR per root second of the acceptance window: three average-power limits, the passive and
            the damped build, the nominal plate and plates as built (S01)
  slice     slice thickness on the axis, depth extent of a slice, lateral extent of the signal
  profile   depth profiles of layered phantoms over the stations from 4 to 18 mm
  image     x-z cross-section by phase encoding ahead of the train, reconstructed with the field map

Nothing here has been built or measured: every number is a model result.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import blochsim as bs  # noqa: E402
import headmodel as hm  # noqa: E402
from vp import Record, basis  # noqa: E402

ss = hm.ss
mm = 1e-3
B = basis()
DEPTHS = [float(d) for d in B["plate_depth_m"]]
OUT = HERE / "out"
SEED = 20261229
POWER = sorted({float(B["rf_average_power_limit_W"]), float(B["rf_average_power_limit_long_session_W"]), 0.55}, reverse=True)
P_BASIS = float(B["rf_average_power_limit_W"])
DERATE = float(B["perf_derating_fraction"])
T_PRE = float(B["rx_preamp_noise_temperature_budget_K"])
CLASSES = ("as bought", "sorted, placed by measurement")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


def _lib_hash() -> str:
    h = hashlib.sha256()
    for f in (HERE / "blochsim.py", HERE / "headmodel.py"):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    for up in ("S01", "S03", "S04"):
        h.update(json.dumps(hm.UP[up]["basis_sha256"] if hm.UP[up] else None).encode())
    return h.hexdigest()


def machine() -> str:
    return "colab" if os.environ.get("NVCLOUD") == "1" else "local"


def part(name: str, fn, quick: bool, fresh: bool):
    """Result of one part, from out/<name>.json when the part's code, the library and the mode have not changed."""
    key = hashlib.sha256((inspect.getsource(fn) + _lib_hash() + str(quick) + json.dumps(POWER)).encode()).hexdigest()
    path = OUT / f"{name}{'_quick' if quick else ''}.json"
    if path.is_file() and not fresh:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("key") == key:
            log(f"part {name}: taken from {path.name} ({data['runtime_s']:.0f} s when it ran)")
            return data["result"], (data["runtime_s"], data.get("machine", "local"), data.get("threads"))
    t0 = time.time()
    log(f"part {name}: running")
    result = plain(fn(quick))
    OUT.mkdir(exist_ok=True)
    rt = time.time() - t0
    threads = int(os.environ.get("NUMBA_NUM_THREADS", "0"))
    path.write_text(json.dumps(dict(key=key, runtime_s=rt, machine=machine(), threads=threads, result=result)), encoding="utf-8", newline="\n")
    log(f"part {name}: done in {rt:.0f} s")
    return result, (rt, machine(), threads)


_HEAD = {}


def head(plate=None, label="nominal") -> hm.Head:
    if label not in _HEAD:
        _HEAD[label] = hm.Head(plate)
    return _HEAD[label]


def coil_source() -> str:
    return "S03" if hm.UP["S03"] is not None else "basis"


# =============================================================================================== part: checks
def _rot(axis, angle):
    """Rotation matrices (right-handed) about unit axes (n, 3) by angles (n,): Rodrigues formula."""
    axis = np.asarray(axis, float)
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    k = np.zeros(axis.shape[:1] + (3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
    return c * np.eye(3)[None] + (1 - c) * axis[:, :, None] * axis[:, None, :] + s * k


def _rect_pulse(delta, s, length, about_y):
    """Rectangular pulse of `length` (units of t180), B1 scale s, offset delta (units of the nominal nutation frequency)."""
    w1, d = np.pi * s * np.ones_like(delta), np.pi * delta
    om = np.sqrt(w1**2 + d**2)
    ax = np.stack([0 * w1, w1, d] if about_y else [w1, 0 * w1, d], 1) / om[:, None]
    return _rot(ax, om * length)


def _zrot(angle):
    ax = np.zeros((angle.size, 3))
    ax[:, 2] = 1.0
    return _rot(ax, angle)


def reference_train(delta, s, half, n_echo, r1=0.0, r2=0.0, ratio90=0.5, marks=None):
    """Echo amplitudes Mx + i My of a rectangular-pulse CPMG train by 3 x 3 rotation matrices (independent of the simulator's
    quaternion tables).  half, r1, r2 in units of t180.  marks: extra precession angles (a, b) of the first interval and of
    every later interval between two refocusing pulses, to separate the coherence pathways."""
    delta = np.atleast_1d(np.asarray(delta, float))
    s = np.broadcast_to(np.asarray(s, float), delta.shape)
    pu = bs.Pulses(0.0, eps=-2 * ratio90 / np.pi, ratio90=ratio90, dstep=1.0, sstep=1.0)        # timing only
    f1, f2, f3 = pu.intervals(half)
    e2, e1 = math.exp(-half * r2), math.exp(-half * r1)
    relax = np.diag([e2, e2, e1])[None]
    m = _rect_pulse(delta, s, ratio90, False)[:, :, 2].copy()
    m[:, 2] = 0.0                                              # two-step phase cycle: only what the 90 left in the plane
    p180 = _rect_pulse(delta, s, 1.0, True)
    a, b = (0.0, 0.0) if marks is None else marks
    out = []
    for k in range(n_echo):
        t_free, mark = (f1, a) if k == 0 else (f2, 0.5 * b)
        m = np.einsum("nij,nj->ni", relax @ _zrot(np.pi * delta * t_free + mark), m)
        m = np.einsum("nij,nj->ni", p180, m)
        m = np.einsum("nij,nj->ni", relax @ _zrot(np.pi * delta * f3 + (0.5 * b if k < n_echo - 1 else 0.0)), m)
        out.append(m[:, 0] + 1j * m[:, 1])
    return np.array(out)


def reference_asymptote(delta, s, half, ratio90=0.5):
    """Asymptotic echo of a CPMG train: the magnetisation at the start of the first cycle projected on the axis of the
    refocusing cycle (Hurlimann and Griffin, J. Magn. Reson. 143, 120 (2000)), by rotation matrices."""
    delta = np.atleast_1d(np.asarray(delta, float))
    s = np.broadcast_to(np.asarray(s, float), delta.shape)
    pu = bs.Pulses(0.0, eps=-2 * ratio90 / np.pi, ratio90=ratio90, dstep=1.0, sstep=1.0)
    f1, f2, f3 = pu.intervals(half)
    m = _rect_pulse(delta, s, ratio90, False)[:, :, 2].copy()
    m[:, 2] = 0.0
    m = np.einsum("nij,nj->ni", _zrot(np.pi * delta * (f1 - f2)), m)
    cyc = _zrot(np.pi * delta * f3) @ _rect_pulse(delta, s, 1.0, True) @ _zrot(np.pi * delta * f2)
    ax = np.stack([cyc[:, 2, 1] - cyc[:, 1, 2], cyc[:, 0, 2] - cyc[:, 2, 0], cyc[:, 1, 0] - cyc[:, 0, 1]], 1)
    ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-300)
    proj = ax * np.sum(ax * m, 1, keepdims=True)
    return proj[:, 0] + 1j * proj[:, 1]


def _spins(delta, s, t180, **kw):
    n = np.size(delta)
    out = dict(dw=np.asarray(delta, float) * np.pi / t180, s=np.broadcast_to(np.asarray(s, float), (n,)).copy(), wt=np.ones(n))
    out.update({k: np.broadcast_to(np.asarray(v, float), (n,)).copy() for k, v in kw.items()})
    return out


def part_checks(quick: bool) -> dict:
    out = {}
    t180, half = 15e-6, 12.0                       # half echo spacing in units of t180
    te = 2 * half * t180
    pu = bs.Pulses(0.0)
    # ---- (i) one isochromat on grid points of the pulse table: closed-form rotations, T1 and T2
    worst = 0.0
    r1, r2 = 40.0, 90.0                            # 1/s
    for d in (-2.0, -0.5, 0.0, 0.37, 1.25):
        for s in (0.6, 1.0, 1.4):
            res = bs.run_train(_spins([d], s, t180, r1=r1, r2=r2), pu, t180, te, 6, n_f=8)
            ref = reference_train([d], s, half, 6, r1 * t180, r2 * t180)[:, 0]
            worst = max(worst, float(np.max(np.abs(res["spec"].sum(1) - ref))))
    out["single_isochromat_max_abs_error"] = worst
    res = bs.run_train(_spins([0.0], 1.0, t180, r2=r2), pu, t180, te, 50, n_f=8)
    out["t2_decay_max_abs_error"] = float(np.max(np.abs(np.abs(res["spec"].sum(1)) - np.exp(-np.arange(1, 51) * te * r2))))
    # longitudinal steady state of an on-resonance isochromat: after a train the magnetisation regrows from zero
    tr, n_e = 0.3, 20
    res = bs.run_train(_spins([0.0], 1.0, t180, r1=r1), pu, t180, te, n_e, tr=tr, n_rep=4, n_f=8)
    a1 = math.exp(-0.5 * te * r1)
    z = (1 - a1) ** 2
    for _ in range(n_e - 1):
        z = -a1 * a1 * z + (1 - a1) ** 2
    out["steady_state_mz"] = [float(res["mz"]), 1.0 + (z - 1.0) * math.exp(-(tr - n_e * te) * r1)]
    # ---- (ii) grossly inhomogeneous field: uniform offsets, uniform B1
    n = 40001 if quick else 320001
    delta = (np.arange(n) + 0.5) / n * 15.9 - 7.95
    n_e = 40
    res = bs.run_train(_spins(delta, 1.0, t180), pu, t180, te, n_e, n_f=256)
    ref = reference_train(delta, 1.0, half, 3)
    tot = res["spec"].sum(1)
    out["first_echoes_sim"] = [abs(tot[k]) / n for k in range(3)]
    out["first_echoes_ref"] = [abs(ref[k].sum()) / n for k in range(3)]
    asy = reference_asymptote(delta, 1.0, half)
    late = res["spec"][24:40].mean(0)              # mean over 16 echoes: the oscillating part averages out
    kf = np.minimum(255, ((delta + pu.dmax) / (2 * pu.dmax) * 256).astype(int))
    asy_b = np.bincount(kf, weights=asy.real, minlength=256) + 1j * np.bincount(kf, weights=asy.imag, minlength=256)
    out["asymptote_sim_over_closed_form"] = float(np.real(np.vdot(asy_b, late)) / np.real(np.vdot(asy_b, asy_b)))
    out["asymptote_total_sim"], out["asymptote_total_ref"] = abs(late.sum()) / n, abs(asy.sum()) / n
    out["asymptote_over_first_echo"] = abs(asy.sum()) / abs(ref[0].sum())
    lib, _ = ss.cpmg_asymptote(delta[::50], np.ones(delta[::50].size), 0.5, 48)
    out["asymptote_closed_form_over_calculator_table"] = float(np.sum(np.abs(asy[::50])) / np.sum(np.abs(lib)))
    out["spectrum"] = dict(delta=np.linspace(-pu.dmax, pu.dmax, 257)[:-1][96:160] + pu.dmax / 256, sim=np.abs(late)[96:160] / (n / 256 * 16 / 15.9),
                           ref=np.abs(asy_b)[96:160] / (n / 256 * 16 / 15.9))
    # ---- (iii) diffusion in a constant gradient: every coherence pathway decays with its own closed-form exponent
    g = 1.2
    tau = half * t180
    x = 0.25                                       # gamma^2 g^2 D tau^3: a diffusion coefficient far above that of water, to make the decay large
    sp = _spins(delta, 1.0, t180, dif=x / ((hm.GAMMA * g) ** 2 * tau**3), gdif=hm.GAMMA * g)
    res = bs.run_train(sp, pu, t180, te, 2, n_f=256, seed=SEED)
    sim = res["spec"].sum(1)
    ph = np.arange(4) * np.pi / 2
    # echo 1: orders p0 = +1, -1 in the first interval; b = (p0^2 + k1^2 + k1 k2 + k2^2) / 3 with k1 = p0, k2 = p0 + 1
    m1 = np.array([reference_train(delta, 1.0, half, 1, marks=(a, 0.0))[0] for a in ph])
    e1 = 0.0
    for p0 in (1, -1):
        c = np.mean(m1 * np.exp(-1j * p0 * ph)[:, None], 0)
        e1 += c.sum() * math.exp(-x * (p0 * p0 + p0 * p0 + p0 * (p0 + 1) + (p0 + 1) ** 2) / 3.0)
    # echo 2: orders (p0, p1); k1 = p0, k2 = k1 + 2 p1, k3 = k2 + 1
    m2 = np.array([[reference_train(delta, 1.0, half, 2, marks=(a, b))[1] for b in ph] for a in ph])
    e2, paths = 0.0, {}
    for p0 in (1, -1):
        for p1 in (1, 0, -1):
            c = np.mean(m2 * np.exp(-1j * (p0 * ph[:, None] + p1 * ph[None, :]))[:, :, None], (0, 1))
            k1, k2 = p0, p0 + 2 * p1
            k3 = k2 + 1
            bval = (k1 * k1 + 2 * (k1 * k1 + k1 * k2 + k2 * k2) + (k2 * k2 + k2 * k3 + k3 * k3)) / 3.0
            paths[f"{p0:+d},{p1:+d}"] = dict(b_over_x=bval, amplitude=abs(c.sum()) / n)
            e2 += c.sum() * math.exp(-x * bval)
    out["diffusion"] = dict(x=x, echo1_sim=abs(sim[0]) / n, echo1_ref=abs(e1) / n, echo2_sim=abs(sim[1]) / n, echo2_ref=abs(e2) / n,
                            echo1_no_diffusion=abs(m1[0].sum()) / n, echo2_no_diffusion=abs(m2[0, 0].sum()) / n, pathways_echo2=paths)
    # on resonance every echo is the direct one: amplitude exp(-k gamma^2 g^2 D te^3 / 12)
    n_on = 100000 if quick else 400000
    d_on = 0.03 / ((hm.GAMMA * g) ** 2 * tau**3)
    sp = _spins(np.zeros(n_on), 1.0, t180, dif=d_on, gdif=hm.GAMMA * g)
    res = bs.run_train(sp, pu, t180, te, 40, n_f=8, seed=SEED)
    amp = np.abs(res["spec"].sum(1)) / n_on
    rate = -np.polyfit(np.arange(1, 41) * te, np.log(amp), 1)[0]
    out["diffusion"].update(rate_on_resonance_sim=float(rate), rate_on_resonance_closed_form=(hm.GAMMA * g * te) ** 2 * d_on / 12.0)
    # ---- field map and calculator
    h = head()
    rng = np.random.default_rng(SEED)
    p = np.stack([rng.uniform(-28 * mm, 28 * mm, 20000), rng.uniform(-28 * mm, 28 * mm, 20000), rng.uniform(1 * mm, 34 * mm, 20000)], 1)
    direct = hm.GBAR * np.linalg.norm(bs.cuboid_field(p, *h.plate), axis=1)
    out["map_interpolation_max_error_Hz"] = float(np.max(np.abs(h.f(p) - direct)))
    out["axis"] = dict(f_Hz=[float(h.axis_f(d)[0]) for d in DEPTHS], gradient_T_per_m=[h.axis_gradient(d) for d in DEPTHS],
                       b1_T_per_A=[h.axis_b1p(d) for d in DEPTHS], gx_T_per_m_per_A=[h.gx_efficiency(d) for d in DEPTHS])
    n_w = 60000 if quick else 400000
    calc = []
    for i, d in enumerate(DEPTHS):
        cv = hm.coil_values(d, "basis", h)
        pr = hm.basis_protocol(h, i, cv)
        tank = hm.simulate_window(h, pr, cv, T_PRE, n_w, seed=SEED)
        rect = hm.simulate_window(h, pr, cv, T_PRE, n_w, shaped=False, coloured=False, seed=SEED)
        nod = hm.simulate_window(h, pr, cv, T_PRE, n_w, shaped=False, coloured=False, seed=SEED, diffusion=False)
        # matched-filter output per spatial bin against the echo energies of the same train
        filt = hm.matched_filter(tank["res"], pr["t_acq"], tank["weight"])
        rb = hm.run_region(h, pr, cv, hm.window_region(d), "muscle", n_w, seed=SEED, bins=lambda q, idx: np.zeros(len(q)), n_bin=1, filt=filt,
                           group=np.arange(pr["n_echo"]), band=8.0)
        per_bin = np.abs(rb["binned"][:, 0]) / math.sqrt(hm.noise_density(cv, T_PRE))
        # decay of the echo train: rate over the rate without diffusion, in units of the direct-echo diffusion rate
        k = np.arange(1, pr["n_echo"] + 1) * pr["te"]
        sel = slice(4, pr["n_echo"] // 2)
        r_d = -np.polyfit(k[sel], np.log(rect["per_echo"][sel]), 1)[0]
        r_0 = -np.polyfit(k[sel], np.log(nod["per_echo"][sel]), 1)[0]
        eta = (r_d - r_0) / ((hm.GAMMA * pr["gradient"] * pr["te"]) ** 2 * hm.TISSUES["muscle"]["d"] / 12.0)
        calc.append(dict(depth=d, tank=tank["snr_rt_s"], rect=rect["snr_rt_s"], spins=tank["n"], mz=tank["mz"], p_avg=pr["p_avg"], eta_diffusion=float(eta),
                         bin_over_energy=float(np.sqrt(np.sum(per_bin**2)) / tank["snr_shot"])))
        log(f"  calculator check {d * 1e3:.0f} mm: tank {tank['snr_rt_s']:.3f}, rectangular {rect['snr_rt_s']:.3f}, eta {eta:.2f}")
    out["calculator"] = calc
    return out


# =============================================================================================== part: published sensor
def part_sensor(quick: bool) -> dict:
    """Greer, Chen, Mandal, J. Magn. Reson. 308, 106591 (2019): numbers of its text and tables 1 to 5 (author manuscript)."""
    f0, g0, r_coil, l_coil, p_rf, t90, t180, te, n_e, t2 = 7.93e6, 2.2, 2.0, 534e-9, 63.1, 13e-6, 18e-6, 200e-6, 200, 0.060
    gx_len, n_px, i_grad, dif, t_pre, t_room = 500e-6, 41, 10.0, 2.1e-9, 75.0, 295.0
    i_rf = math.sqrt(2 * p_rf / r_coil)
    b1_cal = 2 * math.pi / (hm.GAMMA * t180 * i_rf)
    radii = np.linspace(4.5 * mm + 0.34 * mm, 6.55 * mm - 0.34 * mm, 3)
    zc = -6.0 * mm
    coil = ss.Coil([(0, 0, zc, float(r), 1.0) for r in radii] * 2, ("solid", 0.3e-3), shield_z=zc - 3.175 * mm, name="published")
    b1_axis = float(coil.b1(np.array([[0, 0, 0.0]]))[0, 2])
    b0 = f0 / hm.GBAR
    q = 2 * math.pi * f0 * l_coil / r_coil
    pulses = {}
    n0 = 4 * ss.KB * (t_room + t_pre) * r_coil
    m0 = ss.m0_per_tesla(t_room)
    n = 60000 if quick else 500000
    tau_pre = gx_len + 50e-6                       # encoding period: the longest gradient pulse plus switching (assumed 50 us)

    def shot(radius, shaped=True, pre=True, t_acq=2 * t180, t_exc=t90, t_ref=t180, b1_scale=1.0):
        key = (shaped, round(t_exc * 1e9), round(t_ref * 1e9))
        if key not in pulses:
            rr_ = t_exc / t_ref
            pulses[key] = bs.Pulses(round(2 * 0.5 * q / (2 * math.pi * f0) / t_ref, 4) if shaped else 0.0, eps=-2 * rr_ / math.pi, ratio90=rr_, smax=3.0)
        pu = pulses[key]
        u = hm._r3(n, SEED)
        rr, ph = radius * np.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
        z = (u[:, 2] - 0.5) * 3 * mm
        p = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1)
        vol = math.pi * radius**2 * 3 * mm / n
        b1 = coil.b1(p)
        b1p = np.hypot(b1[:, 1], b1[:, 2])         # B0 along x: the part of B1 across it
        sp = dict(dw=hm.GAMMA * g0 * z, s=b1_scale * b1p * i_rf / (2 * math.pi / (hm.GAMMA * t_ref)), wt=2 * math.pi * f0 * m0 * b0 * b1_scale * b1p * vol,
                  r1=np.full(n, 1 / t2), r2=np.full(n, 1 / t2), dif=np.full(n, dif), gdif=np.full(n, hm.GAMMA * g0))
        keep = np.abs(sp["dw"]) < 7.9 * math.pi / t_ref
        sp = {k: v[keep] for k, v in sp.items()}
        res = bs.run_train(sp, pu, t_ref, te, n_e, tau_pre=tau_pre if pre else 0.0, seed=SEED)
        snr, per_echo, t, s = hm.train_snr(res, t_acq, np.ones(res["f"].size), n0)
        prof = np.abs(res["spec"][:20].mean(0))
        above = np.nonzero(prof >= 0.5 * prof.max())[0]
        fwhm = (res["f"][above[-1]] - res["f"][above[0]]) / (hm.GBAR * g0)
        return dict(snr_matched=snr, snr_plain_sum=float(per_echo.sum() / math.sqrt(n_e)), snr_first_echo=float(per_echo[0]), slice_fwhm_m=float(fwhm))

    out = dict(b1_per_ampere_model=b1_axis, b1_per_ampere_from_pulse=b1_cal, coil_q=q, current_A=i_rf)
    centre, tube = shot(0.5642 * mm), shot(4.5 * mm)
    out["central_1mm2"], out["tube_9mm"] = centre, tube
    out["variants_central_plain_sum"] = dict(rectangular_pulses=shot(0.5642 * mm, shaped=False)["snr_plain_sum"],
                                             no_encoding_period=shot(0.5642 * mm, pre=False)["snr_plain_sum"],
                                             window_100us=shot(0.5642 * mm, t_acq=100e-6)["snr_plain_sum"])
    # which pulse lengths give the most signal?  The paper found 13 and 18 us by a sweep.  Two readings of what that says
    # about B1: the 18 us pulse is a 180 degree pulse (B1 of the coil model), or the 13 us pulse is a 90 degree pulse
    # (B1 lower by 18 / 26).
    sweep = {}
    for name, sc in (("18 us is 180 degrees (coil model)", 1.0), ("13 us is 90 degrees", t180 / (2 * t90))):
        grid = {f"{te_ * 1e6:.0f}/{tr_ * 1e6:.0f}": shot(0.5642 * mm, t_exc=te_, t_ref=tr_, b1_scale=sc, t_acq=36e-6)["snr_plain_sum"]
                for te_ in ((13e-6,) if quick else (7e-6, 9e-6, 11e-6, 13e-6, 16e-6, 19e-6)) for tr_ in ((18e-6,) if quick else (13e-6, 18e-6, 22e-6, 26e-6))}
        best = max(grid, key=grid.get)
        sweep[name] = dict(b1_scale=sc, snr_per_mm2_and_shot=grid, best=best, published_over_best=grid["13/18"] / grid[best])
    out["pulse_length_sweep"] = sweep
    dens = dict(centre=centre["snr_plain_sum"], tube_mean=tube["snr_plain_sum"] / (math.pi * 4.5**2),       # per mm2 of slice and shot
                centre_if_13us_is_90_degrees=sweep["13 us is 90 degrees"]["snr_per_mm2_and_shot"]["13/18"])
    out["snr_per_mm2_and_shot"] = dens
    readings = {"25 mm field of view (pixel 0.61 mm)": 25.0, "0.33 mm pixel (field of view 13.5 mm)": 13.5}
    out["image_snr_per_scan"] = {k: {w: d * fov**2 / n_px for w, d in dens.items()} for k, fov in readings.items()}
    out["reported_snr_per_scan"] = 10.0
    out["reported_if_noise_was_a_magnitude_background"] = 10.0 * 0.655
    # encoding moment of the published x gradient winding: two solenoids of rectangular turns beside the RF coil
    # (Table 2: a 13.91, b 0.61, c 20.73, f 12 mm; board 3.175 mm below 0.8 mm: which letter is which dimension was
    # read from the text, not from the figure)
    sep, pitch, length, width, top, thick, hgt = 13.91 * mm, 0.61 * mm, 20.73 * mm, 12 * mm, -0.8 * mm, 3.175 * mm, 6 * mm
    turns = int(round(length / pitch))
    a, b = [], []
    for k in range(turns):
        zz = (k - (turns - 1) / 2) * pitch
        for sgn in (1, -1):
            x1, x2 = sgn * sep / 2, sgn * (sep / 2 + width)
            c = [(x1, top, zz), (x2, top, zz), (x2, top - thick, zz), (x1, top - thick, zz)]      # mirrored: the two solenoids oppose
            for i in range(4):
                a.append(c[i])
                b.append(c[(i + 1) % 4])
    e = 0.25 * mm
    fld = bs.segment_field(np.array([[e, hgt, 0.0], [-e, hgt, 0.0]]), np.array(a), np.array(b))
    gx = abs(fld[0, 2] - fld[1, 2]) / (2 * e)
    pixel = 1.0 / (2 * hm.GBAR * gx * i_grad * gx_len)
    out["gradient"] = dict(efficiency_T_per_m_per_A=float(gx), turns_per_solenoid=turns, pixel_m=float(pixel), field_of_view_m=float(pixel * n_px))
    return out


# =============================================================================================== part: snr
def _stations(h, coil_src, p_avg, variant, n, lf=1.0, seed=SEED, t_pre=None):
    rows = []
    for d in DEPTHS:
        cv = hm.coil_values(d, coil_src, h)
        try:
            pr = hm.protocol(h, d, cv, p_avg, variant, length_factor=lf, t_pre=t_pre)
        except RuntimeError:
            rows.append(None)
            continue
        key = (id(h), coil_src, variant, round(pr["t180"] * 1e10), round(pr["te"] * 1e9), pr["n_echo"], round(pr["tr"] * 1e6), n, pr["t_pre"])
        if key not in _SIM:
            r = hm.simulate_window(h, pr, cv, pr["t_pre"], n, seed=seed)
            fl = hm.simulate_window(h, pr, cv, pr["t_pre"], max(n // 4, 20000), seed=seed, tissue="fluid")
            k = np.arange(1, pr["n_echo"] + 1) * pr["te"]
            sel = slice(2, max(8, pr["n_echo"] // 2))
            _SIM[key] = dict(snr=r["snr_rt_s"], mz=r["mz"], decay_muscle=float(-1 / np.polyfit(k[sel], np.log(r["per_echo"][sel]), 1)[0]),
                             decay_fluid=float(-1 / np.polyfit(k[sel], np.log(fl["per_echo"][sel]), 1)[0]))
        s = _SIM[key]
        rows.append(dict(depth=d, f0=pr["f0"], t180=pr["t180"], t180_floor=pr["t180_floor"], te=pr["te"], n_echo=pr["n_echo"], tr=pr["tr"], t_acq=pr["t_acq"],
                         dead=pr["t_dead"], p_avg=pr["p_avg"], p_peak=pr["p_peak"], i_peak=pr["i_peak"], gradient=pr["gradient"], g_te=pr["gradient"] * pr["te"],
                         q=pr["q"], snr_calculator=pr["snr_calculator"], snr=s["snr"], snr_derated=s["snr"] * DERATE, mz=s["mz"], decay_muscle_s=s["decay_muscle"],
                         decay_fluid_s=s["decay_fluid"], fluid_over_muscle=s["decay_fluid"] / s["decay_muscle"]))
    return rows


_SIM = {}


def part_snr(quick: bool) -> dict:
    n = 50000 if quick else 300000
    h = head()
    src = coil_source()
    out = dict(coil_source=src, power_limits_W=POWER, nominal={}, basis_coil={}, as_built={}, pulse_length={}, basis_table=[])
    builds = (hm.BUILD1, hm.BUILD2) if hm.UP["S04"] is not None else (hm.BUILD1,)
    for variant in builds:
        for p in POWER:
            out["nominal"][f"{variant}|{p:g}"] = _stations(h, src, p, variant, n)
            log(f"  nominal, {variant}, {p:g} W: " + " / ".join("%.2f" % r["snr_derated"] for r in out["nominal"][f"{variant}|{p:g}"] if r))
    out["basis_coil"][f"{hm.BUILD1}|{P_BASIS:g}"] = _stations(h, "basis", P_BASIS, hm.BUILD1, n)
    # with the simulated receiver (S04) instead of the noise budget of the basis
    if hm.UP["S04"] is not None:
        rows = []
        for d in DEPTHS:
            cv = hm.coil_values(d, src, h)
            pr = hm.protocol(h, d, cv, P_BASIS, hm.BUILD1, t_pre=hm.s04_station(d)["t_rx"])
            rows.append(dict(depth=d, t_rx=pr["t_pre"], snr=hm.simulate_window(h, pr, cv, pr["t_pre"], n, seed=SEED)["snr_rt_s"]))
        out["simulated_receiver"] = rows
    # the sequence table of the basis as it is written, with the coil of the basis and with the solved coil
    for i, d in enumerate(DEPTHS):
        row = dict(depth=d)
        for s in dict.fromkeys(("basis", src)):
            cv = hm.coil_values(d, s, h)
            pr = hm.basis_protocol(h, i, cv)
            row[s] = dict(snr=hm.simulate_window(h, pr, cv, T_PRE, n, seed=SEED)["snr_rt_s"], p_avg=pr["p_avg"], i_peak=2 * math.pi / (hm.GAMMA * pr["b1"] * pr["t180"]))
        out["basis_table"].append(row)
    # pulse length: longer pulses than the shortest allowed one (REQ-RFC-010)
    for lf in (1.0, 1.09, 1.19, 1.4) if not quick else (1.0, 1.19):
        out["pulse_length"][f"{lf:g}"] = _stations(h, src, P_BASIS, hm.BUILD1, n, lf=lf)
    # plates as built (S01): the frequency of every station is retuned to the plate, the coil is the same
    n_plates = 2 if quick else 8
    for cls in CLASSES:
        plates = []
        for k in range(n_plates):
            hb = hm.Head(hm.as_built_plate(k, cls))
            dev = [dict(b0=float(hb.axis_f(d)[0] / h.axis_f(d)[0] - 1), gradient=hb.axis_gradient(d) / h.axis_gradient(d) - 1) for d in DEPTHS]
            rows = {f"{p:g}": _stations(hb, src, p, hm.BUILD1, n) for p in POWER}
            plates.append(dict(index=k, deviation=dev, rows=rows))
            log(f"  as built ({cls}) plate {k}: " + " / ".join("%.2f" % r["snr_derated"] for r in rows[f"{P_BASIS:g}"] if r))
        out["as_built"][cls] = plates
    return out


# =============================================================================================== part: slice
def part_slice(quick: bool) -> dict:
    h = head()
    src = coil_source()
    n_w, n_box, n_ax = (40000, 400000, 60000) if quick else (200000, 4000000, 300000)
    nz, nr, dz, dr = 140, 84, 0.1 * mm, 0.5 * mm
    out = []
    for d in DEPTHS:
        cv = hm.coil_values(d, src, h)
        pr = hm.protocol(h, d, cv, P_BASIS)
        filt, n0, win = hm.station_filter(h, pr, cv, n_w, seed=SEED)
        reg = hm.slab(d)
        z_lo = reg["z0"]

        def bins(p, idx, z_lo=z_lo):
            iz = np.floor((p[:, 2] - z_lo) / dz).astype(int)
            ir = np.floor(np.hypot(p[:, 0], p[:, 1]) / dr).astype(int)
            return np.where((iz >= 0) & (iz < nz) & (ir < nr), iz * nr + ir, -1)
        res = hm.run_region(h, pr, cv, reg, "muscle", n_box, seed=SEED, bins=bins, n_bin=nz * nr, filt=filt, group=np.zeros(pr["n_echo"], int))
        sig = np.maximum(res["binned"][0].real.reshape(nz, nr), 0.0)
        cz = np.cumsum(sig.sum(1)) / sig.sum()
        zc = z_lo + (np.arange(nz) + 1) * dz
        z10, z50, z90 = (float(np.interp(v, cz, zc)) for v in (0.1, 0.5, 0.9))
        cr = np.cumsum(sig.sum(0)) / sig.sum()
        rc = (np.arange(nr) + 1) * dr
        r50, r80, r90 = (float(np.interp(v, cr, rc)) for v in (0.5, 0.8, 0.9))
        fov = [float(v) for v in B["grad_lateral_field_of_view_m"]]
        # on the axis: a pencil of 0.4 mm radius, bins of 20 um
        dz_a, nz_a = 0.02 * mm, 250
        pen = dict(radius=0.4 * mm, z0=d - 2.5 * mm, z1=d + 2.5 * mm)
        ra = hm.run_region(h, pr, cv, pen, "muscle", n_ax, seed=SEED, bins=lambda p, idx, d=d: np.clip(np.floor((p[:, 2] - d + 2.5 * mm) / dz_a).astype(int), 0, nz_a - 1),
                           n_bin=nz_a, filt=filt, group=np.zeros(pr["n_echo"], int), band=7.9)
        prof = ndimage.uniform_filter1d(np.maximum(ra["binned"][0].real, 0.0), 3)
        above = np.nonzero(prof >= 0.5 * prof.max())[0]
        fw_sig = (above[-1] - above[0] + 1) * dz_a
        # excitation alone (what a thin sample moved through the slice shows at the echo peak, no matched filter)
        rb = hm.run_region(h, pr, cv, pen, "muscle", n_ax, seed=SEED, bins=lambda p, idx, d=d: np.clip(np.floor((p[:, 2] - d + 2.5 * mm) / dz_a).astype(int), 0, nz_a - 1),
                           n_bin=nz_a, filt=np.ones(256), group=np.zeros(pr["n_echo"], int), band=7.9)
        prof_b = ndimage.uniform_filter1d(np.abs(rb["binned"][0]), 3)
        above_b = np.nonzero(prof_b >= 0.5 * prof_b.max())[0]
        out.append(dict(depth=d, t180=pr["t180"], extent_10_90_m=z90 - z10, z10=z10, z50=z50, z90=z90, r50=r50, r80=r80, r90=r90,
                        share_inside_fov=[float(np.interp(0.5 * f, rc, cr)) for f in fov], snr_slab_over_window=float(sig.sum() / np.sum(np.abs(
                            hm.run_region(h, pr, cv, hm.window_region(d), "muscle", n_w, seed=SEED, bins=lambda p, idx: np.zeros(len(p), int), n_bin=1, filt=filt,
                                          group=np.zeros(pr["n_echo"], int), band=7.9)["binned"][0].real))),
                        fwhm_axis_matched_m=float(fw_sig), fwhm_axis_echo_peak_m=float((above_b[-1] - above_b[0] + 1) * dz_a),
                        fwhm_bandwidth_Hz=float(fw_sig * pr["gradient"] * hm.GBAR),
                        profile_z_m=(np.arange(nz_a) + 0.5) * dz_a - 2.5 * mm, profile=prof / prof.max(), depth_profile_z_m=zc, depth_profile=sig.sum(1) / sig.sum(1).max(),
                        radial_r_m=rc, radial_cumulative=cr))
        log(f"  slice {d * 1e3:.0f} mm: extent {1e3 * (z90 - z10):.2f} mm, r80 {r80 * 1e3:.1f} mm, FWHM on axis {fw_sig * 1e3:.2f} mm")
    return dict(stations=out)


# =============================================================================================== part: profile
PHANTOMS = {"thin fat (2 mm)": dict(skin=1.5 * mm, fat=2 * mm), "fat 5 mm, fluid layer 2 mm at 12 mm": dict(skin=1.5 * mm, fat=5 * mm, fluid=(12 * mm, 2 * mm)),
            "thick fat (9 mm)": dict(skin=1.5 * mm, fat=9 * mm), "muscle only": dict(skin=0.0, fat=0.0)}


def part_profile(quick: bool) -> dict:
    h = head()
    src = coil_source()
    n_w, n_box = (30000, 150000) if quick else (150000, 1500000)
    stations = [4 * mm, 10 * mm, 16 * mm] if quick else [z * mm for z in range(4, 19)]
    n_g = 8
    out = dict(stations_m=stations, phantoms={}, protocol=[])
    for name, ph in PHANTOMS.items():
        out["phantoms"][name] = dict(layers=ph, rows=[])
    for d in stations:
        cv = hm.coil_values(d, src, h)
        pr = hm.protocol(h, d, cv, P_BASIS)
        filt, n0, win = hm.station_filter(h, pr, cv, n_w, seed=SEED)
        group = np.minimum(np.arange(pr["n_echo"]) * n_g // pr["n_echo"], n_g - 1)
        m_g = np.bincount(group, minlength=n_g)
        t_g = np.array([np.mean((np.nonzero(group == g)[0] + 1)) for g in range(n_g)]) * pr["te"]
        out["protocol"].append(dict(depth=d, f0=pr["f0"], t180=pr["t180"], te=pr["te"], n_echo=pr["n_echo"], tr=pr["tr"], p_avg=pr["p_avg"], i_peak=pr["i_peak"],
                                    window_snr=win["snr_rt_s"]))
        for name, ph in PHANTOMS.items():
            res = hm.run_region(h, pr, cv, hm.slab(d), hm.layered(**ph), n_box, seed=SEED, bins=lambda p, idx: idx, n_bin=4, filt=filt, group=group)
            sig = res["binned"].real / math.sqrt(n0)                 # (group, tissue), noise variance of a group = its echo count
            tot = sig.sum(1)
            snr_shot = float(np.sqrt(np.sum(tot**2 / m_g)))          # train weighted by its own decay
            early, late = tot[:3].sum() / m_g[:3].sum(), tot[5:].sum() / m_g[5:].sum()
            t2 = float((t_g[5:].mean() - t_g[:3].mean()) / math.log(max(early / max(late, 1e-12), 1.0000001)))
            amp = float(np.exp(np.polyval(np.polyfit(t_g[:4], np.log(np.maximum(tot[:4] / m_g[:4], 1e-12)), 1), 0.0)))
            out["phantoms"][name]["rows"].append(dict(depth=d, snr_rt_s=snr_shot / math.sqrt(pr["tr"]), amplitude=amp, decay_s=t2,
                                                      share={hm.NAMES[i]: float(sig[:, i].sum() / tot.sum()) for i in range(4)},
                                                      share_first_echoes={hm.NAMES[i]: float(sig[0, i] / tot[0]) for i in range(4)},
                                                      curve=tot / m_g, t_s=t_g))
        log(f"  profile station {d * 1e3:.0f} mm done")
    return out


# =============================================================================================== part: image
INCLUSION = (6 * mm, 10 * mm, 2.5 * mm)         # fluid cylinder along y: x, depth, radius
IMAGE_PHANTOM = dict(skin=1.5 * mm, fat=3 * mm, inclusion=INCLUSION)


def _acquire(h, stations, f_rf, src, n_w, n_box, tau_pre, n_xi, d_xi):
    """Signal per bin of the encoded coordinate (the field of the Gx winding along B0 over its gradient on the axis), for the
    two initial phases, split into the inclusion and the rest."""
    rows = []
    for d, f in zip(stations, f_rf):
        cv = hm.coil_values(d, src, h)
        pr = hm.protocol(h, d, cv, P_BASIS)
        pr = dict(pr, f0=float(f))
        filt, n0, win = hm.station_filter(h, pr, cv, n_w, seed=SEED)
        g_ax = h.gx_efficiency(d)
        i_w = hm.NAMES.index("fluid")

        def bins(p, idx, g_ax=g_ax):
            j = np.floor(h.x_encoded(p) / g_ax / d_xi + n_xi / 2).astype(int)
            return np.where((j >= 0) & (j < n_xi), j + n_xi * (idx == i_w), -1)
        obj = []
        for ph0 in (0.0, 0.5 * math.pi):
            res = hm.run_region(h, pr, cv, hm.slab(d), hm.layered(**IMAGE_PHANTOM), n_box, seed=SEED, bins=bins, n_bin=2 * n_xi, filt=filt,
                                group=np.zeros(pr["n_echo"], int), phase0=ph0, tau_pre=tau_pre, f_rf=float(f))
            obj.append(res["binned"][0] / math.sqrt(n0 * pr["n_echo"]))      # unit noise per real component and shot
        rows.append(dict(depth=d, f_rf=float(f), g_ax=g_ax, tr=pr["tr"], n_echo=pr["n_echo"], c=obj[0], s=obj[1], window_snr_shot=win["snr_shot"]))
        log(f"  image station {d * 1e3:.1f} mm done")
    return rows


def _reconstruct(rows, n_xi, d_xi, fov, t_pulse, i_max):
    """Phase-encoded profiles of every station: (stations, pixels) for the whole object and for the inclusion alone."""
    xi = (np.arange(n_xi) + 0.5 - n_xi / 2) * d_xi
    img, inc, info = [], [], []
    for r in rows:
        k_max = hm.GBAR * r["g_ax"] * i_max * t_pulse                 # 1/m at the largest current
        n_pe = int(min(24, 2 * math.floor(k_max * fov)))
        k = (np.arange(n_pe) - n_pe // 2) / fov
        x = (np.arange(24) - 12) * fov / 24
        obj = r["c"] - 1j * r["s"]                                    # the two parts of the acquisition combined
        ker = np.exp(2j * np.pi * k[:, None] * xi[None, :])
        back = np.exp(-2j * np.pi * k[None, :] * x[:, None]) / n_pe
        whole = obj[:n_xi] + obj[n_xi:]
        img.append((back @ (ker @ whole)).real)
        inc.append((back @ (ker @ obj[n_xi:])).real)
        info.append(dict(depth=r["depth"], phase_steps=n_pe, pixel_m=fov / n_pe, current_A=(n_pe // 2) / fov / (hm.GBAR * r["g_ax"] * t_pulse),
                         noise_per_pixel=1.0 / math.sqrt(n_pe), shots=4 * n_pe, time_s=4 * n_pe * r["tr"],
                         other_phase_over_cpmg_phase=float(np.abs(np.sum(r["s"])) / np.abs(np.sum(r["c"])))))
    return np.array(img), np.array(inc), info


def _to_space(img, stations, fov, h_map, scale, f_rf, xg, zg):
    """Image on true coordinates (x, z) of the plane y = 0 with the field map h_map (frequencies times scale)."""
    gx_, gz_ = np.meshgrid(xg, zg, indexing="ij")
    p = np.stack([gx_.ravel(), 0 * gx_.ravel(), gz_.ravel()], 1)
    f = h_map.f(p) * scale
    order = np.argsort(f_rf)
    row = np.interp(f, np.asarray(f_rf)[order], np.arange(len(stations))[order], left=-1, right=-1)
    g_row = np.interp(row, np.arange(len(stations)), [h_map.gx_efficiency(d) for d in stations])
    col = h_map.x_encoded(p) / g_row / (fov / 24) + 12
    out = ndimage.map_coordinates(img, np.stack([row, col]), order=1, mode="constant", cval=0.0)
    out[row < 0] = 0.0
    return out.reshape(gx_.shape)


def _centroid(a, xg, zg):
    a = np.maximum(a, 0.0)
    a = np.where(a >= 0.3 * a.max(), a, 0.0)
    return float((a.sum(1) @ xg) / a.sum()), float((a.sum(0) @ zg) / a.sum())


def part_image(quick: bool) -> dict:
    h = head()
    src = coil_source()
    n_w, n_box = (30000, 150000) if quick else (150000, 1500000)
    stations = [z * mm for z in ((8, 10, 12) if quick else np.arange(5.0, 16.01, 1.0))]
    fov = float(B["grad_lateral_field_of_view_m"][1])
    t_pulse, i_max = float(B["grad_pulse_length_s"]), float(B["grad_current_operating_max_A"])
    wait = 100e-6                                                    # no pulse within 100 us of a gradient edge (S05)
    tau_pre = t_pulse + 2 * float(B["grad_rise_time_max_s"]) + wait + 20e-6
    n_xi, d_xi = 320, 0.25 * mm
    xg, zg = np.arange(-15 * mm, 15.01 * mm, 0.25 * mm), np.arange(3 * mm, 18.01 * mm, 0.25 * mm)
    out = dict(stations_m=stations, field_of_view_m=fov, tau_pre_s=tau_pre, inclusion=INCLUSION, phantom=IMAGE_PHANTOM)
    f_nom = [float(h.axis_f(d)[0]) for d in stations]
    rows = _acquire(h, stations, f_nom, src, n_w, n_box, tau_pre, n_xi, d_xi)
    img, inc, info = _reconstruct(rows, n_xi, d_xi, fov, t_pulse, i_max)
    out["stations"] = info
    out["image_raw"], out["x_raw_m"] = img, (np.arange(24) - 12) * fov / 24
    naive = _to_space_naive(img, stations, fov, xg, zg)
    naive_inc = _to_space_naive(inc, stations, fov, xg, zg)
    corr = _to_space(img, stations, fov, h, 1.0, f_nom, xg, zg)
    corr_inc = _to_space(inc, stations, fov, h, 1.0, f_nom, xg, zg)
    out.update(xg=xg, zg=zg, image_naive=naive, image_corrected=corr, centroid_naive=_centroid(naive_inc, xg, zg), centroid_corrected=_centroid(corr_inc, xg, zg))
    # widths of the inclusion in the corrected image
    cx, cz = out["centroid_corrected"]
    px, pz = corr_inc[:, int(np.argmin(np.abs(zg - cz)))], corr_inc[int(np.argmin(np.abs(xg - cx))), :]
    out["inclusion_fwhm_m"] = [float(np.sum(px >= 0.5 * px.max()) * 0.25 * mm), float(np.sum(pz >= 0.5 * pz.max()) * 0.25 * mm)]
    # muscle pixel: signal over noise for one pass of the scan, at x = -6 mm in the stations inside muscle
    j = int(np.argmin(np.abs(out["x_raw_m"] + 6 * mm)))
    out["pixel_snr_per_pass"] = [dict(depth=r["depth"], snr=float(img[i, j] / info[i]["noise_per_pixel"] * DERATE), time_s=info[i]["time_s"])
                                 for i, r in enumerate(rows)]
    # the map is wrong: the plate is one as built, the reconstruction uses the nominal map with one fitted scale factor
    wrong = {}
    for cls in CLASSES[:1] if quick else CLASSES:
        cand = [(max(abs(_axis_gradient(hm.as_built_plate(k, cls), d) / h.axis_gradient(d) - 1) for d in (5 * mm, 10 * mm)), k)
                for k in range(2 if quick else 8)]
        _, k = max(cand)
        hb = hm.Head(hm.as_built_plate(k, cls))
        scale = float(np.mean([hb.axis_f(d)[0] / h.axis_f(d)[0] for d in stations]))
        f_b = [f * scale for f in f_nom]                              # the operator sets the frequency from the scaled nominal map
        rb = _acquire(hb, stations, f_b, src, n_w, n_box, tau_pre, n_xi, d_xi)
        ib, incb, _ = _reconstruct(rb, n_xi, d_xi, fov, t_pulse, i_max)
        c_wrong = _centroid(_to_space(incb, stations, fov, h, scale, f_b, xg, zg), xg, zg)
        c_right = _centroid(_to_space(incb, stations, fov, hb, 1.0, f_b, xg, zg), xg, zg)
        # depth error of the scaled nominal map over the field of view at 10 mm (geometry alone)
        xs = np.linspace(-0.5 * fov, 0.5 * fov, 25)
        pts = np.stack([xs, 0 * xs, np.full_like(xs, 10 * mm)], 1)
        dz_err = (hb.f(pts) - h.f(pts) * scale) / (hm.GBAR * h.grad(pts)[:, 2])
        wrong[cls] = dict(plate=k, scale=scale, centroid_nominal_scaled_map=c_wrong, centroid_own_map=c_right,
                          depth_error_in_fov_at_10mm_max_m=float(np.max(np.abs(dz_err))), depth_error_in_fov_at_10mm_rms_m=float(np.sqrt(np.mean(dz_err**2))),
                          gradient_deviation=[hb.axis_gradient(d) / h.axis_gradient(d) - 1 for d in DEPTHS])
        log(f"  image with the plate as built ({cls}, plate {k}) done")
    out["wrong_map"] = wrong
    # warp of the slice that the map removes (y = 0 plane and x = 0 plane), nominal plate
    warp = {}
    for d in DEPTHS:
        f0 = h.axis_f(d)[0]
        g = h.axis_gradient(d)
        pts = np.array([[10 * mm, 0, d], [0, 10 * mm, d], [15 * mm, 0, d]])
        df = h.f(pts) - f0
        warp[f"{d * 1e3:.0f}"] = dict(shift_Hz_x10=float(df[0]), shift_Hz_y10=float(df[1]), depth_warp_x10_m=float(df[0] / (hm.GBAR * g)),
                                     depth_warp_y10_m=float(df[1] / (hm.GBAR * g)), depth_warp_x15_m=float(df[2] / (hm.GBAR * g)))
    out["warp"] = warp
    # encoding field of the Gx winding: what the spins see is the change of |B0 + b|, that is b along the local direction of B0
    gb = hm.gradboard
    ga, gbb = gb.segments(gb.gx_paths(-float(B["grad_board_behind_skin_m"])))
    enc = []
    for d in DEPTHS:
        e = 0.5 * mm
        pts = np.array([[e, 0, d], [-e, 0, d]])
        b0v = bs.cuboid_field(pts, *h.plate)
        bg = gb.b_segments(pts, ga, gbb)
        cur = 1.0
        tot = np.linalg.norm(b0v + cur * bg, axis=1) - np.linalg.norm(b0v, axis=1)
        enc.append(dict(depth=d, from_total_field=float((tot[0] - tot[1]) / (2 * e * cur)), projection_map=h.gx_efficiency(d),
                        bx_only=float(gb.gradient_on_axis(gb.gx_paths(-float(B["grad_board_behind_skin_m"])), d, 0)),
                        bz_on_axis_T_per_A=float(gb.b_segments(np.array([[0.0, 0, d]]), ga, gbb)[0, 2]),
                        b0_tilt_per_m=float((b0v[0, 2] / b0v[0, 0] - b0v[1, 2] / b0v[1, 0]) / (2 * e))))
    out["encoding_gradient"] = enc
    return out


def _axis_gradient(plate, depth: float) -> float:
    e = 0.05 * mm
    b = np.linalg.norm(bs.cuboid_field(np.array([[0, 0, depth - e], [0, 0, depth + e]]), *plate), axis=1)
    return float(abs(b[1] - b[0]) / (2 * e))


def _to_space_naive(img, stations, fov, xg, zg):
    """Image on (x, z) taking the station depth for z and the encoded coordinate for x."""
    gx_, gz_ = np.meshgrid(xg, zg, indexing="ij")
    row = np.interp(gz_.ravel(), stations, np.arange(len(stations)), left=-1, right=-1)
    out = ndimage.map_coordinates(img, np.stack([row, gx_.ravel() / (fov / 24) + 12]), order=1, mode="constant", cval=0.0)
    out[row < 0] = 0.0
    return out.reshape(gx_.shape)


# =============================================================================================== figures
def figures(res: dict, rec: Record) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(HERE / name, dpi=110)
        plt.close(fig)
        rec.figure(name)

    c = res["checks"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(c["spectrum"]["delta"], c["spectrum"]["ref"], "k-", label="closed form: projection on the cycle axis")
    ax[0].plot(c["spectrum"]["delta"], c["spectrum"]["sim"], "r.", ms=4, label="simulator, mean of echoes 25 to 40")
    ax[0].set_xlabel("offset / nominal nutation frequency")
    ax[0].set_ylabel("asymptotic echo per isochromat")
    ax[0].legend(fontsize=7)
    d = [r["depth"] * 1e3 for r in c["calculator"]]
    ax[1].semilogy(d, B["perf_snr_per_root_second_model"], "ks-", label="design basis (calculator x tank factor)")
    ax[1].semilogy(d, [r["tank"] for r in c["calculator"]], "ro--", label="explicit simulation, same protocol")
    ax[1].semilogy(d, B["perf_snr_per_root_second_rectangular_pulses_model"], "k^:", label="basis, rectangular pulses")
    ax[1].semilogy(d, [r["rect"] for r in c["calculator"]], "bo:", label="explicit, rectangular pulses")
    ax[1].set_xlabel("depth (mm)")
    ax[1].set_ylabel("SNR per root second, window")
    ax[1].legend(fontsize=7)
    save(fig, "fig_checks.png")

    s = res["snr"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    acc = B["perf_snr_per_root_second_acceptance_min"]
    for a, variant, ttl in ((ax[0], hm.BUILD1, "build 1 (passive ring-down)"), (ax[1], hm.BUILD2, "build 2 (damped)")):
        for p, col in zip(POWER, ("C0", "C1", "C3")):
            rows = s["nominal"].get(f"{variant}|{p:g}")
            if rows:
                a.plot([r["depth"] * 1e3 for r in rows if r], [r["snr_derated"] / acc[i] for i, r in enumerate(rows) if r], "o-", color=col, label=f"nominal plate, {p:g} W")
        if variant == hm.BUILD1:
            for cls, mk in zip(CLASSES, ("x", "+")):
                for pl in s["as_built"].get(cls, []):
                    rows = pl["rows"][f"{POWER[-1]:g}"]
                    a.plot([r["depth"] * 1e3 + (0.25 if mk == "x" else -0.25) for r in rows if r], [r["snr_derated"] / acc[i] for i, r in enumerate(rows) if r], mk,
                           color="0.4", ms=5)
            a.plot([], [], "x", color="0.4", label=f"plates as bought, {POWER[-1]:g} W")
            a.plot([], [], "+", color="0.4", label=f"sorted and placed, {POWER[-1]:g} W")
        a.axhline(1.0, color="k", lw=0.8)
        a.set_title(ttl, fontsize=9)
        a.set_xlabel("depth (mm)")
        a.set_ylabel("derated SNR / acceptance value of build 1")
        a.legend(fontsize=7)
    save(fig, "fig_snr_power.png")

    sl = res["slice"]["stations"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for r in sl:
        lab = f"{r['depth'] * 1e3:.0f} mm"
        ax[0].plot(np.array(r["profile_z_m"]) * 1e3, r["profile"], label=lab)
        ax[1].plot((np.array(r["depth_profile_z_m"]) - r["depth"]) * 1e3, r["depth_profile"], label=lab)
        ax[2].plot(np.array(r["radial_r_m"]) * 1e3, r["radial_cumulative"], label=lab)
    ax[0].set_xlabel("depth on the axis, from the station (mm)")
    ax[0].set_ylabel("matched-filter signal (pencil on the axis)")
    ax[1].set_xlabel("depth from the station (mm)")
    ax[1].set_ylabel("signal of a wide muscle slab")
    ax[2].set_xlabel("radius (mm)")
    ax[2].set_ylabel("share of the slab signal inside")
    for v in B["grad_lateral_field_of_view_m"]:
        ax[2].axvline(0.5e3 * v, color="k", lw=0.6, ls=":")
    for a in ax:
        a.legend(fontsize=7)
    save(fig, "fig_slice.png")

    pf = res["profile"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for name, ph in pf["phantoms"].items():
        z = [r["depth"] * 1e3 for r in ph["rows"]]
        ref = pf["phantoms"]["muscle only"]["rows"]
        ax[0].plot(z, [r["amplitude"] / q["amplitude"] for r, q in zip(ph["rows"], ref)], "o-", ms=3, label=name)
        ax[1].plot(z, [r["decay_s"] * 1e3 for r in ph["rows"]], "o-", ms=3, label=name)
        ax[2].plot(z, [r["share"]["fluid"] + r["share"]["fat"] for r in ph["rows"]], "o-", ms=3, label=name)
    ax[0].set_ylabel("amplitude / muscle-only phantom")
    ax[1].set_ylabel("decay time of the train (ms)")
    ax[2].set_ylabel("true share of fat and fluid in the train signal")
    for a in ax:
        a.set_xlabel("station depth (mm)")
        a.legend(fontsize=6)
    save(fig, "fig_profile.png")

    im = res["image"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ext = [im["xg"][0] * 1e3, im["xg"][-1] * 1e3, im["zg"][-1] * 1e3, im["zg"][0] * 1e3]
    for a, key, ttl in ((ax[0], "image_naive", "station depth and encoded coordinate"), (ax[1], "image_corrected", "reconstructed with the field map")):
        a.imshow(np.array(im[key]).T, extent=ext, aspect="equal", cmap="gray")
        th = np.linspace(0, 2 * np.pi, 80)
        a.plot((INCLUSION[0] + INCLUSION[2] * np.cos(th)) * 1e3, (INCLUSION[1] + INCLUSION[2] * np.sin(th)) * 1e3, "r-", lw=0.8)
        a.axhline(1.5, color="c", lw=0.5)
        a.axhline(4.5, color="c", lw=0.5)
        a.set_title(ttl, fontsize=9)
        a.set_xlabel("x (mm)")
        a.set_ylabel("depth (mm)")
    save(fig, "fig_image.png")


# =============================================================================================== record
def write_record(res: dict, rt: dict, quick: bool, runtime: float) -> int:
    rec = Record("S02", "End-to-end virtual scans of the imaging head (explicit Bloch simulation)", __file__, quick=quick, seed=SEED, package="vp-scan")
    rec.solver("blochsim (this folder): isochromats, quaternion pulse tables, exact relaxation, random-walk diffusion", "1")
    c, sen, snr, sl, pf, im = (res[k] for k in ("checks", "sensor", "snr", "slice", "profile", "image"))
    src = snr["coil_source"]
    acc = [float(v) for v in B["perf_snr_per_root_second_acceptance_min"]]
    mmd = [f"{d * 1e3:.0f} mm" for d in DEPTHS]

    # ---- inputs
    rec.input("coil resistance, inductance and B1 per ampere", src, "studies/validation/S03_rf_coil_fields/results.json (solved conductors)" if src == "S03"
              else "design basis (no merged record of S03)")
    rec.input("dead time after a pulse, pulse length, receiver noise", "S04" if hm.UP["S04"] else "basis",
              "studies/validation/S04_txrx_chain/results.json: variants '%s' (build 1) and '%s' (build 2)" % (hm.BUILD1, hm.BUILD2) if hm.UP["S04"]
              else "design basis (no merged record of S04)")
    rec.input("plates as built", "sampler and magnet-material solver of S01, classes %s, %d plates each" % (", ".join(CLASSES), len(snr["as_built"][CLASSES[0]])),
              "studies/validation/S01_plate_as_built/run.py and platelib.py")
    rec.input("average RF power limits compared (W)", POWER, "rf_average_power_limit_W, rf_average_power_limit_long_session_W of the basis, and 0.55 W "
              "(what the hollow front holds at 41 C according to S09 of package vp-env, not merged here)")
    rec.input("tissues", {k: {a: b for a, b in v.items() if a != "t1_ab"} for k, v in hm.TISSUES.items()},
              "tissue table of the imaging calculator (studies/design_basis/imaging/sslib.py); free fluid as in S04 (T2 0.5 s, D 2.7e-9 m2/s)")
    rec.input("tail of the transmit pulse in the damped build", 1.0 / B["rf_q_damping_factor_min"], "engineering estimate: the damper cuts the ring-down "
              "time constant by rf_q_damping_factor_min; S04 used the passive pulse shape for both builds")
    rec.input("published sensor", "7.93 MHz, 2.2 T/m, coil 2 x 3 turns of 9 to 13.1 mm, 2 ohm, 534 nH, 63.1 W, pulses 13 and 18 us, echo spacing 200 us, "
              "200 echoes, T2 60 ms, 41 x 41 points, gradient pulses up to 500 us at 10 A, image SNR per scan about 10",
              "Greer, Chen, Mandal, J. Magn. Reson. 308, 106591 (2019), text and tables 1 to 5 of the author manuscript (opened); coil position over the "
              "shield as in studies/design_basis/imaging/s01_validate")
    rec.input("published sensor: what its text does not give", "receiver noise 75 K, acquisition window 36 us, encoding period 550 us, water diffusion "
              "2.1e-9 m2/s, uniform B0 across the slice", "assumptions (the first, second and last as in imaging/s01_validate)")
    rec.input("encoding period ahead of the train (s)", im["tau_pre_s"], "grad_pulse_length_s + 2 grad_rise_time_max_s + 100 us after the last edge (S05) + 20 us")

    # ---- solver checks
    rec.validate("one isochromat, rectangular pulses, T1 and T2: six echoes against the closed-form rotations (largest absolute error)",
                 c["single_isochromat_max_abs_error"], 0.0, 1e-6, "Rodrigues rotation matrices, 15 pairs of offset and B1", relative=False)
    rec.validate("one isochromat on resonance: echo amplitudes against exp(-k tE / T2)", c["t2_decay_max_abs_error"], 0.0, 1e-6, "closed form", relative=False)
    rec.validate("one isochromat on resonance: longitudinal magnetisation at the start of a repetition", c["steady_state_mz"][0], c["steady_state_mz"][1], 1e-6,
                 "closed-form recursion of the train and exponential regrowth")
    for k in range(3):
        rec.validate(f"grossly inhomogeneous field, echo {k + 1} of the CPMG train (sum over all offsets)", c["first_echoes_sim"][k], c["first_echoes_ref"][k], 1e-2,
                     "rotation matrices on the same offsets, independent of the pulse tables")
    rec.validate("grossly inhomogeneous field, asymptotic echo: spectrum of echoes 25 to 40 against the closed form", c["asymptote_sim_over_closed_form"], 1.0, 1e-2,
                 "projection of the excited magnetisation on the axis of the refocusing cycle (Hurlimann and Griffin, J. Magn. Reson. 143, 120 (2000))")
    rec.validate("asymptotic echo: the closed form here against the table of the imaging calculator", c["asymptote_closed_form_over_calculator_table"], 1.0, 1e-2,
                 "studies/design_basis/imaging/sslib.py cpmg_asymptote")
    dfc = c["diffusion"]
    rec.validate("diffusion in a constant gradient, echo 1, all offsets", dfc["echo1_sim"], dfc["echo1_ref"], 1e-2,
                 "exp(-2/3 gamma^2 g^2 D tau^3) on the refocused pathway (Carr and Purcell 1954; Hurlimann, J. Magn. Reson. 148, 367 (2001))")
    rec.validate("diffusion in a constant gradient, echo 2, all offsets: direct and stimulated pathway", dfc["echo2_sim"], dfc["echo2_ref"], 1e-2,
                 "pathway amplitudes from rotation matrices, exponents 4/3 and 8/3 gamma^2 g^2 D tau^3 (Hurlimann 2001)")
    rec.validate("diffusion on resonance: decay rate of 40 echoes", dfc["rate_on_resonance_sim"], dfc["rate_on_resonance_closed_form"], 1e-2, "gamma^2 g^2 D tE^2 / 12")
    rec.validate("field map: interpolated frequency against the direct sum over the cubes, largest error of 20000 points (Hz)", c["map_interpolation_max_error_Hz"],
                 0.0, 1000.0, "closed-form field of the cuboids; 1 kHz is 2 % of the slice bandwidth", relative=False)
    ax = c["axis"]
    rec.validate("nominal plate: largest deviation of the frequency on the axis from the basis table", max(abs(a / b - 1) for a, b in zip(ax["f_Hz"], B["plate_larmor_Hz"])),
                 0.0, 3e-3, "plate_larmor_Hz", relative=False)
    rec.validate("nominal plate: largest deviation of the gradient on the axis from the basis table",
                 max(abs(a / b - 1) for a, b in zip(ax["gradient_T_per_m"], B["plate_gradient_T_per_m"])), 0.0, 5e-3, "plate_gradient_T_per_m", relative=False)
    for i, r in enumerate(c["calculator"]):
        rec.validate(f"SNR per root second of the window at {mmd[i]}, protocol and coil of the basis, tank-shaped pulses", r["tank"],
                     B["perf_snr_per_root_second_model"][i], 5e-2, "perf_snr_per_root_second_model (imaging calculator times tank-shape factor)")
        rec.validate(f"the same with rectangular pulses and white noise at {mmd[i]}", r["rect"], B["perf_snr_per_root_second_rectangular_pulses_model"][i], 5e-2,
                     "perf_snr_per_root_second_rectangular_pulses_model (imaging calculator alone)")
    rec.validate("matched-filter output per spatial bin against the echo energies of the same trains (lowest of four stations)",
                 min(r["bin_over_energy"] for r in c["calculator"]), 1.0, 1e-2, "sum over the echoes of the energy in the acquisition window")
    rec.validate("published sensor: B1 per ampere of the coil model against the published pulse calibration", sen["b1_per_ampere_model"], sen["b1_per_ampere_from_pulse"],
                 2e-2, "Greer 2019: 18 us at 63.1 W into 2 ohm")
    enc = im["encoding_gradient"]
    rec.validate("encoding gradient of the Gx winding: field map of the simulator against the change of |B0 + b| (largest deviation of four depths)",
                 max(abs(e["projection_map"] / e["from_total_field"] - 1) for e in enc), 0.0, 1e-2, "direct sum with the segment formula of S05 (gradboard.b_segments)",
                 relative=False)

    # ---- REQ-SEQ-004 and the power limit
    def rows(variant, p, table="nominal"):
        return snr[table][f"{variant}|{p:g}"]
    lowest = {cls: {f"{p:g}": [min(pl["rows"][f"{p:g}"][i]["snr_derated"] for pl in snr["as_built"][cls]) for i in range(4)] for p in POWER} for cls in CLASSES}
    median = {cls: {f"{p:g}": [float(np.median([pl["rows"][f"{p:g}"][i]["snr_derated"] for pl in snr["as_built"][cls]])) for i in range(4)] for p in POWER}
              for cls in CLASSES}
    for i in range(4):
        r = rows(hm.BUILD1, P_BASIS)[i]
        rec.require("REQ-SEQ-004", f"SNR per root second of the window at {mmd[i]}: explicit simulation, nominal plate, coil of {src}, passive dead time of S04, "
                    f"average RF power limit {P_BASIS:g} W, derated {DERATE:g}", r["snr_derated"], "1/rt(s)", acc[i], ">=",
                    "pulse %.1f us, echo spacing %.0f us, %d echoes, repetition %.0f ms, average power %.3f W; calculator of the basis for the same protocol %.2f"
                    % (r["t180"] * 1e6, r["te"] * 1e6, r["n_echo"], r["tr"] * 1e3, r["p_avg"], r["snr_calculator"] * DERATE), key="perf_snr_per_root_second_acceptance_min")
    for i in range(4):
        rec.require("REQ-SEQ-004", f"the same at {mmd[i]} with plates as built (sorted cubes placed by measurement, S01): lowest of "
                    f"{len(snr['as_built'][CLASSES[1]])} plates, {P_BASIS:g} W", lowest[CLASSES[1]][f"{P_BASIS:g}"][i], "1/rt(s)", acc[i], ">=",
                    "median %.2f; cubes as bought: lowest %.2f, median %.2f" % (median[CLASSES[1]][f"{P_BASIS:g}"][i], lowest[CLASSES[0]][f"{P_BASIS:g}"][i],
                                                                             median[CLASSES[0]][f"{P_BASIS:g}"][i]), key="perf_snr_per_root_second_acceptance_min")
    for p in POWER:
        if p == P_BASIS:
            continue
        for i in range(4):
            r = rows(hm.BUILD1, p)[i]
            low = min(lowest[cls][f"{p:g}"][i] for cls in CLASSES)
            rec.require("REQ-SEQ-004", f"SNR per root second at {mmd[i]} if the average RF power were limited to {p:g} W: nominal plate, passive build",
                        r["snr_derated"], "1/rt(s)", acc[i], "info", "%s the acceptance value; lowest of the plates as built %.2f (%s); average power used %.3f W, "
                        "%d echoes, repetition %.0f ms" % ("meets" if r["snr_derated"] >= acc[i] else "BELOW", low, "meets" if low >= acc[i] else "BELOW", r["p_avg"],
                                                           r["n_echo"], r["tr"] * 1e3))
    for i in range(4):
        rec.require("REQ-SEQ-004", f"SNR per root second at {mmd[i]} with the coil values of the basis instead of {src} (nominal plate, {P_BASIS:g} W)",
                    rows(hm.BUILD1, P_BASIS, "basis_coil")[i]["snr_derated"], "1/rt(s)", acc[i], "info")
    if "simulated_receiver" in snr:
        emi = 1.0 / float(B["emi_noise_with_subject_max_ratio"])
        for i, r in enumerate(snr["simulated_receiver"]):
            rec.require("REQ-SEQ-004", f"SNR per root second at {mmd[i]} with the simulated receiver of S04 ({r['t_rx']:.1f} K) instead of the 75 K budget, derated "
                        f"by the interference allowance {emi:.2f} only", r["snr"] * emi, "1/rt(s)", acc[i], "info")

    # ---- REQ-SEQ-001: the sequence table
    best = rows(hm.BUILD1, P_BASIS)
    for i in range(4):
        t = snr["basis_table"][i]
        rec.require("REQ-SEQ-001", f"sequence table of the basis as written at {mmd[i]} (echo spacing {B['seq_echo_spacing_s'][i] * 1e6:.0f} us, "
                    f"{B['seq_echo_count'][i]} echoes): derated SNR per root second with the coil of {src}", t[src]["snr"] * DERATE, "1/rt(s)", acc[i], "info",
                    "%s the acceptance value; with the coil values of the basis %.2f; the table of this study (dead time of S04): echo spacing %.0f us, %d echoes, "
                    "repetition %.0f ms, %.2f" % ("meets" if t[src]["snr"] * DERATE >= acc[i] else "BELOW", t["basis"]["snr"] * DERATE, best[i]["te"] * 1e6,
                                                 best[i]["n_echo"], best[i]["tr"] * 1e3, best[i]["snr_derated"]))
    st = im["stations"]
    rec.require("REQ-SEQ-001", "phase encoding ahead of the train: signal in the phase that the train does not keep, over the kept one (largest of the stations)",
                max(s_["other_phase_over_cpmg_phase"] for s_ in st), "-", None, "info", "the image needs two acquisitions with the refocusing phase turned by "
                "90 degrees; each keeps one component")
    # ---- REQ-RFC-010: pulse lengths
    pl = snr["pulse_length"]
    for i in range(4):
        rec.require("REQ-RFC-010", f"180 degree pulse length over the shortest allowed one (3 Q / w0, 100 W, 50 A) at {mmd[i]}", best[i]["t180"] / best[i]["t180_floor"],
                    "-", 1.0, ">=", "pulse %.2f us (basis %.1f us); peak current %.1f A, peak power %.1f W" % (best[i]["t180"] * 1e6, B["rf_pulse_180_s"][i] * 1e6,
                                                                                                             best[i]["i_peak"], best[i]["p_peak"]))
    for lf in [k for k in pl if k != "1"]:
        for i in range(4):
            if pl[lf][i] is None:
                continue
            rec.require("REQ-RFC-010", f"SNR per root second with pulses {lf} times as long over that with the pulse length used, {mmd[i]} (protocol re-optimised)",
                        pl[lf][i]["snr"] / pl["1"][i]["snr"], "-", 1.0, "<=", "the optimum sits at the shortest pulse the tank and the amplifier allow")
    # ---- REQ-SEQ-003, -008
    for i in range(4):
        rec.require("REQ-SEQ-003", f"gradient times echo spacing at {mmd[i]}, passive build, nominal plate", best[i]["g_te"], "T s/m",
                    float(B["seq_gradient_times_echo_spacing_max_T_s_per_m"]), "<=", "basis model %.3g" % B["seq_gradient_times_echo_spacing_model_T_s_per_m"][i],
                    key="seq_gradient_times_echo_spacing_max_T_s_per_m")
    worst_gte = max(r["g_te"] for cls in CLASSES for pl_ in snr["as_built"][cls] for p in POWER for r in pl_["rows"][f"{p:g}"])
    rec.require("REQ-SEQ-003", "gradient times echo spacing, largest of all plates as built, stations and power limits", worst_gte, "T s/m",
                float(B["seq_gradient_times_echo_spacing_max_T_s_per_m"]), "<=", key="seq_gradient_times_echo_spacing_max_T_s_per_m")
    for i in range(4):
        rec.require("REQ-SEQ-008", f"decay time of the train of free fluid over that of muscle at {mmd[i]} (explicit simulation, window)", best[i]["fluid_over_muscle"],
                    "-", float(B["perf_fluid_over_muscle_decay_ratio_min"]), "info", "muscle %.1f ms, fluid %.0f ms; basis model %.2f; judged in S08"
                    % (best[i]["decay_muscle_s"] * 1e3, best[i]["decay_fluid_s"] * 1e3, B["perf_fluid_over_muscle_decay_ratio_model"][i]))
    # ---- REQ-SEQ-010: damping
    if f"{hm.BUILD2}|{P_BASIS:g}" in snr["nominal"]:
        for i in range(4):
            g = rows(hm.BUILD2, P_BASIS)[i]["snr"] / best[i]["snr"]
            r2 = rows(hm.BUILD2, P_BASIS)[i]
            rec.require("REQ-SEQ-010", f"SNR per root second of the damped build over the passive build at {mmd[i]}, both at {P_BASIS:g} W average", g, "x",
                        float(B["perf_q_damping_snr_gain_min"]), ">=", "damped: echo spacing %.0f us, %d echoes, average power %.2f W; S04 with the calculator: %.2f"
                        % (r2["te"] * 1e6, r2["n_echo"], r2["p_avg"], hm.s04_station(DEPTHS[i], hm.BUILD2)["snr"] / hm.s04_station(DEPTHS[i])["snr"]),
                        key="perf_q_damping_snr_gain_min")
        for p in POWER:
            if p == P_BASIS:
                continue
            for i in range(4):
                g = rows(hm.BUILD2, p)[i]["snr"] / rows(hm.BUILD1, p)[i]["snr"]
                rec.require("REQ-SEQ-010", f"gain of the damped build at {mmd[i]} if the average RF power were limited to {p:g} W", g, "x",
                            float(B["perf_q_damping_snr_gain_min"]), "info", "%s the 1.5 of the requirement; damped build uses %.2f W"
                            % ("meets" if g >= B["perf_q_damping_snr_gain_min"] else "BELOW", rows(hm.BUILD2, p)[i]["p_avg"]))
    # ---- slice
    for i, r in enumerate(sl["stations"]):
        if abs(r["depth"] - 0.010) < 1e-9:
            rec.require("REQ-SEQ-005", "depth extent (10 to 90 % of the signal) of one slice at 10 mm in a wide muscle slab, no lateral encoding", r["extent_10_90_m"], "m",
                        float(B["perf_slice_depth_extent_at_10mm_max_m"]), "<=", "matched-filter signal of all echoes; 10 %% at %.2f mm, 90 %% at %.2f mm"
                        % (r["z10"] * 1e3, r["z90"] * 1e3), key="perf_slice_depth_extent_at_10mm_max_m")
        else:
            rec.require("REQ-SEQ-005", f"depth extent (10 to 90 %) of one slice at {mmd[i]} (the requirement names 10 mm only)", r["extent_10_90_m"], "m", None, "info",
                        "tissue starts at the skin: 10 %% at %.2f mm, 90 %% at %.2f mm" % (r["z10"] * 1e3, r["z90"] * 1e3))
        rec.require("REQ-SEQ-006", f"slice thickness on the axis at {mmd[i]}: FWHM of the echo amplitude against depth (pencil of 0.4 mm radius)",
                    r["fwhm_axis_echo_peak_m"], "m", float(B["seq_slice_fwhm_m"][i]), "info", "basis %.2f mm (tank-shaped), %.2f mm (rectangular); weighted with the "
                    "matched filter %.2f mm" % (B["seq_slice_fwhm_m"][i] * 1e3, B["seq_slice_fwhm_rectangular_pulses_m"][i] * 1e3, r["fwhm_axis_matched_m"] * 1e3))
        rec.require("REQ-GRD-006", f"radius that holds 80 % of the signal of a wide slab at {mmd[i]}", r["r80"], "m", None, "info",
                    "basis: 15.6 mm; share of the signal inside a field of view of %.0f / %.0f mm: %.2f / %.2f, the rest folds back into the image"
                    % (B["grad_lateral_field_of_view_m"][0] * 1e3, B["grad_lateral_field_of_view_m"][1] * 1e3, *r["share_inside_fov"]))
    # ---- field map and image
    w10 = im["warp"]["10"]
    ref = [float(v) for v in B["plate_offaxis_shift_at_10mm_Hz"]]
    rec.require("REQ-PLT-012", "frequency shift at depth 10 mm, x = 10 mm, nominal plate", w10["shift_Hz_x10"], "Hz", sorted([0.97 * ref[0], 1.03 * ref[0]]), "within",
                "plate_offaxis_shift_at_10mm_Hz +-3 %")
    rec.require("REQ-PLT-012", "frequency shift at depth 10 mm, y = 10 mm, nominal plate", w10["shift_Hz_y10"], "Hz", sorted([0.97 * ref[1], 1.03 * ref[1]]), "within",
                "plate_offaxis_shift_at_10mm_Hz +-3 %")
    rec.require("REQ-PLT-012", "depth warp of the slice at 10 mm depth, 10 mm off the axis along B0 (and across)", [w10["depth_warp_x10_m"], w10["depth_warp_y10_m"]], "m",
                None, "info", "basis: up to 2.3 mm; at 15 mm off the axis %.1f mm" % (w10["depth_warp_x15_m"] * 1e3))
    inc = im["inclusion"]

    def err(cxy):
        return [cxy[0] - inc[0], cxy[1] - inc[1]]
    rec.require("REQ-PLT-012", "x-z image of a fluid cylinder of 5 mm at x = 6 mm, depth 10 mm: error of its centre (x, depth) when the station depth and the encoded "
                "coordinate are taken as position", err(im["centroid_naive"]), "m", None, "info")
    rec.require("REQ-PLT-012", "the same reconstructed with the field map of the plate", err(im["centroid_corrected"]), "m", None, "info",
                "width of the cylinder in the image (FWHM) %.1f mm along x, %.1f mm in depth" % (im["inclusion_fwhm_m"][0] * 1e3, im["inclusion_fwhm_m"][1] * 1e3))
    for cls, wv in im["wrong_map"].items():
        rec.require("REQ-PLT-012", f"the same when the plate is one as built ({cls}, the one of the sample with the largest gradient deviation) and the map is the "
                    "nominal one with one fitted scale factor", err(wv["centroid_nominal_scaled_map"]), "m", None, "info",
                    "with the plate's own map: %.2f / %.2f mm; depth error of the scaled nominal map over the field of view at 10 mm: largest %.2f mm, rms %.2f mm"
                    % (*[v * 1e3 for v in err(wv["centroid_own_map"])], wv["depth_error_in_fov_at_10mm_max_m"] * 1e3, wv["depth_error_in_fov_at_10mm_rms_m"] * 1e3))
    for e in enc:
        rec.require("REQ-GRD-006", f"encoding gradient of the Gx winding per ampere at {e['depth'] * 1e3:.0f} mm as the spins see it (field along the local B0)",
                    e["from_total_field"], "T/m/A", None, "info", "dBx/dx alone (the definition of REQ-GRD-001, S05): %.3g; the winding has %.3g T/A across B0 on the "
                    "axis and B0 turns by %.1f rad/m along x" % (e["bx_only"], e["bz_on_axis_T_per_A"], e["b0_tilt_per_m"]))
    for s_ in st:
        if abs(s_["depth"] * 1e3 - round(s_["depth"] * 1e3 / 5) * 5) < 1e-6 or s_["phase_steps"] < 24:
            rec.require("REQ-GRD-006", f"lateral pixel at {s_['depth'] * 1e3:.0f} mm for a {im['field_of_view_m'] * 1e3:.0f} mm field of view with "
                        f"{B['grad_pulse_length_s'] * 1e6:.0f} us pulses of up to {B['grad_current_operating_max_A']:g} A", s_["pixel_m"], "m", None, "info",
                        "%d phase steps, largest current %.1f A, %.0f s per pass of this station" % (s_["phase_steps"], s_["current_A"], s_["time_s"]))

    # ---- outputs
    t20 = {f"{p:g}": [(20.0 / r["snr_derated"]) ** 2 for r in rows(hm.BUILD1, p)] for p in POWER}
    rec.output("power_limit_table", dict(
        power_limits_W=POWER, acceptance=acc,
        passive_nominal={f"{p:g}": [r["snr_derated"] for r in rows(hm.BUILD1, p)] for p in POWER},
        passive_as_built_lowest=lowest, passive_as_built_median=median,
        damped_nominal={f"{p:g}": [r["snr_derated"] for r in rows(hm.BUILD2, p)] for p in POWER} if f"{hm.BUILD2}|{P_BASIS:g}" in snr["nominal"] else None,
        damped_gain={f"{p:g}": [a["snr"] / b_["snr"] for a, b_ in zip(rows(hm.BUILD2, p), rows(hm.BUILD1, p))] for p in POWER}
        if f"{hm.BUILD2}|{P_BASIS:g}" in snr["nominal"] else None,
        average_power_used_passive={f"{p:g}": [r["p_avg"] for r in rows(hm.BUILD1, p)] for p in POWER},
        time_to_snr_20_s=t20, time_to_snr_20_basis_s=B["perf_time_to_snr20_s"]))
    rec.output("protocols", snr["nominal"])
    rec.output("protocols_basis_coil", snr["basis_coil"])
    rec.output("pulse_length", {k: [None if r is None else dict(t180=r["t180"], snr_derated=r["snr_derated"], i_peak=r["i_peak"]) for r in v] for k, v in pl.items()})
    rec.output("as_built", {cls: [dict(index=p_["index"], deviation=p_["deviation"], snr_derated={k: [r["snr_derated"] for r in v] for k, v in p_["rows"].items()})
                                  for p_ in snr["as_built"][cls]] for cls in CLASSES})
    rec.output("sequence_table_of_the_basis", snr["basis_table"])
    rec.output("simulated_receiver", snr.get("simulated_receiver"))
    rec.output("solver_checks", {k: v for k, v in c.items() if k != "spectrum"})
    rec.output("published_sensor", sen)
    rec.output("slice", [{k: v for k, v in r.items() if not isinstance(v, list) or len(v) < 5} for r in sl["stations"]])
    rec.output("depth_profile", dict(protocol=pf["protocol"], phantoms={n: dict(layers=ph["layers"], rows=[{k: v for k, v in r.items() if k not in ("curve", "t_s")}
                                                                                                             for r in ph["rows"]]) for n, ph in pf["phantoms"].items()}))
    rec.output("image", {k: v for k, v in im.items() if k not in ("image_raw", "image_naive", "image_corrected", "xg", "zg", "x_raw_m")})
    rec.output("parts", {k: dict(runtime_s=round(v[0], 1), machine=v[1], threads=v[2]) for k, v in rt.items()})

    # ---- the published benchmark and risk R1
    img = sen["image_snr_per_scan"]
    k25, k13 = list(img)
    lo25, hi25 = min(img[k25].values()), max(img[k25].values())
    lo13, hi13 = min(img[k13].values()), max(img[k13].values())
    rep_, rep_mag = sen["reported_snr_per_scan"], sen["reported_if_noise_was_a_magnitude_background"]
    rec.require("REQ-SEQ-004", "published sensor (Greer 2019): simulated image SNR per scan under the reading '25 mm field of view', centre of the coil, coil model B1",
                img[k25]["centre"], "-", rep_, "info", "published: about 10 (6.6 if its noise was the standard deviation of a magnitude background); range over the mean of "
                "the 9 mm tube and the reading '13 us is a 90 degree pulse': %.1f to %.1f" % (lo25, hi25))
    rec.require("REQ-SEQ-004", "published sensor: the same under the reading '0.33 mm pixels'", img[k13]["centre"], "-", rep_, "info",
                "range %.1f to %.1f; the published gradient winding at 10 A and 500 us gives a pixel of %.2f mm, a field of view of %.1f mm for 41 points"
                % (lo13, hi13, sen["gradient"]["pixel_m"] * 1e3, sen["gradient"]["field_of_view_m"] * 1e3))
    rec.risk("R1", "reduced", "The explicit simulation of the published sensor gives an image SNR per scan of %.1f (range %.1f to %.1f) if its field of view was "
             "25 mm and %.1f (%.1f to %.1f) if its pixels were 0.33 mm, against about 10 published (6.6 if the noise was taken from a magnitude background). "
             "The published gradient winding and pulse (10 A, 500 us) give a field of view of %.0f mm for 41 points, so the 25 mm reading is the one the "
             "simulation supports. On that reading the model is low by a factor %.1f to %.1f against the published 10 (%.1f to %.1f against 6.6): it is not "
             "optimistic, and the times of section 2 of the design basis are upper estimates by up to the square of that factor. The other reading would need the "
             "model to be low by %.0f to %.0f, which a thermal-noise model whose B1 matches the published pulse calibration within %.1f %% does not explain. "
             "Not retired: receiver noise, acquisition window and the lateral field of that sensor are not published; T-V9 remains the proof."
             % (img[k25]["centre"], lo25, hi25, img[k13]["centre"], lo13, hi13, sen["gradient"]["field_of_view_m"] * 1e3, rep_ / hi25, rep_ / lo25, rep_mag / hi25,
                rep_mag / lo25, rep_ / hi13, rep_ / lo13, 100 * abs(sen["b1_per_ampere_model"] / sen["b1_per_ampere_from_pulse"] - 1)))
    ext10 = next(r for r in sl["stations"] if abs(r["depth"] - 0.010) < 1e-9)
    rec.risk("R7", "open", "Depth extent of one slice at 10 mm is %.2f mm without lateral encoding. The cross-section reconstructed with the field map places a "
             "5 mm fluid cylinder within %.2f mm in depth, but only along B0: the image integrates over y, where the slice is warped the other way."
             % (ext10["extent_10_90_m"] * 1e3, abs(im["centroid_corrected"][1] - inc[1]) * 1e3))
    # ---- predictions for the bench
    for i in range(4):
        rec.predict("T-V9", f"SNR per root second of the window at {mmd[i]}, passive build, {P_BASIS:g} W, derated", best[i]["snr_derated"], "1/rt(s)",
                    None, "echo spacing %.0f us, %d echoes, repetition %.0f ms; without derating %.2f" % (best[i]["te"] * 1e6, best[i]["n_echo"], best[i]["tr"] * 1e3, best[i]["snr"]))
        rec.predict("T-V10", f"radius holding 80 % of the signal of a wide phantom at {mmd[i]}", sl["stations"][i]["r80"], "m")
        rec.predict("T-V17", f"train decay time of free fluid over muscle at {mmd[i]}, short echo spacing", best[i]["fluid_over_muscle"], "-")
    rec.predict("T-V10", "depth extent (10 to 90 %) of the slice at 10 mm in a wide phantom", ext10["extent_10_90_m"], "m")
    rec.predict("T-V10", "slice thickness on the axis at 10 mm (FWHM of the echo amplitude of a thin layer moved in depth)", ext10["fwhm_axis_echo_peak_m"], "m")

    # ---- change requests
    rec.change_request("CR-vp-scan-01", "REQ-SEQ-001 / REQ-SEQ-004: the sequence table as written (echo spacing %s us) with the solved coil of S03 gives %s derated, "
                       "below the acceptance values; with the dead times of S04 the table is echo spacing %s us, %s echoes, repetition %s ms and gives %s. Replace the "
                       "table and the model values." % (" / ".join("%.0f" % (v * 1e6) for v in B["seq_echo_spacing_s"]),
                                                        " / ".join("%.2f" % (t[src]["snr"] * DERATE) for t in snr["basis_table"]),
                                                        " / ".join("%.0f" % (r["te"] * 1e6) for r in best), " / ".join("%d" % r["n_echo"] for r in best),
                                                        " / ".join("%.0f" % (r["tr"] * 1e3) for r in best), " / ".join("%.2f" % r["snr_derated"] for r in best)))
    rec.change_request("CR-vp-scan-02", "REQ-RFC-010: with the resistance and B1 of the solved coil the pulse lengths are %s us (basis %s): the 100 W limit sets "
                       "them at 15 and 20 mm." % (" / ".join("%.1f" % (r["t180"] * 1e6) for r in best), " / ".join("%.1f" % (v * 1e6) for v in B["rf_pulse_180_s"])))
    rec.change_request("CR-vp-scan-03", "REQ-GRD-006: a field of view of 30 mm holds %s of the signal of a wide slab at 5 / 10 / 15 / 20 mm; the rest folds back. "
                       "State the field of view as 40 mm (or more phase steps over 40 mm), or require the reconstruction to model the fold-over with the field map."
                       % " / ".join("%.0f %%" % (100 * r["share_inside_fov"][1]) for r in sl["stations"]))
    rec.change_request("CR-vp-scan-04", "REQ-GRD-001 and -002: define the gradient efficiency as the change of the field along the local direction of B0 (what the "
                       "spins see). For Gx it is %s mT/m/A against %s for dBx/dx, because B0 turns by 15 to 23 rad/m across the field of view and the winding has a "
                       "field across B0 on the axis." % (" / ".join("%.2f" % (e["from_total_field"] * 1e3) for e in enc), " / ".join("%.2f" % (e["bx_only"] * 1e3) for e in enc)))
    pt = rec.data["outputs"]["power_limit_table"]
    if pt["damped_gain"]:
        rec.change_request("CR-vp-scan-05", "Average RF power limit (input to the decision of the re-issue): the passive build keeps the acceptance values of REQ-SEQ-004 "
                           "at %s W on the nominal plate (20 mm: %s); the gain of the damped build at 20 mm is %s, so REQ-SEQ-010 (1.5) holds at 20 mm only where "
                           "the value is 1.5 or more. State REQ-SEQ-010 per power limit, or for 5 to 15 mm."
                           % (" / ".join(f"{p:g}" for p in POWER), " / ".join("%.2f" % pt["passive_nominal"][f"{p:g}"][3] for p in POWER),
                              " / ".join("%.2f" % pt["damped_gain"][f"{p:g}"][3] for p in POWER)))
    rec.change_request("CR-vp-scan-06", "Section 2 and risk R1: say that the explicit simulation of the published sensor supports the 25 mm reading and that the model "
                       "is then low, not high (see the risk entry of this record).")
    rec.note("Nothing was built or measured. Evidence class of every number: model (this script), except the inputs listed with their sources.")
    rec.note("Parts and where they ran: " + "; ".join("%s %.0f s on %s with %s threads" % (k, v[0], v[1], v[2]) for k, v in rt.items()))
    rec.note("Left out: B1 and B0 are static maps (no eddy currents during the train: S05 finds them gone 100 us after a gradient edge); diffusion changes the phase "
             "between pulses but not the offset during a pulse; the y direction of the cross-section is not encoded; receiver noise is the 75 K budget of the basis "
             "unless a row says otherwise; interference and front-end loss enter as the derating factor of the basis only.")
    if not quick:
        figures(res, rec)
    rec.write(machine="colab" if all(v[1] == "colab" for v in rt.values()) else None)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="few isochromats and stations: under a minute, proves nothing")
    ap.add_argument("--fresh", action="store_true", help="ignore the part files in out/")
    ap.add_argument("--only", default="", help="run these parts only and write no record")
    args = ap.parse_args()
    t_start = time.time()
    parts = dict(checks=part_checks, sensor=part_sensor, snr=part_snr, slice=part_slice, profile=part_profile, image=part_image)
    only = [p for p in args.only.split(",") if p]
    res, rt = {}, {}
    for name, fn in parts.items():
        if only and name not in only:
            continue
        res[name], rt[name] = part(name, fn, args.quick, args.fresh)
    if only:
        return 0
    return write_record(res, rt, args.quick, time.time() - t_start)


if __name__ == "__main__":
    raise SystemExit(main())
