"""The imaging head as the simulator sees it: field maps of plate, coil and gradient board, tissues, noise, protocols.

Design numbers come from the design basis (vp.basis()), refined by the records of the upstream studies when they are
present: S01 (as-built plates), S03 (B1 per ampere, resistance and Q from the solved conductors), S04 (dead times and
receiver noise), S05 (winding of the gradient board).  S06 and S08 import this module as well.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
VAL = HERE.parent
sys.path.insert(0, str(VAL))
sys.path.insert(0, str(HERE))
import blochsim as bs  # noqa: E402
from vp import basis  # noqa: E402

mm = 1e-3
S04 = VAL / "S04_txrx_chain"
sys.path.insert(0, str(S04))
import bloch as s04bloch  # noqa: E402  protocol search and tank-shape factor as validated by S04

ss = s04bloch.ss            # the imaging calculator of the design basis
ss.HERE = str(HERE)         # its table cache goes to this study's out/
B = basis()
DEPTHS = np.array(B["plate_depth_m"])
GAMMA, GBAR = ss.GAMMA, ss.GAMMA_BAR


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pl = _load(VAL / "S01_plate_as_built" / "platelib.py", "platelib")
gradboard = _load(VAL / "S05_eddy_ringing" / "gradboard.py", "gradboard")


def upstream(folder: str):
    """results.json of a merged full run of another study, or None."""
    path = VAL / folder / "results.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return None if data.get("quick") else data


UP = {"S01": upstream("S01_plate_as_built"), "S03": upstream("S03_rf_coil_fields"), "S04": upstream("S04_txrx_chain")}

# ---------------------------------------------------------------------------------------------- tissues
# the tissue table of the calculator; free fluid as in the design basis (imaging/s05_capability, chief check c1)
TISSUES = {k: dict(ss.TISSUES[k]) for k in ("muscle", "fat", "skin")}
TISSUES["fluid"] = dict(pd=1.0, t1_ab=None, t1=s04bloch.FLUID["t1"], t2=s04bloch.FLUID["t2"], d=s04bloch.FLUID["d"])
NAMES = ("muscle", "fat", "skin", "fluid")


def tissue_t1(name: str, b0: float) -> float:
    t = TISSUES[name]
    return t["t1"] if t.get("t1_ab") is None else t["t1_ab"][0] * (GBAR * b0) ** t["t1_ab"][1]


# ---------------------------------------------------------------------------------------------- plates
def nominal_plate():
    """(centres, half sizes, mu0 M) of the plate of the design basis with rigid magnetisation, as in the chief check c1."""
    c, h, e, mr = pl.plate_cubes(B["plate_cubes_along_b0_count"], B["plate_cubes_across_count"], B["plate_cube_edge_m"], B["plate_joint_nominal_m"],
                                 B["plate_face_to_skin_m"], B["plate_remanence_T"])
    return c, h, e * (mr * pl.MU0)[:, None]


_S01 = {}


def as_built_plate(index: int, cls: str):
    """Plate number `index` of S01 (its own sampler, permeable magnet material, 2 x 2 x 2 cells per cube), one moment per cube."""
    if "run" not in _S01:
        _S01["run"] = _load(VAL / "S01_plate_as_built" / "run.py", "s01_run")
        _S01["cls"] = _S01["run"].tolerance_classes()
    r = _S01["run"]
    c, h, e, mr, info = r.sample_plate(index, _S01["cls"][cls])
    cells = pl.solve(pl.subdivide(c, h, e, mr, 2), r.CHI_PAR, r.CHI_PERP)
    c, h, m = r.cube_level(cells)
    return c, h, m * pl.MU0


def coil():
    n = B["coil_turns_count"]
    zc = -B["coil_wire_centre_to_skin_m"]
    radii = np.linspace(B["coil_radius_inner_m"], B["coil_radius_outer_m"], n)
    return ss.Coil([(0.0, 0.0, zc, float(r), 1.0) for r in radii], ("solid", B["coil_wire_diameter_m"]), zc - B["rf_shield_behind_coil_m"], "spiral")


COIL = coil()


class Head:
    """Field maps of one plate with the coil: |B0|, its gradient, B1 perpendicular to B0 per ampere, encoding field of Gx per ampere."""

    HX, DZ, HXY = 32 * mm, 0.5 * mm, 1.0 * mm

    def __init__(self, plate=None):
        self.plate = nominal_plate() if plate is None else plate
        self.ax = np.arange(-self.HX, self.HX + 1e-9, self.HXY)
        self.az = np.arange(0.0, 36 * mm + 1e-9, self.DZ)
        gx, gy, gz = np.meshgrid(self.ax, self.ax, self.az, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        b0 = bs.cuboid_field(pts, *self.plate)
        bm = np.linalg.norm(b0, axis=1)
        bh = b0 / bm[:, None]
        b1 = COIL.b1(pts)
        b1p = np.linalg.norm(b1 - np.sum(b1 * bh, 1, keepdims=True) * bh, axis=1)
        shp = gx.shape
        self.pts_shape = shp
        self.f_map = GBAR * bm.reshape(shp)
        self._f = ndimage.spline_filter(self.f_map, order=3)
        self._b1 = ndimage.spline_filter(b1p.reshape(shp), order=3)
        g = np.gradient(bm.reshape(shp), self.ax, self.ax, self.az, edge_order=2)
        self._g = [np.asarray(v) for v in g]
        self._bh, self._pts, self._enc = bh, pts, None

    def _coords(self, p):
        return np.stack([(p[:, 0] - self.ax[0]) / self.HXY, (p[:, 1] - self.ax[0]) / self.HXY, p[:, 2] / self.DZ])

    def f(self, p):
        return ndimage.map_coordinates(self._f, self._coords(p), order=3, prefilter=False)

    def b1p(self, p):
        return ndimage.map_coordinates(self._b1, self._coords(p), order=3, prefilter=False)

    def grad(self, p):
        c = self._coords(p)
        return np.stack([ndimage.map_coordinates(g, c, order=1) for g in self._g], 1)

    def x_encoded(self, p):
        """Position read by the x phase encoding: field of the Gx winding along B0 over its gradient on the axis at that depth (m)."""
        if self._enc is None:
            z_board = -B["grad_board_behind_skin_m"]
            a, b = gradboard.segments(gradboard.gx_paths(z_board))
            e = np.sum(bs.segment_field(self._pts, a, b) * self._bh, 1).reshape(self.pts_shape)
            self._enc = ndimage.spline_filter(e, order=3)
        return ndimage.map_coordinates(self._enc, self._coords(p), order=3, prefilter=False)

    def gx_efficiency(self, depth: float) -> float:
        h = 0.5 * mm
        e = self.x_encoded(np.array([[h, 0, depth], [-h, 0, depth]]))
        return float((e[0] - e[1]) / (2 * h))

    def axis_f(self, depth):
        z = np.atleast_1d(np.asarray(depth, float))
        return GBAR * np.linalg.norm(bs.cuboid_field(np.stack([0 * z, 0 * z, z], 1), *self.plate), axis=1)

    def axis_gradient(self, depth: float) -> float:
        h = 0.05 * mm
        f = self.axis_f([depth - h, depth + h])
        return float(abs(f[1] - f[0]) / (2 * h) / GBAR)

    def axis_b1p(self, depth: float) -> float:
        return float(self.b1p(np.array([[0.0, 0.0, depth]]))[0])


# ---------------------------------------------------------------------------------------------- coil values
def s03_station(depth: float) -> dict | None:
    """R, L, Q, tissue share and B1 correction of the solved coil (S03) at any depth, interpolated over its stations."""
    d = UP["S03"]
    if d is None:
        return None
    st = d["outputs"]["stations"]
    steps = d["outputs"]["b1_model_steps"]
    z = [s["depth_m"] for s in st]
    corr = [s["solved_wires_over_real_foil_T_per_A"] / s["filaments_over_perfect_image_T_per_A"] for s in steps]

    def ip(v):
        return float(np.interp(depth, z, v))
    return dict(R=ip([s["R_total_ohm"] for s in st]), R_body=ip([s["R_tissue_ohm"] for s in st]), L=ip([s["L_H"] for s in st]), b1_scale=ip(corr))


def coil_values(depth: float, source: str, head: Head | None = None) -> dict:
    """Electrical values of the coil at a station.  source 'basis': the numbers of the design basis; 'S03': the solved conductors."""

    def ip(v):
        return float(np.interp(depth, DEPTHS, v))
    s3 = s03_station(depth)
    if source == "S03" and s3 is not None:
        out = dict(s3)
    else:
        out = dict(R=ip(B["coil_resistance_total_ohm"]), L=B["coil_inductance_H"], b1_scale=1.0, R_body=s3["R_body"] if s3 else 0.0)
        model = B.get("coil_b1_perp_per_ampere_model_T_per_A")       # exists from the re-issued basis on
        if model is not None and head is not None:
            out["b1_scale"] = ip([m / head.axis_b1p(z) for m, z in zip(model, DEPTHS)])
    return out


# ---------------------------------------------------------------------------------------------- isochromats
def _r3(n: int, seed: int):
    """Low-discrepancy points in the unit cube (additive recurrence of the plastic number), shifted by the seed."""
    g = 1.2207440846057596
    a = np.array([1 / g, 1 / g**2, 1 / g**3])
    shift = np.random.default_rng(seed).random(3)
    return (shift[None, :] + (np.arange(1, n + 1)[:, None] * a[None, :])) % 1.0


def sample(head: Head, f_rf: float, t180: float, n: int, region: dict, seed: int = 1, dmax: float = 8.0):
    """Points of a region inside the band |offset| < dmax / (2 t180).  region: disc (radius, z0, z1) or box (hx, hy, z0, z1).

    Returns (points, volume per point, offsets in Hz).
    """
    u = _r3(n, seed)
    z0, z1 = region["z0"], region["z1"]
    if "radius" in region:
        r, ph = region["radius"] * np.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
        p = np.stack([r * np.cos(ph), r * np.sin(ph), z0 + (z1 - z0) * u[:, 2]], 1)
        vol = math.pi * region["radius"] ** 2 * (z1 - z0) / n
    else:
        hx, hy = region["hx"], region["hy"]
        p = np.stack([hx * (2 * u[:, 0] - 1), hy * (2 * u[:, 1] - 1), z0 + (z1 - z0) * u[:, 2]], 1)
        vol = 4 * hx * hy * (z1 - z0) / n
    df = head.f(p) - f_rf
    keep = np.abs(df) < dmax / (2 * t180) * 0.999
    return p[keep], vol, df[keep]


WINDOW = dict(radius=B["perf_window_diameter_m"] / 2)


def window_region(depth: float) -> dict:
    h = B["perf_window_thickness_m"] / 2
    return dict(radius=B["perf_window_diameter_m"] / 2, z0=depth - h, z1=depth + h)


def spins_of(head: Head, p, vol, df, tissue, depth: float, b1_scale: float = 1.0, *, motion: bool = False, diffusion: bool = True, temp_k: float = 310.15):
    """Kernel input for points p of the given tissue (a name, or an index array into NAMES).

    The weight is the EMF amplitude per unit transverse magnetisation, omega0 M0 B1_perp dV (V, peak).
    """
    b0 = (df + head.axis_f(depth)[0] if np.ndim(df) else df) / GBAR
    b1p = head.b1p(p)
    idx = np.full(len(p), NAMES.index(tissue)) if isinstance(tissue, str) else np.asarray(tissue)
    ok = idx >= 0

    def tab(f):
        return np.array([f(n) for n in NAMES])[np.maximum(idx, 0)]
    pd = np.where(ok, tab(lambda n: TISSUES[n]["pd"]), 0.0)
    f_c = head.axis_f(depth)[0]
    m0 = ss.m0_per_tesla(temp_k)
    g = head.grad(p)
    out = dict(dw=2 * math.pi * df, s=b1p / head.axis_b1p(depth), wt=2 * math.pi * f_c * m0 * b0 * pd * b1p * b1_scale * vol,
               r1=1.0 / tab(lambda n: tissue_t1(n, f_c / GBAR)), r2=1.0 / tab(lambda n: TISSUES[n]["t2"]),
               dif=tab(lambda n: TISSUES[n]["d"]) if diffusion else np.zeros(len(p)), gdif=GAMMA * np.linalg.norm(g, axis=1))
    if motion:
        out["gvec"] = GAMMA * g
    return out


# ---------------------------------------------------------------------------------------------- pulses, noise, SNR
_PULSES = {}


def excitation_delay(tau: float, t180: float, f0: float, q_rx: float, t_pre: float) -> float:
    """Delay between excitation and first refocusing pulse that gives the largest SNR (calibrated on the instrument), units of t180."""
    if tau <= 0:
        return -1.0 / math.pi
    env9, env1 = s04bloch.first_order_envelope(0.5, tau), s04bloch.first_order_envelope(1.0, tau)
    cyc = s04bloch.cycle(env9, env1)
    nk = s04bloch.noise_weight_basis(t180, f0, q_rx, t_pre)
    best = max((float(np.sum(np.abs(s04bloch.asymptote(cyc, e)) ** 2 / nk)), e) for e in np.linspace(-1.2, 1.2, 97) - 1.0 / math.pi)
    return best[1]


def calibrate_delay(pu: bs.Pulses, t180: float, f0: float, q: float, t_pre: float) -> float:
    """Delay between excitation and first refocusing pulse with the largest SNR of the late echoes, found with the simulator
    itself on isochromats spread evenly over the offsets (for pulse shapes the model of S04 does not cover)."""
    n = 6001
    delta = (np.arange(n) + 0.5) / n * 15.9 - 7.95
    sp = dict(dw=delta * math.pi / t180, s=np.ones(n), wt=np.ones(n))
    best = (-1.0, pu.eps)
    for eps in np.linspace(-1.2, 1.2, 49) - 1.0 / math.pi:
        pu.eps = float(eps)
        res = bs.run_train(sp, pu, t180, 24.0 * t180, 28)
        late = res["spec"][12:].mean(0) * whitening(res["f"], f0, q, t_pre)
        val = float(np.sum(np.abs(late) ** 2))
        if val > best[0]:
            best = (val, float(eps))
    pu.eps = best[1]
    return best[1]


def pulses_for(t180: float, f0: float, q: float, t_pre: float, smax: float = 3.0, shaped: bool = True, fall: float = 1.0) -> bs.Pulses:
    """Tank-shaped pulses of a power-matched transmitter (loaded Q = rf_transmit_loaded_q_over_q_max x Q), or ideal rectangles.

    fall below 1: the tank is damped after the drive (build 2), so the tail of the pulse is shorter by that factor.
    """
    tau = round(2.0 * B["rf_transmit_loaded_q_over_q_max"] * q / (2 * math.pi * f0) / t180, 4) if shaped else 0.0
    key = (tau, round(smax, 2), round(t180 * 1e9), round(t_pre), round(fall, 4))
    if key not in _PULSES:
        if fall == 1.0 or tau == 0.0:
            _PULSES[key] = bs.Pulses(tau, excitation_delay(tau, t180, f0, q, t_pre), smax=smax)
        else:
            _PULSES[key] = bs.Pulses(tau, smax=smax, fall=fall)
            calibrate_delay(_PULSES[key], t180, f0, q, t_pre)
    return _PULSES[key]


def noise_density(cv: dict, t_pre: float) -> float:
    """One-sided voltage noise density at the coil terminals on resonance (V^2/Hz)."""
    return 4 * ss.KB * (300.0 * (cv["R"] - cv["R_body"]) + 310.0 * cv["R_body"] + t_pre * cv["R"])


def whitening(f, f0: float, q: float, t_pre: float, coloured: bool = True):
    """Amplitude weight that makes the noise white: the preamplifier part rises off resonance as 1 + x^2/2, x = 2 Q f / f0 (c1, S04)."""
    if not coloured:
        return np.ones_like(f)
    x = 2 * q * f / f0
    return np.sqrt((300.0 + t_pre) / (300.0 + t_pre * (1 + 0.5 * x * x)))


def echo_shapes(res: dict, t_acq: float, weight, n_t: int = 65):
    """Echo waveforms s_k(t) (n_group, n_t) in the acquisition window, whitened."""
    t = (np.arange(n_t) + 0.5) / n_t * t_acq - 0.5 * t_acq
    return t, (res["spec"] * weight[None, :]) @ np.exp(2j * math.pi * np.outer(res["f"], t))


def train_snr(res: dict, t_acq: float, weight, n0: float):
    """Matched-filter SNR of the whole train of one shot, SNR of every echo, and the common echo shape."""
    t, s = echo_shapes(res, t_acq, weight)
    e = np.sum(np.abs(s) ** 2, 1) * (t[1] - t[0]) / n0
    return math.sqrt(e.sum()), np.sqrt(e), t, s


def matched_filter(res: dict, t_acq: float, weight):
    """Response of the matched filter to an isochromat of offset f (one filter for all echoes: the dominant echo shape), unit noise gain.

    Returned so that sum(value) / sqrt(n0) has unit noise per echo; the echo comes out real and positive.
    """
    t, s = echo_shapes(res, t_acq, weight)
    _, _, vh = np.linalg.svd(s, full_matrices=False)
    h = vh[0]                                     # s_k ~ a_k h(t)
    a = (s @ h.conj()).sum()
    h = h * (a / abs(a)) * 1.0
    dt = t[1] - t[0]
    return weight * (np.exp(2j * math.pi * np.outer(res["f"], t)) @ h.conj()) * math.sqrt(dt)


# ---------------------------------------------------------------------------------------------- protocols
class _FixedCoil:
    """The calculator's coil with the electrical values of a station put in."""

    def __init__(self, cv: dict, f0: float):
        self.cv, self.f0 = cv, f0

    def b1(self, xyz):
        return COIL.b1(xyz) * self.cv["b1_scale"]

    def resistances(self, f, sigma_body=0.55, z_skin=0.0, **kw):
        cv, w = self.cv, 2 * math.pi * f
        return dict(f=f, R_total=cv["R"], R_body=cv["R_body"], L=cv["L"], Q=w * cv["L"] / cv["R"])


T180_FINE = np.geomspace(6e-6, 600e-6, 53)
_TANK = {}
FAST = False        # quick runs: the tank-shape factor of the calculator (reported beside the simulation, never used by it) is left at 1


def tank_factor(f0, q, t180, t_pre):
    if FAST:
        return 1.0
    key = (round(f0 / 500), round(q, 1), round(t180 * 1e9), round(t_pre))
    if key not in _TANK:
        _TANK[key] = s04bloch.tank_factor_first_order(f0, q, t180, t_pre, B["rf_transmit_loaded_q_over_q_max"])[0]
    return _TANK[key]


def calculator(head: Head, depth: float, cv: dict, t_dead: float, p_avg: float, *, t_pre: float, p_peak: float | None = None, t180_list=None, span: float = 3.0):
    """Best one-frequency protocol by the calculator of the basis (SNR x tank-shape factor), with the given coil values and dead time."""
    f0 = float(head.axis_f(depth)[0])
    probe = ss.Probe(lambda p: bs.cuboid_field(np.asarray(p, float), *head.plate), _FixedCoil(cv, f0), "head")
    lim = ss.Limits(p_peak=p_peak or B["rf_peak_power_min_W"], p_avg=p_avg, t_pre=t_pre, n_tau=0.0, t_fix=t_dead, eta_diff=1.3, n_slices_max=1)
    lst = T180_FINE if t180_list is None else np.atleast_1d(t180_list)
    q = 2 * math.pi * f0 * cv["L"] / cv["R"]
    i_max = math.sqrt(2 * lim.p_peak / cv["R"])
    b1 = head.axis_b1p(depth) * cv["b1_scale"]
    low = max(3 * q / (2 * math.pi * f0), 2 * math.pi / (GAMMA * b1 * i_max))
    if t180_list is None:
        lst = np.concatenate([[low * 1.0001], lst[(lst > low) & (lst < span * low)]])
    per, r = s04bloch.best_per_pulse_length(probe, depth, lim, lst)
    best = None
    for t, row in per.items():
        k = tank_factor(f0, q, t, t_pre)
        if best is None or row["snr_rt_s"] * k > best["snr"]:
            best = dict(row, snr=row["snr_rt_s"] * k, tank=k)
    if best is None:
        raise RuntimeError(f"no protocol within the limits at {depth}")
    return dict(depth=depth, f0=f0, q=q, b1=b1, t180=best["t180"], te=best["te"], t_acq=best["t_acq"], n_echo=best["n_echo"], tr=best["tr"], t_dead=t_dead,
                snr_calculator=best["snr"], tank=best["tank"], p_peak=best["p_peak"], i_peak=best["i_peak"], p_avg=best["p_avg"], nz2=best["nz2"],
                gradient=head.axis_gradient(depth), slice_fwhm_rect=best["slice_fwhm"])


def average_power(proto: dict, cv: dict) -> float:
    """Average RF power (W) of refocusing pulses, as the calculator counts it."""
    i = 2 * math.pi / (GAMMA * proto["b1"] * proto["t180"])
    return proto["n_echo"] * 0.5 * i * i * cv["R"] * proto["t180"] / proto["tr"]


def basis_protocol(head: Head, i: int, cv: dict) -> dict:
    """The sequence table of the design basis at station i; the acquisition window is what the echo spacing leaves."""
    d = float(DEPTHS[i])
    f0 = float(head.axis_f(d)[0])
    t180, te, dead = B["rf_pulse_180_s"][i], B["seq_echo_spacing_s"][i], B["rf_dead_time_passive_s"][i]
    p = dict(depth=d, f0=f0, q=2 * math.pi * f0 * cv["L"] / cv["R"], b1=head.axis_b1p(d) * cv["b1_scale"], t180=t180, te=te, t_dead=dead,
             t_acq=te - t180 - 2 * dead, n_echo=B["seq_echo_count"][i], tr=B["seq_repetition_time_s"][i], gradient=head.axis_gradient(d))
    p["p_avg"] = average_power(p, cv)
    return p


def simulate_window(head: Head, proto: dict, cv: dict, t_pre: float, n: int, *, tissue: str = "muscle", shaped: bool = True, coloured: bool = True,
                    n_rep: int = 3, seed: int = 1, diffusion: bool = True, region=None, motion=None, f_rf=None) -> dict:
    """Explicit simulation of the acceptance measurement: SNR per root second of the 15 mm x 2 mm window (or another region)."""
    d, t180 = proto["depth"], proto["t180"]
    f_rf = float(head.axis_f(d)[0]) if f_rf is None else f_rf
    p, vol, df = sample(head, f_rf, t180, n, region or window_region(d), seed)
    sp = spins_of(head, p, vol, df, tissue, d, cv["b1_scale"], motion=motion is not None, diffusion=diffusion)
    pu = pulses_for(t180, proto["f0"], proto["q"], t_pre, smax=max(3.0, math.ceil(float(sp["s"].max()) * 2) / 2), shaped=shaped, fall=proto.get("fall", 1.0))
    res = bs.run_train(sp, pu, t180, proto["te"], proto["n_echo"], proto["tr"], n_rep, motion=motion, seed=seed)
    w = whitening(res["f"], proto["f0"], proto["q"], t_pre, coloured)
    snr, per_echo, t, s = train_snr(res, proto["t_acq"], w, noise_density(cv, t_pre))
    return dict(snr_shot=snr, snr_rt_s=snr / math.sqrt(proto["tr"]), per_echo=per_echo, res=res, weight=w, shapes=s, t=t, mz=res["mz"], n=len(p))


@contextlib.contextmanager
def timed(label: str):
    import time
    t0 = time.time()
    yield
    print(f"[{time.strftime('%H:%M:%S')}] {label}: {time.time() - t0:.1f} s", flush=True)


# ---------------------------------------------------------------------------------------------- upstream chain values
BUILD1 = "passive, amplifier stays matched"
BUILD2 = "feedback damping and PIN damper, amplifier output open"


def s04_station(depth: float, variant: str = BUILD1) -> dict | None:
    """Dead time, pulse length and receiver noise of the simulated chain (S04), interpolated over its stations."""
    d = UP["S04"]
    if d is None:
        return None
    out = d["outputs"]
    keys = sorted(out["protocol"], key=float)
    z = [float(k) * mm for k in keys]

    def ip(v):
        return float(np.interp(depth, z, v))
    return dict(dead=ip([out["dead_time"][k][variant]["dead_time_s"] for k in keys]), t180=ip([out["protocol"][k][variant]["pulse_length_s"] for k in keys]),
                t_rx=ip([r["t_rx_two_devices_K"] for r in out["receive"]]), snr=ip([out["protocol"][k][variant]["snr_rt_s"] for k in keys]))


def dead_time(depth: float, variant: str = BUILD1) -> float:
    """Dead time after a pulse: the simulated chain (S04) if merged; else the passive rule of the basis (build 2: n/a)."""
    s4 = s04_station(depth, variant)
    if s4 is not None:
        return s4["dead"]
    if variant != BUILD1:
        raise RuntimeError("the damped build needs the record of S04")
    return float(np.interp(depth, DEPTHS, B["rf_dead_time_passive_s"]))


def protocol(head: Head, depth: float, cv: dict, p_avg: float, variant: str = BUILD1, *, t_pre: float | None = None, length_factor: float = 1.0) -> dict:
    """One-frequency protocol at a depth: pulse length of the simulated chain (S04) or longer where the coil values ask for it,
    echo spacing, echo count and repetition from the calculator of the basis under the average-power limit p_avg."""
    t_pre = B["rx_preamp_noise_temperature_budget_K"] if t_pre is None else t_pre
    f0 = float(head.axis_f(depth)[0])
    q = 2 * math.pi * f0 * cv["L"] / cv["R"]
    i_max = min(math.sqrt(2 * B["rf_peak_power_min_W"] / cv["R"]), B["rf_coil_peak_current_max_A"])
    low = max(3 * q / (2 * math.pi * f0), 2 * math.pi / (GAMMA * head.axis_b1p(depth) * cv["b1_scale"] * i_max)) * 1.0001
    s4 = s04_station(depth, variant)
    base = s4["t180"] if s4 is not None else float(np.interp(depth, DEPTHS, B["rf_pulse_180_s"]))
    t180 = max(base, low) * length_factor
    out = calculator(head, depth, cv, dead_time(depth, variant), p_avg, t_pre=t_pre, t180_list=[t180])
    out.update(variant=variant, p_avg_limit=p_avg, t180_floor=low, t_pre=t_pre, fall=1.0 if variant == BUILD1 else 1.0 / B["rf_q_damping_factor_min"])
    return out


# ---------------------------------------------------------------------------------------------- phantoms and regions
def layered(skin: float, fat: float, fluid=None, inclusion=None):
    """Tissue index (into NAMES) of points: skin, fat, then muscle; an optional fluid layer (z0, thickness) and an optional
    fluid cylinder along y (x0, z0, radius)."""
    i_m, i_f, i_s, i_w = NAMES.index("muscle"), NAMES.index("fat"), NAMES.index("skin"), NAMES.index("fluid")

    def index(p):
        z = p[:, 2]
        idx = np.where(z < skin, i_s, np.where(z < skin + fat, i_f, i_m))
        if fluid is not None:
            idx = np.where((z >= fluid[0]) & (z < fluid[0] + fluid[1]), i_w, idx)
        if inclusion is not None:
            idx = np.where((p[:, 0] - inclusion[0]) ** 2 + (z - inclusion[1]) ** 2 < inclusion[2] ** 2, i_w, idx)
        return idx
    return index


def slab(depth: float, half_xy: float = 30 * mm, half_z: float = 7 * mm) -> dict:
    return dict(hx=half_xy, hy=half_xy, z0=max(0.0, depth - half_z), z1=depth + half_z)


def run_region(head: Head, proto: dict, cv: dict, region: dict, tissue, n: int, *, n_rep: int = 3, seed: int = 1, bins=None, n_bin: int = 0, filt=None,
               group=None, phase0: float = 0.0, tau_pre: float = 0.0, f_rf=None, band: float = 4.0, shaped: bool = True, diffusion: bool = True,
               motion=None):
    """A train on the tissue of a region.  tissue: a name or a function points -> index into NAMES; bins: a function
    (points, tissue index) -> bin index (or -1).  Only points within band / (2 t180) of the RF frequency are followed."""
    d, t180 = proto["depth"], proto["t180"]
    f_rf = proto["f0"] if f_rf is None else f_rf
    p, vol, df = sample(head, f_rf, t180, n, region, seed, dmax=band)
    idx = np.full(len(p), NAMES.index(tissue)) if isinstance(tissue, str) else tissue(p)
    sp = spins_of(head, p, vol, df, idx, d, cv["b1_scale"], motion=motion is not None, diffusion=diffusion)
    sp["dw"] = 2 * math.pi * df
    if phase0:
        sp["phase0"] = np.full(len(p), phase0)
    if bins is not None:
        sp["bin"] = np.asarray(bins(p, idx), dtype=np.int64)
    pu = pulses_for(t180, proto["f0"], proto["q"], proto.get("t_pre", 75.0), smax=max(3.0, math.ceil(float(sp["s"].max()) * 2) / 2), shaped=shaped,
                    fall=proto.get("fall", 1.0))
    res = bs.run_train(sp, pu, t180, proto["te"], proto["n_echo"], proto["tr"], n_rep, tau_pre=tau_pre, filt=filt, n_bin=n_bin, group=group,
                       motion=motion, seed=seed)
    res["points"], res["tissue"] = len(p), idx
    return res


def station_filter(head: Head, proto: dict, cv: dict, n: int, seed: int = 1):
    """Matched filter of the station (from the muscle window), the noise density and the window result."""
    r = simulate_window(head, proto, cv, proto.get("t_pre", 75.0), n, seed=seed)
    return matched_filter(r["res"], proto["t_acq"], r["weight"]), noise_density(cv, proto.get("t_pre", 75.0)), r
