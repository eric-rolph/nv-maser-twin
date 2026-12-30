"""sv - own first-principles code of verifier S (signal chain of the imaging head).

Written from the physics for the verification of the design basis (DESIGN_BASIS.md, sections 6.2 to 6.7,
8.1 and 8.2).  Nothing here imports the panel's, the first verifiers' or the chief engineer's code
(sslib, vlib, rxlib, syslib, basis_data, c1, c2).  The design values of the basis (cube size, pitch,
stand-off, coil radii, protocol numbers) are read as data.

Contents
  constants and the geometry of the basis
  plate_b            closed-form field of the plate of cubes (uniformly charged rectangles)
  loop_field, loop_aphi   circular filament, elliptic integrals
  FieldMap           |B0| and B1 perpendicular to B0 on a grid, cubic-spline interpolation
  rotation helpers   right-handed rotation dM/dt = Omega x M, Omega = (w1 cos p, w1 sin p, dw)
  Pulse              rectangular or arbitrary-envelope pulse in the interaction picture
  cpmg_train         explicit Monte Carlo Bloch simulation of a CPMG train (finite pulses, static gradient,
                     T1, T2, free diffusion by an exact random walk), echo shapes in time
  cpmg_asymptote     the locked (asymptotic) echo magnetisation averaged over the fast phase
  matched_snr2       matched filter over a finite acquisition window in white or coloured noise

Conventions: SI units; z = 0 is the skin, tissue at z > 0, the probe at z < 0; B0 on the axis along +x.
Signal = peak EMF at the coil terminals, noise = one-sided voltage density 4 k T R, SNR = amplitude over
its standard deviation, so that SNR^2 = integral |A(t)|^2 dt / N0 for white noise.

Run:  (library; every study s*/run.py imports it)
"""
from __future__ import annotations

import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json

import numpy as np
from scipy import ndimage, special

# ------------------------------------------------------------------------------------------ constants
GAMMA = 2.6752218708e8            # proton gyromagnetic ratio, rad/s/T (CODATA 2022)
GBAR = GAMMA / (2.0 * math.pi)    # 42.577478 MHz/T
MU0 = 1.25663706127e-6
KB = 1.380649e-23
HBAR = 1.054571817e-34
NA = 6.02214076e23
RHO_CU = 1.72e-8                  # ohm m; the value of the basis models, kept so that resistances compare
mm = 1e-3

# ------------------------------------------------------------------------------------------ the basis as data
CUBE = 12.7 * mm                  # REQ-PLT-002
JOINT = 0.05 * mm                 # REQ-PLT-003
FACE = 7.0 * mm                   # REQ-PLT-004, skin to magnet face
BR = 1.45                         # T, plate_remanence_T
NY = 8
COIL_RADII = np.linspace(9.0 * mm, 18.0 * mm, 5)     # REQ-RFC-001
COIL_Z = -1.2 * mm                # REQ-RFC-002, wire centre
WIRE_D = 1.0 * mm
SHIELD_Z = COIL_Z - 4.5 * mm      # REQ-RFC-003, front face of the foil
FOIL_T = 35e-6
DEPTHS_MM = (5, 10, 15, 20)
T_COIL, T_BODY, T_PRE = 300.0, 310.0, 75.0
TISSUE = {  # as defined by the imaging memo (E there); T1 of muscle = A f^B (Bottomley 1984 constants)
    "muscle": dict(pd=0.80, t2=0.039, d=1.5e-9, t1_ab=(0.000455, 0.4203)),
    "fluid": dict(pd=1.00, t2=0.5, d=2.7e-9, t1=1.5),
}


def tissue_t1(name: str, f0: float) -> float:
    t = TISSUE[name]
    if "t1" in t:
        return t["t1"]
    a, b = t["t1_ab"]
    return a * f0 ** b


def m0_per_tesla(temp_k: float = 310.15) -> float:
    """Curie law for water protons, A/m per tesla: n gamma^2 hbar^2 I (I + 1) / (3 k T), I = 1/2.

    Water density 993.3 kg/m3 at 37 C and 998.2 at 20 C (linear in between); 18.01528 g/mol, two protons.
    """
    rho = 998.2 + (993.3 - 998.2) * (temp_k - 293.15) / 17.0
    n_h = 2.0 * rho / 0.01801528 * NA
    return n_h * GAMMA ** 2 * HBAR ** 2 * 0.75 / (3.0 * KB * temp_k)


# ------------------------------------------------------------------------------------------ plate of cubes
def plate_cubes(nx: int, ny: int = NY, joint: float = JOINT):
    p = CUBE + joint
    return (np.arange(nx) - (nx - 1) / 2.0) * p, (np.arange(ny) - (ny - 1) / 2.0) * p


def plate_b(pts, nx: int, ny: int = NY, joint: float = JOINT, face: float = FACE, br: float = BR):
    """B (N, 3) in tesla outside a plate of nx x ny x 1 cubes, each polarised along +x.

    Each cube is replaced by two uniformly charged rectangles (its faces normal to x, density +-br):
    B = (1 / 4 pi) integral sigma (r - r') / |r - r'|^3 dS'.  For a rectangle in the plane x = xf with
    corners (y_j, z_k), X = x - xf, Y_j = y - y_j, Z_k = z - z_k, R = sqrt(X^2 + Y^2 + Z^2):
      Bx = +sigma / 4 pi * sum (-1)^(j+k) atan(Y_j Z_k / (X R))
      By = -sigma / 4 pi * sum (-1)^(j+k) ln(Z_k + R)
      Bz = -sigma / 4 pi * sum (-1)^(j+k) ln(Y_j + R)
    """
    p = np.atleast_2d(np.asarray(pts, float))
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    xs, ys = plate_cubes(nx, ny, joint)
    h = CUBE / 2.0
    zk = (z - (-face - CUBE), z - (-face))
    out = np.zeros_like(p)
    for yc in ys:
        yj = (y - (yc - h), y - (yc + h))
        y2 = (yj[0] ** 2, yj[1] ** 2)
        for xc in xs:
            for xf, sig in ((xc + h, 1.0), (xc - h, -1.0)):
                xx = x - xf
                xx = np.where(xx == 0.0, 1e-15, xx)
                x2 = xx * xx
                for j in range(2):
                    for k in range(2):
                        sgn = sig * (1.0 if (j + k) % 2 == 0 else -1.0)
                        r = np.sqrt(x2 + y2[j] + zk[k] ** 2)
                        out[:, 0] += sgn * np.arctan(yj[j] * zk[k] / (xx * r))
                        out[:, 1] -= sgn * np.log(zk[k] + r)
                        out[:, 2] -= sgn * np.log(yj[j] + r)
    return out * (br / (4.0 * math.pi))


def plate_axis(nx: int, depths_m, h: float = 0.05 * mm, **kw):
    """|B0| and d|B0|/dz on the axis."""
    z = np.atleast_1d(np.asarray(depths_m, float))
    f = lambda zz: np.linalg.norm(plate_b(np.stack([0 * zz, 0 * zz, zz], 1), nx, **kw), axis=1)
    return f(z), (f(z + h) - f(z - h)) / (2 * h)


# ------------------------------------------------------------------------------------------ circular filament
def loop_field(rho, z, a: float, z0: float):
    """(B_rho, B_z) per ampere of a circular filament of radius a in the plane z = z0 (axis z)."""
    rho = np.asarray(rho, float)
    zeta = np.asarray(z, float) - z0
    q = (a + rho) ** 2 + zeta ** 2
    d2 = np.maximum((a - rho) ** 2 + zeta ** 2, 1e-30)
    pm = d2 / q                                   # 1 - m
    kk = special.ellipkm1(pm)
    ee = special.ellipe(1.0 - pm)
    pref = MU0 / (2.0 * math.pi * np.sqrt(q))
    bz = pref * (kk + (a * a - rho ** 2 - zeta ** 2) / d2 * ee)
    rs = np.where(rho > 1e-12, rho, 1.0)
    br = np.where(rho > 1e-12, pref * zeta / rs * (-kk + (a * a + rho ** 2 + zeta ** 2) / d2 * ee), 0.0)
    return br, bz


def loop_aphi(rho, z, a: float, z0: float):
    """Azimuthal vector potential per ampere (T m) of the same filament."""
    rho = np.asarray(rho, float)
    zeta = np.asarray(z, float) - z0
    q = (a + rho) ** 2 + zeta ** 2
    m = np.clip(4.0 * a * rho / q, 0.0, 1.0 - 1e-15)
    kk = special.ellipk(m)
    ee = special.ellipe(m)
    g = np.where(m < 1e-3, math.pi * m * m / 32.0 * (1.0 + 0.75 * m), (1.0 - 0.5 * m) * kk - ee)
    rs = np.maximum(rho, 1e-12)
    return MU0 / math.pi * np.sqrt(a / rs) * g / np.sqrt(np.maximum(m, 1e-300))


def coil_loops(shield: bool = True):
    """(radius, z, sign) of the five turns and, with shield, of their images in a perfect plane at SHIELD_Z."""
    out = [(float(a), COIL_Z, 1.0) for a in COIL_RADII]
    if shield:
        out += [(float(a), 2.0 * SHIELD_Z - COIL_Z, -1.0) for a in COIL_RADII]
    return out


def coil_b1(pts, loops=None):
    """B1 (N, 3) per ampere of the coil (default: five turns over a perfect shield)."""
    p = np.atleast_2d(np.asarray(pts, float))
    rho = np.hypot(p[:, 0], p[:, 1])
    rs = np.where(rho > 1e-12, rho, 1.0)
    br = np.zeros(len(p))
    bz = np.zeros(len(p))
    for a, z0, s in (loops if loops is not None else coil_loops()):
        r_, z_ = loop_field(rho, p[:, 2], a, z0)
        br += s * r_
        bz += s * z_
    return np.stack([br * p[:, 0] / rs, br * p[:, 1] / rs, bz], axis=1)


# ------------------------------------------------------------------------------------------ field map
class FieldMap:
    """|B0|, |grad |B0|| and B1 perpendicular to B0 on a grid, with tricubic interpolation.

    The grid covers 0 <= x, y <= half_xy and z_lo <= z <= z_hi; the fields are even in x and y, so the
    data are mirrored before the spline is built.
    """

    def __init__(self, nx: int, half_xy: float, z_lo: float, z_hi: float, dxy: float, dz: float, loops=None, **plate_kw):
        self.nx = nx
        ax = np.arange(0.0, half_xy + 0.5 * dxy, dxy)
        az = np.arange(z_lo, z_hi + 0.5 * dz, dz)
        gx, gy, gz = np.meshgrid(ax, ax, az, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        b0 = plate_b(pts, nx, **plate_kw)
        b0m = np.linalg.norm(b0, axis=1)
        b1 = coil_b1(pts, loops)
        bh = b0 / b0m[:, None]
        b1p = np.sqrt(np.maximum(np.sum(b1 * b1, axis=1) - np.sum(b1 * bh, axis=1) ** 2, 0.0))
        shp = gx.shape
        b0m = b0m.reshape(shp)
        b1p = b1p.reshape(shp)
        full = lambda q: np.concatenate([np.concatenate([q[:0:-1, :0:-1], q[:0:-1, :]], axis=1),
                                         np.concatenate([q[:, :0:-1], q], axis=1)], axis=0)
        self.dxy, self.dz, self.z_lo, self.half = dxy, dz, z_lo, ax[-1]
        b0f = full(b0m)
        gxx, gyy, gzz = np.gradient(b0f, dxy, dxy, dz, edge_order=2)
        self._c_b0 = ndimage.spline_filter(b0f, order=3, mode="nearest")
        self._c_b1 = ndimage.spline_filter(full(b1p), order=3, mode="nearest")
        self._c_g = ndimage.spline_filter(np.sqrt(gxx ** 2 + gyy ** 2 + gzz ** 2), order=3, mode="nearest")

    def _coords(self, p):
        p = np.atleast_2d(p)
        return np.stack([(p[:, 0] + self.half) / self.dxy, (p[:, 1] + self.half) / self.dxy, (p[:, 2] - self.z_lo) / self.dz])

    def b0(self, p):
        return ndimage.map_coordinates(self._c_b0, self._coords(p), order=3, mode="nearest", prefilter=False)

    def b1p(self, p):
        return ndimage.map_coordinates(self._c_b1, self._coords(p), order=3, mode="nearest", prefilter=False)

    def grad(self, p):
        return ndimage.map_coordinates(self._c_g, self._coords(p), order=3, mode="nearest", prefilter=False)


# ------------------------------------------------------------------------------------------ rotations
def rot_matrices(om):
    """Rotation matrices (N, 3, 3) for rotation vectors om (N, 3), right-handed: dM/dt = Omega x M."""
    om = np.asarray(om, float)
    th = np.sqrt(np.sum(om * om, axis=1))
    n = om / np.maximum(th, 1e-300)[:, None]
    c, s = np.cos(th), np.sin(th)
    cc = 1.0 - c
    n0, n1, n2 = n[:, 0], n[:, 1], n[:, 2]
    r = np.empty((len(th), 3, 3))
    r[:, 0, 0] = c + n0 * n0 * cc
    r[:, 0, 1] = n0 * n1 * cc - n2 * s
    r[:, 0, 2] = n0 * n2 * cc + n1 * s
    r[:, 1, 0] = n1 * n0 * cc + n2 * s
    r[:, 1, 1] = c + n1 * n1 * cc
    r[:, 1, 2] = n1 * n2 * cc - n0 * s
    r[:, 2, 0] = n2 * n0 * cc - n1 * s
    r[:, 2, 1] = n2 * n1 * cc + n0 * s
    r[:, 2, 2] = c + n2 * n2 * cc
    return r


def rz_sandwich(r, ang):
    """Rz(ang) R Rz(ang) for matrices r (N, 3, 3) and angles ang (N,)."""
    c, s = np.cos(ang), np.sin(ang)
    z = np.zeros((len(ang), 3, 3))
    z[:, 0, 0], z[:, 0, 1], z[:, 1, 0], z[:, 1, 1], z[:, 2, 2] = c, -s, s, c, 1.0
    return np.matmul(z, np.matmul(r, z))


def apply(r, m):
    """r (N, 3, 3) applied to m (N, 3)."""
    return np.stack([r[:, 0, 0] * m[:, 0] + r[:, 0, 1] * m[:, 1] + r[:, 0, 2] * m[:, 2],
                     r[:, 1, 0] * m[:, 0] + r[:, 1, 1] * m[:, 1] + r[:, 1, 2] * m[:, 2],
                     r[:, 2, 0] * m[:, 0] + r[:, 2, 1] * m[:, 1] + r[:, 2, 2] * m[:, 2]], axis=1)


# ------------------------------------------------------------------------------------------ pulses
class Pulse:
    """A pulse of nominal on-resonance nutation rate w1 (rad/s, B1 scale 1) and RF phase `phase`.

    env_t, env_a: None for a rectangle of length t_burst; otherwise piecewise-constant complex envelope
    samples env_a (relative to w1) on consecutive steps of lengths env_t (their sum is the duration of the
    propagator, burst plus tail).  The pulse is kept in the interaction picture
        P~(dw, s) = Rz(-dw T / 2) P(dw, s) Rz(-dw T / 2),   T = duration,
    so that the surrounding free precession runs over the whole time axis and P~ acts at the mid time.
    """

    def __init__(self, w1: float, phase: float, t_burst: float, env_t=None, env_a=None):
        self.w1, self.phase, self.t_burst = w1, phase, t_burst
        self.env_t = None if env_t is None else np.asarray(env_t, float)
        self.env_a = None if env_a is None else np.asarray(env_a, complex)
        self.duration = t_burst if env_t is None else float(self.env_t.sum())
        self._grid = None

    def ptilde(self, dw, s):
        """Interaction-picture propagator for offsets dw (rad/s) and B1 scales s (arrays of equal length)."""
        dw = np.asarray(dw, float)
        s = np.asarray(s, float)
        if self.env_t is None:
            om = np.stack([s * self.w1 * math.cos(self.phase), s * self.w1 * math.sin(self.phase), dw], axis=1) * self.t_burst
            r = rot_matrices(om)
        else:
            r = None
            for dt, a in zip(self.env_t, self.env_a):
                ph = self.phase + np.angle(a) if a != 0 else self.phase
                w = s * self.w1 * abs(a)
                step = rot_matrices(np.stack([w * math.cos(ph), w * math.sin(ph), dw], axis=1) * dt)
                r = step if r is None else np.matmul(step, r)
        return rz_sandwich(r, -0.5 * dw * self.duration)

    def build_grid(self, f_lo: float, f_hi: float, df: float, s_lo: float, s_hi: float, ds: float):
        """Tabulate P~ on a grid of offset frequency (Hz) and B1 scale for bilinear interpolation."""
        fa = np.arange(f_lo, f_hi + 0.5 * df, df)
        sa = np.arange(s_lo, s_hi + 0.5 * ds, ds)
        gf, gs = np.meshgrid(fa, sa, indexing="ij")
        p = self.ptilde(2 * math.pi * gf.ravel(), gs.ravel()).reshape(len(fa), len(sa), 3, 3)
        self._grid = (fa[0], df, len(fa), sa[0], ds, len(sa), p)

    def at(self, dw, s):
        """P~ for every walker: exact for rectangles, bilinear from the grid for shaped pulses."""
        if self.env_t is None or self._grid is None:
            return self.ptilde(dw, s)
        f0, df, nf, s0, ds, ns, p = self._grid
        u = np.clip((dw / (2 * math.pi) - f0) / df, 0.0, nf - 1.000001)
        v = np.clip((s - s0) / ds, 0.0, ns - 1.000001)
        i = u.astype(int)
        j = v.astype(int)
        a = (u - i)[:, None, None]
        b = (v - j)[:, None, None]
        return ((1 - a) * (1 - b) * p[i, j] + a * (1 - b) * p[i + 1, j] + (1 - a) * b * p[i, j + 1] + a * b * p[i + 1, j + 1])

    def apply(self, m, dw, s):
        """P~ applied to the magnetisation vectors m (N, 3) of walkers with offsets dw and B1 scales s.

        Rectangles are exact.  For tabulated pulses the bilinear table is orthogonal only to second order in the grid
        step (about 5e-4 per pulse for a step of 0.02 in the B1 scale), which would act as a slow artificial decay over a
        long train; the length of every vector is therefore restored after the pulse.
        """
        if self.env_t is None or self._grid is None:
            if self.env_t is not None:
                return apply(self.ptilde(dw, s), m)
            a = -0.5 * dw * self.duration
            c, sn = np.cos(a), np.sin(a)
            v = np.stack([c * m[:, 0] - sn * m[:, 1], sn * m[:, 0] + c * m[:, 1], m[:, 2]], axis=1)
            w = s * self.w1 * self.t_burst
            v = rotate(v, np.stack([w * math.cos(self.phase), w * math.sin(self.phase), dw * self.t_burst], axis=1))
            return np.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1)
        out = apply(self.at(dw, s), m)
        scale = np.sqrt(np.sum(m * m, axis=1) / np.maximum(np.sum(out * out, axis=1), 1e-300))
        return out * scale[:, None]


def rotate(m, om):
    """Vectors m (N, 3) rotated by the rotation vectors om (N, 3) (Rodrigues, right-handed)."""
    th = np.sqrt(np.sum(om * om, axis=1))
    n = om / np.maximum(th, 1e-300)[:, None]
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    return m * c + np.cross(n, m) * s + n * (np.sum(n * m, axis=1, keepdims=True) * (1.0 - c))


def tank_envelope(t_burst: float, tau: float, n_burst: int = 60, n_tail: int = 60, tail_tau: float = 8.0, tau_fall: float | None = None):
    """First-order tank: rise 1 - exp(-t / tau) during the burst, exponential fall afterwards.

    Returns step lengths and step-averaged amplitudes (exact averages over each step, so that the pulse
    area is exact apart from the truncated tail, which is added to the last step).
    """
    tf = tau if tau_fall is None else tau_fall
    eb = np.linspace(0.0, t_burst, n_burst + 1)
    rise = (eb[1:] - eb[:-1]) + tau * (np.exp(-eb[1:] / tau) - np.exp(-eb[:-1] / tau))      # integral of 1 - e^(-t/tau)
    a_end = 1.0 - math.exp(-t_burst / tau)
    # tail steps equal in amplitude decrement, out to tail_tau fall-time constants
    et = -tf * np.log(np.linspace(1.0, math.exp(-tail_tau), n_tail + 1))
    fall = a_end * tf * (np.exp(-et[:-1] / tf) - np.exp(-et[1:] / tf))
    fall[-1] += a_end * tf * math.exp(-tail_tau)                                            # the truncated remainder
    dt = np.concatenate([eb[1:] - eb[:-1], et[1:] - et[:-1]])
    return dt, np.concatenate([rise, fall]) / dt


# ------------------------------------------------------------------------------------------ CPMG Monte Carlo
def cpmg_train(dw0, s, w, p90: Pulse, p180: Pulse, te: float, n_echo: int, t_ref_offsets, *, eps: float = 0.0,
               t1: float | None = None, t2: float | None = None, d_freq=None, rng=None, keep=None,
               n_bins: int = 0, f_bin_lo: float = 0.0, f_bin_hi: float = 0.0, out_from: int = 0, mz0=None, final=None):
    """Explicit CPMG train for walkers with initial offsets dw0 (rad/s), B1 scales s and receive weights w.

    Timing (burst = the time the transmitter drives):  90 burst, free interval
        d1 = (te - t180) / 2 - (2 / pi) t90 + eps,
    then 180 bursts every te; the echo reference time is midway between the centres of consecutive 180 bursts.
    d_freq: None, or per-walker diffusion coefficient of the offset frequency, (gamma G)^2 D in (rad/s)^2 / s;
    the walk is exact for free diffusion in a uniform gradient (end point and time integral of each interval
    drawn from their joint Gaussian law).  t1, t2: relaxation (None = off).
    Returns the complex echo signal sum_j w_j M+_j exp(i dw_j t') on the times t_ref_offsets for every echo
    from out_from on (n_echo, n_t; earlier rows are zero), and optionally the per-walker M+ at the echo centres
    listed in `keep`.  n_bins > 0: the sum is taken over a histogram of the offsets between f_bin_lo and f_bin_hi (Hz).
    mz0: longitudinal magnetisation per walker at the start (default 1); final: a dict that receives the magnetisation
    vectors 'm' and the offsets 'dw' at the end of the train (for the recovery between repetitions).
    """
    n = len(dw0)
    dw = np.array(dw0, float)
    m = np.zeros((n, 3))
    m[:, 2] = 1.0 if mz0 is None else mz0
    t90, t180 = p90.t_burst, p180.t_burst
    l90, l180 = p90.duration - t90, p180.duration - t180        # tails
    d1 = 0.5 * (te - t180) - (2.0 / math.pi) * t90 + eps
    tt = np.asarray(t_ref_offsets, float)
    out = np.zeros((n_echo, len(tt)), complex)
    kept = {}
    sig = None if d_freq is None else np.sqrt(2.0 * np.asarray(d_freq, float))
    if n_bins:
        fb = f_bin_lo + (np.arange(n_bins) + 0.5) * (f_bin_hi - f_bin_lo) / n_bins
        phase_matrix = np.exp(2j * math.pi * np.outer(tt, fb))

    def free(dt_):
        nonlocal dw, m
        if dt_ <= 0:
            raise ValueError("negative free interval: te too short for the pulse tails")
        if sig is None:
            ph = dw * dt_
        else:
            step = sig * math.sqrt(dt_) * rng.standard_normal(n)
            ph = (dw + 0.5 * step) * dt_ + sig * dt_ ** 1.5 / math.sqrt(12.0) * rng.standard_normal(n)
            dw = dw + step
        c, s_ = np.cos(ph), np.sin(ph)
        mx = c * m[:, 0] - s_ * m[:, 1]
        my = s_ * m[:, 0] + c * m[:, 1]
        if t2 is not None:
            e2 = math.exp(-dt_ / t2)
            mx *= e2
            my *= e2
        mz = m[:, 2]
        if t1 is not None:
            e1 = math.exp(-dt_ / t1)
            mz = 1.0 + (mz - 1.0) * e1
        m = np.stack([mx, my, mz], axis=1)

    m = p90.apply(m, dw, s)
    free(d1 + 0.5 * (t180 + t90) + 0.5 * (l180 - l90))          # centre of the 90 propagator to centre of the first 180 propagator
    for k in range(n_echo):
        m = p180.apply(m, dw, s)
        free(0.5 * te - 0.5 * l180)
        mp = (m[:, 0] + 1j * m[:, 1]) * w
        if k < out_from:
            pass
        elif n_bins:
            idx = np.clip(((dw / (2 * math.pi) - f_bin_lo) / (f_bin_hi - f_bin_lo) * n_bins).astype(int), 0, n_bins - 1)
            g = np.bincount(idx, weights=mp.real, minlength=n_bins) + 1j * np.bincount(idx, weights=mp.imag, minlength=n_bins)
            out[k] = phase_matrix @ g
        else:
            for i, t_ in enumerate(tt):
                out[k, i] = np.sum(mp * np.exp(1j * dw * t_))
        if keep is not None and k in keep:
            kept[k] = (m[:, 0] + 1j * m[:, 1]).copy()
        free(0.5 * te + 0.5 * l180)
    if final is not None:
        final["m"], final["dw"] = m, dw
    return (out, kept) if keep is not None else out


def cpmg_asymptote(dw, s, p90: Pulse, p180: Pulse, te: float, n_phi: int = 64):
    """Asymptotic echo magnetisation M+ (complex, per isochromat) of a long CPMG train, averaged over the fast phase.

    Same timing as cpmg_train with eps = 0.  One cycle runs from one echo reference time to the next:
    U = Rz(dw t_after + phi) P~ Rz(dw t_before + phi); the magnetisation locks to the axis n of U, so the echo is
    n (n . m_start) with m_start the excited magnetisation carried to the reference time one cycle before the first
    echo.  phi stands for the phase dw (te / 2) modulo 2 pi, which varies so fast with position that it is averaged.
    (The explicit train of cpmg_train shows the same average only after smoothing over several periods of that phase.)
    """
    dw = np.asarray(dw, float)
    s = np.asarray(s, float)
    n = len(dw)
    t90, t180 = p90.t_burst, p180.t_burst
    l90, l180 = p90.duration - t90, p180.duration - t180
    d1 = 0.5 * (te - t180) - (2.0 / math.pi) * t90
    t_first = d1 + 0.5 * (t180 + t90) + 0.5 * (l180 - l90)
    t_after, t_before = 0.5 * te - 0.5 * l180, 0.5 * te + 0.5 * l180
    m0 = np.zeros((n, 3))
    m0[:, 2] = 1.0
    m = apply(p90.ptilde(dw, s), m0)
    ang = dw * (t_first - t_before)
    c, sn = np.cos(ang), np.sin(ang)
    ms = np.stack([c * m[:, 0] - sn * m[:, 1], sn * m[:, 0] + c * m[:, 1], m[:, 2]], axis=1)
    p = p180.ptilde(dw, s)

    def rz(a):
        z = np.zeros((n, 3, 3))
        z[:, 0, 0], z[:, 0, 1], z[:, 1, 0], z[:, 1, 1], z[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0
        return z

    acc = np.zeros(n, complex)
    for k in range(n_phi):
        phi = 2.0 * math.pi * (k + 0.5) / n_phi
        u = np.matmul(rz(dw * t_after + phi), np.matmul(p, rz(dw * t_before + phi)))
        ax = np.stack([u[:, 2, 1] - u[:, 1, 2], u[:, 0, 2] - u[:, 2, 0], u[:, 1, 0] - u[:, 0, 1]], axis=1)
        ax /= np.maximum(np.sqrt(np.sum(ax * ax, axis=1, keepdims=True)), 1e-300)
        me = ax * np.sum(ax * ms, axis=1, keepdims=True)
        acc += me[:, 0] + 1j * me[:, 1]
    return acc / n_phi


# ------------------------------------------------------------------------------------------ matched filter
def noise_cov(n: int, fs: float, n_white: float, n_f2: float = 0.0):
    """Covariance of n complex baseband samples at rate fs for the one-sided density n_white + n_f2 f^2."""
    k = np.arange(n)
    d = k[:, None] - k[None, :]
    c = np.zeros((n, n))
    np.fill_diagonal(c, n_white * fs + n_f2 * fs ** 3 / 12.0)
    off = d != 0
    c[off] = n_f2 * fs ** 3 * (-1.0) ** d[off] / (2.0 * math.pi ** 2 * d[off] ** 2)
    return c


def matched_snr2(sig, fs: float, n_white: float, n_f2: float = 0.0):
    """SNR^2 of the best linear estimate of the amplitude of the known waveform `sig` (complex samples at fs)."""
    sig = np.asarray(sig, complex)
    if n_f2 == 0.0:
        return float(np.sum(np.abs(sig) ** 2) / (n_white * fs))
    c = noise_cov(len(sig), fs, n_white, n_f2)
    return float(np.real(np.vdot(sig, np.linalg.solve(c, sig))))


def dump(path: str, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, complex):
            return [o.real, o.imag]
        raise TypeError(type(o))
    with open(path, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=conv)
