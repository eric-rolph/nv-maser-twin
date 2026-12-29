"""Response of a CPMG train with rectangular pulses in inhomogeneous B0 and B1.

Three models of the same sequence, each a check of the others:

* :func:`cpmg_asymptote` and its table (:func:`cpmg_table`,
  :func:`table_lookup`): the asymptotic echo, which is what the calculator
  integrates over the fields of a probe;
* :func:`bloch_cpmg`: the explicit hard-pulse train, isochromat by
  isochromat;
* :func:`cpmg_diffusion`: the same train on a slice in a uniform gradient
  with diffusion (one-dimensional Bloch-Torrey), which checks the decay law
  ``(gamma G TE)^2 D / 12`` of the protocol search.

Offsets are in units of the nominal nutation frequency: ``delta = (w0 - w_rf)
/ w1_nom``, ``s = w1 / w1_nom``, ``w1_nom * t180 = pi``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ._const import GAMMA, GAMMA_BAR

Array = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

#: Rows of the (delta, s) grid evaluated at a time when the table is built:
#: the phase average needs 48 quaternions per point.
_CHUNK = 16384


def q_mul(q2: Any, q1: Any) -> Any:
    """Quaternion product q2*q1 (apply q1 first), arrays (..., 4) as (w, x, y, z)."""
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    return np.stack(
        [
            w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
            w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
            w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
            w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
        ],
        axis=-1,
    )


def q_axis(angle: Any, ax: Any) -> Any:
    """Unit quaternion of a rotation by *angle* about the unit axes *ax* (...,3)."""
    h = 0.5 * angle
    return np.concatenate([np.cos(h)[..., None], np.sin(h)[..., None] * ax], axis=-1)


def q_rot(q: Any, v: Any) -> Any:
    """Rotate vector v (...,3) by unit quaternion q (...,4)."""
    w = q[..., :1]
    u = q[..., 1:]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _asymptote_flat(d: Array, sv: Array, ratio90: float, n_phi: int) -> tuple[Any, Any]:
    """:func:`cpmg_asymptote` for column vectors d, sv of shape (N, 1)."""
    phi = ((np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi)[None, :]
    om = np.sqrt(sv**2 + d**2) + 1e-300  # effective field / w1_nom
    zero = np.zeros_like(om)
    # excitation about x: axis (s, 0, delta) / om, angle om * pi * ratio90
    q_exc = q_axis(om * np.pi * ratio90, np.stack([sv / om, zero, d / om], axis=-1))
    zax = np.stack([zero, zero, np.ones_like(om)], axis=-1)
    # -delta * w1 * 2 t90 / pi = -2 delta ratio90
    q_corr = q_axis(-d * 2.0 * ratio90 * np.ones_like(om), zax)
    m0 = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q_exc.shape[:-1] + (3,))
    m_start = q_rot(q_corr, q_rot(q_exc, m0))  # (N,1,3)
    # refocusing cycle: free(phi) - pulse about y - free(phi)
    q_p = q_axis(om * np.pi, np.stack([zero, sv / om, d / om], axis=-1))  # (N,1,4)
    n_pts, n_p = d.shape[0], phi.shape[1]
    zax_f = np.zeros((n_pts, n_p, 3))
    zax_f[..., 2] = 1.0
    q_f = q_axis(np.broadcast_to(phi, (n_pts, n_p)), zax_f)  # (N,P,4)
    q_c = q_mul(q_f, q_mul(np.broadcast_to(q_p, q_f.shape), q_f))
    u = q_c[..., 1:]
    nrm = np.linalg.norm(u, axis=-1, keepdims=True)
    n = u / np.maximum(nrm, 1e-300)
    proj = np.sum(n * m_start, axis=-1, keepdims=True)
    m_e = n * proj  # (N,P,3)
    mxy = (m_e[..., 0] + 1j * m_e[..., 1]).mean(axis=1)
    # weighted by the in-phase (-y) echo component
    nz2 = (n[..., 2] ** 2 * (-m_e[..., 1])).mean(axis=1)
    return mxy, nz2


def cpmg_asymptote(
    delta: Any, s: Any, ratio90: float = 0.5, n_phi: int = 48
) -> tuple[ComplexArray, Array]:
    """Asymptotic CPMG echo magnetisation for rectangular pulses in inhomogeneous B0 and B1.

    ``t90 = ratio90 * t180``, excitation about x, refocusing about y,
    Hurlimann timing correction (first free interval shortened by
    ``2 t90 / pi``). The magnetisation locks to the axis n of the refocusing
    cycle: ``m_echo = n (n . m_start)``; the result is averaged over the fast
    phase ``phi = (w0 - w_rf)(TE - t180) / 2``, which is uniform for
    TE >> t180.

    Returns the complex transverse magnetisation (``m_x + i m_y`` per unit M0;
    the echo is along -y) and ``<n_z^2 * (-m_y)>``, used for the
    signal-weighted T1/T2 mixing of the echo-train decay.
    """
    delta = np.asarray(delta, float)
    s = np.asarray(s, float)
    shp = delta.shape
    d = delta.ravel()[:, None]
    sv = s.ravel()[:, None]
    mxy = np.empty(d.shape[0], complex)
    nz2 = np.empty(d.shape[0])
    for start in range(0, d.shape[0], _CHUNK):
        part = slice(start, start + _CHUNK)
        mxy[part], nz2[part] = _asymptote_flat(d[part], sv[part], ratio90, n_phi)
    return mxy.reshape(shp), nz2.reshape(shp)


_TABLE: dict[tuple[float, float, int, float, int], tuple[Array, Array, ComplexArray, Array]] = {}


def cpmg_table(
    ratio90: float = 0.5, dmax: float = 10.0, nd: int = 801, smax: float = 4.0, ns: int = 161
) -> tuple[Array, Array, ComplexArray, Array]:
    """Tabulated asymptotic response on a (delta, s) grid; computed once per process."""
    key = (ratio90, dmax, nd, smax, ns)
    if key not in _TABLE:
        d = np.linspace(-dmax, dmax, nd)
        s = np.linspace(0.0, smax, ns)
        dd, ss = np.meshgrid(d, s, indexing="ij")
        m, nz2 = cpmg_asymptote(dd, ss, ratio90)
        _TABLE[key] = (d, s, m, nz2)
    return _TABLE[key]


def table_lookup(delta: Any, s: Any, ratio90: float = 0.5) -> tuple[Any, Any]:
    """Bilinear look-up of the asymptotic response; zero outside the table."""
    d, sg, m, nz2 = cpmg_table(ratio90)
    ci = (np.asarray(delta) - d[0]) / (d[1] - d[0])
    cj = np.asarray(s) / (sg[1] - sg[0])
    inside = (ci >= 0) & (ci <= len(d) - 1) & (cj <= len(sg) - 1)
    coords = np.stack([np.clip(ci, 0, len(d) - 1), np.clip(cj, 0, len(sg) - 1)])
    re = ndimage.map_coordinates(m.real, coords, order=1)
    im = ndimage.map_coordinates(m.imag, coords, order=1)
    n2 = ndimage.map_coordinates(nz2, coords, order=1)
    return np.where(inside, re + 1j * im, 0.0), np.where(inside, n2, 0.0)


# ── explicit Bloch simulations (validation of the asymptote and of the decay law) ──


def rodrigues(m: Any, ax: Any, ang: Any) -> Any:
    """Rotate vectors m (N,3) about unit axes ax (N,3) by angles ang (N,)."""
    c = np.cos(ang)[:, None]
    s = np.sin(ang)[:, None]
    return m * c + np.cross(ax, m) * s + ax * np.sum(ax * m, axis=1, keepdims=True) * (1 - c)


def bloch_cpmg(
    delta: Any,
    s: Any,
    n_echo: int,
    te_t180: float = 8.0,
    ratio90: float = 0.5,
    r1: float = 0.0,
    r2: float = 0.0,
) -> ComplexArray:
    """Explicit hard-pulse CPMG: 90x - [180y]n with finite rectangular pulses, isochromats (delta, s).

    Time unit is t180 (``w1_nom t180 = pi``). r1, r2: relaxation rates per
    t180 applied in the free intervals. Returns the complex transverse
    magnetisation at each echo centre, shape (n_echo, N).
    """
    d = np.asarray(delta, float).ravel() * np.pi
    w1 = np.asarray(s, float).ravel() * np.pi
    n = d.size
    om = np.sqrt(w1**2 + d**2) + 1e-300
    zax = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    m = zax.copy()
    m = rodrigues(m, np.stack([w1 / om, 0 * om, d / om], axis=1), om * ratio90)
    half = 0.5 * (te_t180 - 1.0)

    def free(mm: Any, t: float) -> Any:
        mm = rodrigues(mm, zax, d * t)
        if r1 or r2:
            e2, e1 = math.exp(-r2 * t), math.exp(-r1 * t)
            mm = mm * np.array([e2, e2, e1]) + np.array([0.0, 0.0, 1.0 - e1])
        return mm

    m = free(m, half - 2.0 * ratio90 / np.pi)
    ax180 = np.stack([0 * om, w1 / om, d / om], axis=1)
    out = np.zeros((n_echo, n), complex)
    for k in range(n_echo):
        m = rodrigues(m, ax180, om)
        m = free(m, half)
        out[k] = m[:, 0] + 1j * m[:, 1]
        m = free(m, half)
    return out


def cpmg_diffusion(
    grad: float,
    diff: float,
    t180: float,
    te: float,
    n_echo: int,
    ratio90: float = 0.5,
    b1_scale: float = 1.0,
    n_z: int = 8192,
    span: float = 9.0,
    n_sub: int = 6,
    hard: bool = False,
) -> tuple[Array, float]:
    """Slice-integrated in-phase echo amplitudes of a CPMG train with diffusion.

    One-dimensional Bloch-Torrey: isochromats on a z grid across the excited
    slice of a uniform gradient *grad* (T/m); pulses are exact rotations about
    the local effective field; free precession uses Strang splitting of
    precession in the gradient and diffusion *diff* (m2/s, by FFT).
    ``hard=True`` replaces the finite pulses by ideal instantaneous rotations,
    for which every isochromat decays as ``exp(-n TE (gamma G TE)^2 D / 12)``.

    Returns the amplitudes (arbitrary units, metres of slice) and the half
    width of the grid.
    """
    w1 = np.pi / t180
    f1 = 1.0 / (2 * t180)
    zmax = span * f1 / (GAMMA_BAR * abs(grad))
    z = (np.arange(n_z) - n_z / 2) * (2 * zmax / n_z)
    dw = GAMMA * grad * z
    k = 2 * np.pi * np.fft.fftfreq(n_z, z[1] - z[0])
    m = np.zeros((n_z, 3))
    m[:, 2] = 1.0

    def pulse(mm: Any, phase_axis: str, dur: float) -> Any:
        if hard:
            unit = np.array([1.0, 0, 0]) if phase_axis == "x" else np.array([0, 1.0, 0])
            return rodrigues(mm, np.tile(unit, (n_z, 1)), np.full(n_z, w1 * dur))
        om = np.sqrt((b1_scale * w1) ** 2 + dw**2)
        if phase_axis == "x":
            ax = np.stack([b1_scale * w1 / om, 0 * om, dw / om], 1)
        else:
            ax = np.stack([0 * om, b1_scale * w1 / om, dw / om], 1)
        return rodrigues(mm, ax, om * dur)

    def free(mm: Any, t: float) -> Any:
        if t <= 0:
            return mm
        dt = t / n_sub
        mt = mm[:, 0] + 1j * mm[:, 1]
        mz = mm[:, 2].copy()
        # rotation about +z by dw * dt (same sense as rodrigues about z)
        half = np.exp(1j * dw * dt / 2)
        dec = np.exp(-diff * k * k * dt)
        for _ in range(n_sub):
            mt = mt * half
            mt = np.fft.ifft(np.fft.fft(mt) * dec)
            mt = mt * half
            mz = np.fft.ifft(np.fft.fft(mz) * dec).real
        return np.stack([mt.real, mt.imag, mz], 1)

    t90 = ratio90 * t180
    m = pulse(m, "x", t90)
    if hard:
        m = free(m, te / 2)
        gap = te / 2
    else:
        gap = (te - t180) / 2
        m = free(m, gap - 2 * t90 / np.pi)
    amps = []
    # ideal pulses excite the whole grid: use the core
    core = np.abs(z) < 0.5 * zmax if hard else np.ones(n_z, bool)
    for _ in range(n_echo):
        m = pulse(m, "y", t180)
        m = free(m, gap)
        amps.append(float(-np.sum(m[core, 1]) * (z[1] - z[0])))
        m = free(m, gap)
    return np.array(amps), float(zmax)
