"""Explicit Bloch simulator of the imaging head for S02, S06 and S08: many isochromats, whole echo trains.

Every isochromat sits at a point of the tissue and carries its offset from the RF frequency (rad/s), the B1
scale at that point (B1 over B1 on the axis at the station), a receive weight, the relaxation rates, the
diffusion coefficient and the gradient of |B0|.  A train is

    90(x) - [ TE/2 - 180(y) - TE/2 - echo ] x N          optionally with a phase-encoding echo ahead of it.

What is integrated and how:
  pulses        composite rotation of the tank-shaped envelope, tabulated over (offset, B1 scale) by stepping
                through the envelope, looked up for every isochromat (bilinear in the quaternion);
  relaxation    exact between pulse centres, both T1 regrowth and T2;
  diffusion     a random walk of every isochromat along the local gradient: the step and the time integral of
                the position are drawn from their exact joint normal law, so every coherence pathway decays by
                itself, without a diffusion factor put in by hand.  The phases use intervals between pulse
                centres; the change of the offset during a pulse by diffusion is left out (below 2 % of the
                slice bandwidth);
  motion        a prescribed displacement of the tissue, on the phase and (looked up at every pulse) on the
                offset during the pulse;
  phase cycle   two steps (excitation phase inverted, receiver inverted).  The Bloch equations are linear, so
                the difference of the two steps is the evolution of the transverse part left by the 90 degree
                pulse alone; the mean of the two steps carries the longitudinal part and the regrowth, from
                which the steady state over repetitions follows;
  reception     reciprocity: the weight holds omega0 M0 B1_perp dV.  The signal is collected in bins of the
                offset, from which the echo shape follows by a Fourier sum, or as matched-filter output per
                spatial bin.

The random numbers of an isochromat depend on its index only: results do not depend on the thread count.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

N_CHUNK = 16
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------------------------------------- pulses
def tank_envelope(t_p: float, tau: float, dt: float = 0.01, n_tau: float = 14.0, fall: float = 1.0) -> dict:
    """Envelope of a rectangular drive of length t_p behind a first-order tank of amplitude time constant tau.

    Times in units of the nominal 180 degree length, amplitude in units of the nominal one; pulse area t_p.
    fall: time constant of the decay after the drive over that of the rise (below 1 with a Q damper).
    """
    length = t_p + (n_tau * tau * fall if tau > 0 else 0.0)
    n = int(math.ceil(length / dt))
    h = length / n
    t = (np.arange(n) + 0.5) * h
    if tau <= 0:
        a = np.ones(n)
    else:
        a = np.where(t < t_p, 1.0 - np.exp(-t / tau), (1.0 - math.exp(-t_p / tau)) * np.exp(-(t - t_p) / (tau * fall)))
        a *= t_p / (a.sum() * h)
    return dict(a=a, dt=h, length=length, t_c=float((t * a).sum() / a.sum()), t_p=t_p)


@nb.njit(cache=True, parallel=True)
def _table(delta, s, a, dt, about_y):
    out = np.empty((delta.size, s.size, 4))
    for i in nb.prange(delta.size):
        d = delta[i] * math.pi
        for j in range(s.size):
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            for k in range(a.size):
                w1 = a[k] * s[j] * math.pi
                om = math.sqrt(w1 * w1 + d * d)
                if om == 0.0:
                    continue
                c, sn = math.cos(0.5 * om * dt), math.sin(0.5 * om * dt) / om
                pw, pt, pz = c, sn * w1, sn * d
                px, py = (0.0, pt) if about_y else (pt, 0.0)
                qw, qx, qy, qz = (pw * qw - px * qx - py * qy - pz * qz, pw * qx + px * qw + py * qz - pz * qy,
                                  pw * qy - px * qz + py * qw + pz * qx, pw * qz + px * qy - py * qx + pz * qw)
            out[i, j] = (qw, qx, qy, qz)
    return out


class Pulses:
    """Rotation tables of the 90 and 180 degree pulse, and the free intervals around them (units of t180)."""

    def __init__(self, tau: float, eps: float = -1.0 / math.pi, dmax: float = 8.0, dstep: float = 0.01, smax: float = 3.0,
                 sstep: float = 0.02, dt: float = 0.01, ratio90: float = 0.5, fall: float = 1.0):
        self.tau, self.eps, self.dmax, self.smax = tau, eps, dmax, smax
        self.e90, self.e180 = tank_envelope(ratio90, tau, dt, fall=fall), tank_envelope(1.0, tau, dt, fall=fall)
        nd, ns = int(round(2 * dmax / dstep)) + 1, int(round(smax / sstep)) + 1
        self.delta, self.s = np.linspace(-dmax, dmax, nd), np.linspace(0.0, smax, ns)
        self.q90 = _table(self.delta, self.s, self.e90["a"], self.e90["dt"], False)
        self.q180 = _table(self.delta, self.s, self.e180["a"], self.e180["dt"], True)

    def intervals(self, half: float):
        """Free precession (units of t180) after the 90, before a 180 and after a 180 for a half echo spacing `half`."""
        e9, e1 = self.e90, self.e180
        t_ref = e9["t_c"] + 0.5 * e9["t_p"]
        return half - e1["t_c"] - (e9["length"] - t_ref) + self.eps, half - e1["t_c"], half - (e1["length"] - e1["t_c"])


# ---------------------------------------------------------------------------------------------- kernel
@nb.njit(inline="always")
def _next(state):
    state = (state + np.uint64(0x9E3779B97F4A7C15)) & _MASK
    z = state
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _MASK
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _MASK
    return state, ((z ^ (z >> np.uint64(31))) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@nb.njit(inline="always")
def _matrix(q, fi, fj):
    i, j = int(fi), int(fj)
    i = min(max(i, 0), q.shape[0] - 2)
    j = min(max(j, 0), q.shape[1] - 2)
    a, b = fi - i, fj - j
    w = np.empty(4)
    nrm = 0.0
    for c in range(4):
        w[c] = (1 - a) * ((1 - b) * q[i, j, c] + b * q[i, j + 1, c]) + a * ((1 - b) * q[i + 1, j, c] + b * q[i + 1, j + 1, c])
        nrm += w[c] * w[c]
    nrm = 1.0 / math.sqrt(nrm)
    qw, qx, qy, qz = w[0] * nrm, w[1] * nrm, w[2] * nrm, w[3] * nrm
    return (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
            2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
            2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy))


@nb.njit(cache=True, parallel=True)
def _run(dw, s, wt, r1, r2, dif, gdif, phase0, ibin, gvec, u_mid, u_pulse, moving, q90, q180, dmax, smax, t180, half_s, half_pre,
         f_first, f_before, f_after, p_first, p_before, p_after, n_echo, tr, n_rep, filt, n_bin, igroup, n_group, seed):
    """Returns (spectrum[n_group, n_f], binned[n_group, n_bin], end_mz_weighted, weight)."""
    n, n_f = dw.size, filt.size
    use_bins = n_bin > 0
    spec = np.zeros((N_CHUNK, n_group, 1 if use_bins else n_f), dtype=np.complex128)
    binned = np.zeros((N_CHUNK, n_group, max(1, n_bin)), dtype=np.complex128)
    acc = np.zeros((N_CHUNK, 2))
    nd, ns = q180.shape[0], q180.shape[1]
    w1n = math.pi / t180
    pre = half_pre > 0
    t_seq = n_echo * 2 * half_s + (2 * half_pre if pre else 0.0)
    for ch in nb.prange(N_CHUNK):
        for i in range(ch, n, N_CHUNK):
            state = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.uint64(i) * np.uint64(0x2545F4914F6CDD1D) + np.uint64(1)
            fj = min(s[i] / smax, 1.0) * (ns - 1)
            d0 = dw[i] / w1n
            if abs(d0) >= dmax:
                continue
            fi0 = (d0 + dmax) / (2 * dmax) * (nd - 1)
            m90 = _matrix(q90, fi0, fj)
            m = _matrix(q180, fi0, fj)
            kf = min(n_f - 1, int((d0 + dmax) / (2 * dmax) * n_f))
            e2, e1 = math.exp(-half_s * r2[i]), math.exp(-half_s * r1[i])
            p2, p1 = math.exp(-half_pre * r2[i]), math.exp(-half_pre * r1[i])
            gd = gdif[i]
            walk = dif[i] > 0 and gd != 0.0
            sx, si = math.sqrt(2 * dif[i] * half_s), math.sqrt(dif[i] * half_s**3 / 6.0)
            px, pi_ = math.sqrt(2 * dif[i] * half_pre), math.sqrt(dif[i] * half_pre**3 / 6.0)
            mz0 = 1.0
            for rep in range(n_rep):
                last = rep == n_rep - 1
                # excitation: (0, 0, mz0) -> third column of the rotation
                vx, vy, vz = m90[2] * mz0, m90[5] * mz0, 0.0
                ux, uy, uz = 0.0, 0.0, m90[8] * mz0
                if phase0[i] != 0.0:
                    c, sn = math.cos(phase0[i]), math.sin(phase0[i])
                    vx, vy = c * vx - sn * vy, sn * vx + c * vy
                x = 0.0
                j_half = 0
                n_ref = n_echo + (1 if pre else 0)
                for k in range(n_ref):
                    is_pre = pre and k == 0
                    hh = half_pre if is_pre else half_s
                    a2, a1 = (p2, p1) if is_pre else (e2, e1)
                    for side in range(2):
                        if side == 0:
                            t_free = (p_first if is_pre else f_first) if k == 0 else f_before
                        else:
                            t_free = p_after if is_pre else f_after
                        ph = dw[i] * t_free
                        if walk:
                            state, r_a = _next(state)
                            state, r_b = _next(state)
                            rr = math.sqrt(-2.0 * math.log(1.0 - r_a))
                            n1, n2 = rr * math.cos(2 * math.pi * r_b), rr * math.sin(2 * math.pi * r_b)
                            step = (px if is_pre else sx) * n1
                            integral = (x + 0.5 * step) * hh + (pi_ if is_pre else si) * n2
                            x += step
                            ph += gd * integral
                        if moving:
                            ph += (gvec[i, 0] * u_mid[j_half, 0] + gvec[i, 1] * u_mid[j_half, 1] + gvec[i, 2] * u_mid[j_half, 2]) * hh
                        j_half += 1
                        c, sn = math.cos(ph) * a2, math.sin(ph) * a2
                        vx, vy, vz = c * vx - sn * vy, sn * vx + c * vy, vz * a1
                        ux, uy, uz = c * ux - sn * uy, sn * ux + c * uy, uz * a1 + 1.0 - a1
                        if side == 0:
                            if moving:
                                dd = (dw[i] + gvec[i, 0] * u_pulse[k, 0] + gvec[i, 1] * u_pulse[k, 1] + gvec[i, 2] * u_pulse[k, 2]) / w1n
                                dd = min(max(dd, -dmax), dmax)
                                m = _matrix(q180, (dd + dmax) / (2 * dmax) * (nd - 1), fj)
                            vx, vy, vz = (m[0] * vx + m[1] * vy + m[2] * vz, m[3] * vx + m[4] * vy + m[5] * vz, m[6] * vx + m[7] * vy + m[8] * vz)
                            ux, uy, uz = (m[0] * ux + m[1] * uy + m[2] * uz, m[3] * ux + m[4] * uy + m[5] * uz, m[6] * ux + m[7] * uy + m[8] * uz)
                    if last and not is_pre:
                        g = igroup[k - (1 if pre else 0)]
                        if g >= 0:
                            val = complex(vx, vy) * wt[i]
                            if use_bins:
                                if ibin[i] >= 0:
                                    binned[ch, g, ibin[i]] += val * filt[kf]
                            else:
                                spec[ch, g, kf] += val
                mz0 = 1.0 + (uz - 1.0) * math.exp(-max(tr - t_seq, 0.0) * r1[i])
            acc[ch, 0] += wt[i] * mz0
            acc[ch, 1] += wt[i]
    s_out = np.zeros((n_group, spec.shape[2]), dtype=np.complex128)
    b_out = np.zeros((n_group, binned.shape[2]), dtype=np.complex128)
    for ch in range(N_CHUNK):
        s_out += spec[ch]
        b_out += binned[ch]
    return s_out, b_out, acc[:, 0].sum() / max(acc[:, 1].sum(), 1e-300)


def run_train(spins: dict, pulses: Pulses, t180: float, te: float, n_echo: int, tr: float = 1e9, n_rep: int = 1, *, tau_pre: float = 0.0,
              n_f: int = 256, filt=None, n_bin: int = 0, group=None, motion=None, seed: int = 1, keep=None):
    """One CPMG train on the isochromats `spins`.

    spins: dw, s, wt and optionally r1, r2, dif, gdif (gamma |grad B0|, rad/s/m), phase0, bin, gvec (gamma grad B0, (n, 3)).
    motion: function t -> displacement (3,) in m, or None; the displacement is relative to the time of the 90 degree pulse.
    keep: repetitions of the same train before the recorded one are counted in n_rep.
    Returns dict(spec[n_group, n_f], f[n_f] Hz, binned[n_group, n_bin], mz).
    """
    n = spins["dw"].size
    z = np.zeros(n)
    half = 0.5 * te
    f1, f2, f3 = (x * t180 for x in pulses.intervals(half / t180))
    p1, p2, p3 = (x * t180 for x in pulses.intervals(tau_pre / t180)) if tau_pre > 0 else (0.0, 0.0, 0.0)
    if min(f1, f2, f3) <= 0:
        raise ValueError("echo spacing too short for the pulse")
    if tau_pre > 0:          # the first refocusing pulse belongs to the encoding echo; the train then starts as after any echo
        f_first = f2
    else:
        f_first = f1
    n_ref = n_echo + (1 if tau_pre > 0 else 0)
    moving = motion is not None
    u_mid, u_pulse = np.zeros((2 * n_ref, 3)), np.zeros((n_ref, 3))
    if moving:
        t = 0.0
        gauss = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]), np.array([5.0, 8.0, 5.0]) / 18.0
        for k in range(n_ref):
            hh = tau_pre if (tau_pre > 0 and k == 0) else half
            for side in range(2):
                u_mid[2 * k + side] = sum(w * np.asarray(motion(t + 0.5 * hh * (1 + g))) for g, w in zip(*gauss))
                t += hh
                if side == 0:
                    u_pulse[k] = np.asarray(motion(t))
    igroup = np.arange(n_echo) if group is None else np.asarray(group)
    spec, binned, mz = _run(spins["dw"], spins["s"], spins["wt"], spins.get("r1", z), spins.get("r2", z), spins.get("dif", z), spins.get("gdif", z),
                            spins.get("phase0", z), np.asarray(spins.get("bin", np.zeros(n)), dtype=np.int64), spins.get("gvec", np.zeros((1, 3))) if not moving
                            else spins["gvec"], u_mid, u_pulse, moving, pulses.q90, pulses.q180, pulses.dmax, pulses.smax, t180, half, tau_pre,
                            f_first, f2, f3, p1, p2, p3, n_echo, tr, n_rep,
                            np.ones(n_f, complex) if filt is None else np.asarray(filt, complex), n_bin, igroup.astype(np.int64), int(igroup.max()) + 1, seed)
    fb = (-pulses.dmax + (np.arange(n_f) + 0.5) * 2 * pulses.dmax / n_f) / (2 * t180)
    return dict(spec=spec, f=fb, binned=binned, mz=mz)


# ---------------------------------------------------------------------------------------------- field of cuboids
@nb.njit(cache=True, parallel=True)
def cuboid_field(p, c, h, m):
    """Flux density (T) outside uniformly magnetised cuboids: centres c, half sizes h, mu0 M = m (T), surface-charge closed form."""
    out = np.zeros(p.shape)
    for i in nb.prange(p.shape[0]):
        bx = by = bz = 0.0
        for j in range(c.shape[0]):
            nxx = nyy = nzz = nxy = nxz = nyz = 0.0
            for a in (-1.0, 1.0):
                x = p[i, 0] - c[j, 0] - a * h[j, 0]
                if x == 0.0:
                    x = 1e-15
                for b in (-1.0, 1.0):
                    y = p[i, 1] - c[j, 1] - b * h[j, 1]
                    if y == 0.0:
                        y = 1e-15
                    for d in (-1.0, 1.0):
                        z = p[i, 2] - c[j, 2] - d * h[j, 2]
                        r = math.sqrt(x * x + y * y + z * z)
                        sg = a * b * d
                        nxx -= sg * math.atan(y * z / (x * r))
                        nyy -= sg * math.atan(x * z / (y * r))
                        nzz -= sg * math.atan(x * y / (z * r))
                        nxy += sg * math.asinh(z / math.sqrt(x * x + y * y))
                        nxz += sg * math.asinh(y / math.sqrt(x * x + z * z))
                        nyz += sg * math.asinh(x / math.sqrt(y * y + z * z))
            bx -= nxx * m[j, 0] + nxy * m[j, 1] + nxz * m[j, 2]
            by -= nxy * m[j, 0] + nyy * m[j, 1] + nyz * m[j, 2]
            bz -= nxz * m[j, 0] + nyz * m[j, 1] + nzz * m[j, 2]
        out[i, 0], out[i, 1], out[i, 2] = bx / (4 * math.pi), by / (4 * math.pi), bz / (4 * math.pi)
    return out


@nb.njit(cache=True, parallel=True)
def segment_field(p, a, b):
    """Flux density (T) per ampere of straight segments a -> b (closed form)."""
    out = np.zeros(p.shape)
    for i in nb.prange(p.shape[0]):
        for j in range(a.shape[0]):
            lx, ly, lz = b[j, 0] - a[j, 0], b[j, 1] - a[j, 1], b[j, 2] - a[j, 2]
            rx, ry, rz = p[i, 0] - a[j, 0], p[i, 1] - a[j, 1], p[i, 2] - a[j, 2]
            sx, sy, sz = rx - lx, ry - ly, rz - lz
            cx, cy, cz = ly * rz - lz * ry, lz * rx - lx * rz, lx * ry - ly * rx
            c2 = cx * cx + cy * cy + cz * cz
            if c2 < 1e-30:
                continue
            f = ((lx * rx + ly * ry + lz * rz) / math.sqrt(rx * rx + ry * ry + rz * rz)
                 - (lx * sx + ly * sy + lz * sz) / math.sqrt(sx * sx + sy * sy + sz * sz)) * 1e-7 / c2
            out[i, 0] += f * cx
            out[i, 1] += f * cy
            out[i, 2] += f * cz
    return out
