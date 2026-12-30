"""The commissioning procedure of magnet XA, simulated with the observables that will exist (S15).

Stage 1, empty bore.  An NMR micro-probe measures |B| on a grid (noise per point, position error of every
point).  A harmonic polynomial is fitted to the map and predicts the field over the diamond; whole cubes are
then chosen for the 60 sites of the tray so that the predicted spread over the diamond is smallest.  The map
is repeated with the cubes in place and single cubes are moved (up to three passes).  The real cubes differ
from the catalogue cube in moment, direction and place.

Stage 2, resonator and diamond installed.  Only the width of the ODMR line of the diamond is observed.  For
each of the eight coil modes two spectra are taken at a step up and a step down; the variance of the field
over the diamond is quadratic in the mode currents with a curvature known from the coil geometry, so the
sixteen widths give the currents by bounded least squares with a power term.  Three passes, 48 spectra.

Nothing of the panel's or the verifiers' code is imported.
"""
from __future__ import annotations

import math

import numpy as np
import xalib as xa
from numba import njit
from scipy.optimize import lsq_linear

RHO_CU = 1.72e-8          # ohm m, copper at room temperature (handbook value)
A14_HZ = 2.14e6           # 14N hyperfine splitting of the line (Felton 2009, as used by the gain-medium memo)


# ---------------------------------------------------------------------------------- small helpers
def loop_field(pts, centre, normal, radius, turns=1.0, nseg=360):
    """Biot-Savart field per ampere (T/A) of a circular loop built from nseg straight segments."""
    pts = np.atleast_2d(np.asarray(pts, float))
    nrm = np.asarray(normal, float)
    nrm = nrm / np.linalg.norm(nrm)
    t1 = np.cross(nrm, [0.0, 0.0, 1.0])
    if np.linalg.norm(t1) < 1e-9:
        t1 = np.array([1.0, 0.0, 0.0])
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    ang = (np.arange(nseg) + 0.5) * 2 * math.pi / nseg
    # mid-points on the circle whose inscribed polygon has the same area as the circle would over-estimate;
    # the mid-point rule on the circle itself converges as nseg^-2 and is checked against magpylib in run.py
    mid = np.asarray(centre, float) + radius * (np.outer(np.cos(ang), t1) + np.outer(np.sin(ang), t2))
    dl = radius * (2 * math.pi / nseg) * (-np.outer(np.sin(ang), t1) + np.outer(np.cos(ang), t2))
    out = np.zeros_like(pts)
    for m, d in zip(mid, dl):
        r = pts - m
        out += np.cross(d, r) / (np.linalg.norm(r, axis=1) ** 3)[:, None]
    return 1e-7 * turns * out


def harmonic_basis(degree: int):
    """Homogeneous harmonic polynomials up to `degree`: list of (exponents (m, 3), coefficients (m, 2 l + 1)).
    Built as the null space of the Laplacian on the monomials of each degree."""
    out = []
    for deg in range(degree + 1):
        mono = [(a, b, deg - a - b) for a in range(deg + 1) for b in range(deg + 1 - a)]
        if deg < 2:
            out.append((np.array(mono), np.eye(len(mono))))
            continue
        low = [(a, b, deg - 2 - a - b) for a in range(deg - 1) for b in range(deg - 1 - a)]
        lap = np.zeros((len(low), len(mono)))
        for j, e in enumerate(mono):
            for ax in range(3):
                if e[ax] >= 2:
                    t = list(e)
                    t[ax] -= 2
                    lap[low.index(tuple(t)), j] += e[ax] * (e[ax] - 1)
        _, s, vt = np.linalg.svd(lap)
        out.append((np.array(mono), vt[len(low):].T))
    return out


def harmonic_matrix(basis, pts, scale=1e-3):
    """Design matrix (P, n) of the harmonic polynomials at the points pts (coordinates divided by scale)."""
    q = np.atleast_2d(pts) / scale
    cols = []
    for expo, coef in basis:
        mono = np.prod(q[:, None, :] ** expo[None, :, :], axis=2)
        cols.append(mono @ coef)
    return np.hstack(cols)


@njit(cache=True)
def _profile(f, freqs, hw, a_hf):
    s = 0.0
    for v in range(freqs.shape[0]):
        for h in (-1.0, 0.0, 1.0):
            d = f - freqs[v] - h * a_hf
            s += 1.0 / (d * d + hw * hw)
    return s


@njit(cache=True)
def line_width(freqs, fwhm_l, a_hf):
    """FWHM (Hz) of the central hyperfine line of an ensemble with line frequencies freqs (Hz), each a
    Lorentzian of full width fwhm_l, with the two 14N satellites at +-a_hf.  Returns (width, peak position,
    peak height per spin in 1/Hz of the normalised line)."""
    hw = 0.5 * fwhm_l
    f0 = freqs.mean()
    sd = freqs.std()
    span = 0.6 * a_hf
    best_f, best = f0, -1.0
    n = 81
    for i in range(n):
        f = f0 - span + 2.0 * span * i / (n - 1)
        y = _profile(f, freqs, hw, a_hf)
        if y > best:
            best, best_f = y, f
    step = 2.0 * span / (n - 1)
    lo, hi = best_f - step, best_f + step            # golden-section refinement of the peak
    g = 0.6180339887498949
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    yc, yd = _profile(c, freqs, hw, a_hf), _profile(d, freqs, hw, a_hf)
    for _ in range(40):
        if yc > yd:
            hi, d, yd = d, c, yc
            c = hi - g * (hi - lo)
            yc = _profile(c, freqs, hw, a_hf)
        else:
            lo, c, yc = c, d, yd
            d = lo + g * (hi - lo)
            yd = _profile(d, freqs, hw, a_hf)
    fp = 0.5 * (lo + hi)
    peak = _profile(fp, freqs, hw, a_hf)
    half = 0.5 * peak
    reach = 4.0 * (hw + 3.0 * sd) + a_hf
    edges = np.zeros(2)
    for side in range(2):
        sgn = -1.0 if side == 0 else 1.0
        a, b = fp, fp + sgn * 0.02 * hw
        while _profile(b, freqs, hw, a_hf) > half and abs(b - fp) < reach:   # walk out to the first half-height point
            a = b
            b = b + sgn * 0.1 * hw
        for _ in range(50):
            m = 0.5 * (a + b)
            if _profile(m, freqs, hw, a_hf) > half:
                a = m
            else:
                b = m
        edges[side] = 0.5 * (a + b)
    return edges[1] - edges[0], fp, peak * hw / math.pi / (3.0 * freqs.shape[0])


def voigt_gauss_sigma(width, fwhm_l):
    """Gaussian rms width that makes a Voigt line of full width `width` from a Lorentzian of full width
    fwhm_l (inverse of the usual approximation w = 0.5346 wL + sqrt(0.2166 wL^2 + wG^2))."""
    wg2 = (width - 0.5346 * fwhm_l) ** 2 - 0.2166 * fwhm_l**2
    return math.sqrt(max(wg2, 0.0)) / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def _normal_quantiles(n=400):
    from scipy.special import erfinv

    return math.sqrt(2.0) * erfinv(2.0 * (np.arange(n) + 0.5) / n - 1.0)


class WidthModel:
    """What the operator uses to turn a measured width of the central line into an rms spread of the line
    frequency: the 14N triplet of Lorentzians of an assumed width, broadened by a Gaussian.  A table of the
    width against the Gaussian rms spread, inverted by interpolation."""

    def __init__(self, fwhm_l, a_hf=A14_HZ, sigma_max=4.0e6, n=61):
        q = _normal_quantiles()
        self.sig = np.linspace(0.0, sigma_max, n)
        self.width = np.array([line_width(s * q, fwhm_l, a_hf)[0] for s in self.sig])

    def sigma(self, width):
        return float(np.interp(width, self.width, self.sig))


def spread(b_vec):
    return float(np.linalg.norm(b_vec, axis=1).std())


# ---------------------------------------------------------------------------------- the fixed set-up
class Setup:
    """Everything that does not change from build to build: the voxels of the diamond, the map grid, the
    tray with its catalogue cubes, the coil modes.  All design numbers are read from the design basis b;
    numbers the basis does not hold are arguments with their source in run.py."""

    def __init__(self, b, cube_pol=1.30, slot_pitch=1.2e-3, map_counts=(7, 5, 5), fit_degree=4, fd_step=60e-6,
                 coil=None, field_angle=0.0):
        self.b = b
        self.gamma = b["const_nv_gamma_Hz_per_T"]
        self.fwhm_l = 1.0 / (math.pi * b["diamond_t2star_s"])
        slab, plate = xa.slab_points(b["diamond_ellipse_axes_m"], b["diamond_plate_thickness_m"], b["diamond_plate_count"],
                                     b["diamond_tilt_rad"])
        # field_angle: direction of B0 in the x-y plane (the rotation trim turns it); diamond, map, tray and
        # coils turn with the cradle so that the diamond axis stays along B0
        self.frame = xa.rot_z(field_angle)
        self.slab, self.plate = slab @ self.frame.T, plate
        ext = b["shim_map_half_extent_m"]
        axes = [np.linspace(-e, e, n) for e, n in zip(ext, map_counts)]
        self.map = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) @ self.frame.T
        if len(self.map) < b["shim_map_points_min_count"]:
            raise ValueError("the map has fewer points than REQ-SHM-003 asks for")
        self.fd = fd_step
        off = np.vstack([np.zeros(3)] + [s * fd_step * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)])
        self.map_fd = (self.map[None, :, :] + off[:, None, :]).reshape(-1, 3)        # 7 copies: centre, +-x, +-y, +-z
        self.points = np.vstack([self.slab, self.map_fd])
        self.n_slab, self.n_map = len(self.slab), len(self.map)
        self.hbasis = harmonic_basis(fit_degree)
        self.h_map = harmonic_matrix(self.hbasis, self.map @ self.frame)
        self.h_slab = harmonic_matrix(self.hbasis, self.slab @ self.frame)
        # tray
        rows = b["shim_tray_rows_z_m"]
        n_az = b["shim_tray_sites_count"] // len(rows)
        r = b["shim_tray_radius_m"]
        self.sites = np.array([[r * math.cos(2 * math.pi * k / n_az), r * math.sin(2 * math.pi * k / n_az), z]
                               for z in rows for k in range(n_az)]) @ self.frame.T
        self.per_site = b["shim_cubes_per_site_max_count"]
        self.cube_half = np.full(3, b["shim_cube_edge_m"] / 2)
        self.cube_pol = cube_pol
        self.e_b0 = self.frame @ np.array([1.0, 0.0, 0.0])
        # slots of one site: a 2 x 2 pocket in the tangential and axial directions, filled in a fixed order
        slots = np.zeros((len(self.sites), self.per_site, 3))
        pat = [(-0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5)]
        for k, s in enumerate(self.sites):
            radial = np.array([s[0], s[1], 0.0]) / math.hypot(s[0], s[1])
            tang = np.cross([0.0, 0.0, 1.0], radial)
            for i in range(self.per_site):
                u, w = pat[i % 4]
                slots[k, i] = s + slot_pitch * (u * tang + w * np.array([0.0, 0.0, 1.0]))
        self.slots = slots
        # catalogue model of the tray: field component along B0 of the first n cubes of a site, on the slab
        one = np.array([[self.cubes_field(self.slab, [(slots[k, i], self.cube_pol * self.e_b0)]) @ self.e_b0
                         for i in range(self.per_site)] for k in range(len(self.sites))])                     # (sites, slots, P)
        self.tray_model = np.concatenate([np.zeros((len(self.sites), 1, self.n_slab)), np.cumsum(one, axis=1)], axis=1)   # (sites, 0..4, P)
        # coils
        c = dict(former_radius=12.3e-3, loop_diameter=9.0e-3, z_levels=(-6e-3, 6e-3), n_azimuth=8, turns=20, wire_diameter=0.2e-3,
                 axial_loops=((-9e-3, 11.5e-3), (9e-3, 11.5e-3)))
        c.update(coil or {})
        self.coil = c
        loops, wire = [], []
        for z in c["z_levels"]:
            for k in range(c["n_azimuth"]):
                ph = 2 * math.pi * k / c["n_azimuth"]
                n = np.array([math.cos(ph), math.sin(ph), 0.0])
                loops.append((self.frame @ (c["former_radius"] * n + np.array([0.0, 0.0, z])), self.frame @ n, c["loop_diameter"] / 2))
                wire.append(math.pi * c["loop_diameter"] * c["turns"])
        for z, rad in c["axial_loops"]:
            loops.append((np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 1.0]), rad))
            wire.append(2 * math.pi * rad * c["turns"])
        self.loops = loops
        self.r_loop = RHO_CU * np.array(wire) / (math.pi * (c["wire_diameter"] / 2) ** 2)
        resp = np.stack([loop_field(self.slab, cc, nn, rr, turns=c["turns"]) for cc, nn, rr in loops])        # (18, P, 3) per ampere
        ax = (resp @ self.e_b0).T
        _, self.sv, vt = np.linalg.svd(ax - ax.mean(axis=0), full_matrices=False)
        n_modes = b["shim_coil_channels_count"]
        self.weights = (vt[:n_modes].T / np.abs(vt[:n_modes]).max(axis=1))                                    # (18, 8), peak loop weight 1
        self.mode_resp = np.einsum("lk,lpc->kpc", self.weights, resp)                                        # (8, P, 3) per ampere
        a8 = self.mode_resp @ self.e_b0
        self.sk = np.sqrt(np.mean((a8 - a8.mean(axis=1, keepdims=True)) ** 2, axis=1))                        # T rms per ampere
        # a mode is one series winding: turns on loop l are turns x |weight|, so its resistance is sum |w| R
        self.r_mode = (np.abs(self.weights) * self.r_loop[:, None]).sum(axis=0)
        self.i_max = b["shim_coil_current_max_A"]
        # first-order authority of each mode: gradient of the B0 component along the three axes at the centre
        h = 0.5e-3
        probe = np.vstack([s * h * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)]) @ self.frame.T
        rp = np.stack([loop_field(probe, cc, nn, rr, turns=c["turns"]) for cc, nn, rr in loops]) @ self.e_b0   # (18, 6)
        gm = (self.weights.T @ rp)
        self.mode_gradient = np.sqrt(sum(((gm[:, 2 * i] - gm[:, 2 * i + 1]) / (2 * h)) ** 2 for i in range(3)))    # T/m per ampere

    def cubes_field(self, pts, cubes):
        """Field of the real cubes in the tray at pts.  cubes: list of (centre, polarisation vector)."""
        if not cubes:
            return np.zeros((len(pts), 3))
        cen = np.array([c for c, _ in cubes])
        jv = np.array([j for _, j in cubes])
        return xa.field(pts, cen, np.zeros(len(cen), int), np.eye(3)[None], np.tile(self.cube_half, (len(cen), 1)), jv)


# ---------------------------------------------------------------------------------- one build
DEFAULTS = dict(map_noise=None, map_position=None, frame_offset=0.0, cube_moment=None, cube_direction=math.radians(2.0),
                cube_position=50e-6, passes=3, cube_price=1.0e-6, width_noise=0.02, width_lorentz_error=0.05,
                coil_step=3.0e-6, coil_passes=3, power_price=(1.0e-6) ** 2 / 0.05, use_tray=True, use_coils=True,
                drift_scale=0.0, reshim_after_drift=False)


class Tray:
    """What is really in the tray: per site the signed count and the real cubes."""

    def __init__(self, su: Setup, rng, opt, frame_shift):
        self.su, self.rng, self.opt, self.shift = su, rng, opt, frame_shift
        self.count = np.zeros(len(su.sites), int)
        self.cubes = [[] for _ in su.sites]

    def _new_cube(self, k, slot, sign):
        su, o = self.su, self.opt
        m = 1.0 + self.rng.normal(0.0, o["cube_moment"])
        e = self.rng.normal(0.0, o["cube_direction"], 2)
        d = sign * (su.e_b0 + e[0] * (su.frame @ np.array([0.0, 1.0, 0.0])) + e[1] * np.array([0.0, 0.0, 1.0]))
        d = d / np.linalg.norm(d)
        pos = su.slots[k, slot] + self.shift + self.rng.normal(0.0, o["cube_position"], 3)
        return pos, su.cube_pol * m * d

    def set(self, new):
        """Change the tray to the signed counts `new`: cubes are taken out from the last slot, new ones are put
        into the next free slot; a site that changes polarity is emptied first."""
        for k in np.flatnonzero(new != self.count):
            old, want = int(self.count[k]), int(new[k])
            if old != 0 and (want == 0 or np.sign(want) != np.sign(old)):
                self.cubes[k] = []
                old = 0
            while abs(old) > abs(want):
                self.cubes[k].pop()
                old -= int(np.sign(old))
            while abs(old) < abs(want):
                self.cubes[k].append(self._new_cube(k, abs(old), float(np.sign(want))))
                old += int(np.sign(want))
            self.count[k] = want

    def all(self):
        return [c for site in self.cubes for c in site]

    def field(self, pts):
        return self.su.cubes_field(pts, self.all())


def _tray_solve(su: Setup, target, count, price):
    """Whole cubes per site that minimise the variance of (target + model change) over the diamond plus
    price^2 x voxels per cube, by a local search with moves at one site and at two sites.  target: predicted field along B0 on the slab voxels with the cubes `count`
    in place.  Starts from a ridge-regularised bounded least-squares solution when the tray is empty."""
    lim = su.per_site
    model = su.tray_model - su.tray_model.mean(axis=2, keepdims=True)           # (sites, 0..lim, P), mean removed
    n_site, n_vox = model.shape[0], model.shape[2]
    lam = n_vox * price**2

    def site_field(k, n):
        return np.sign(n) * model[k, abs(int(n))]

    cur = np.array([site_field(k, count[k]) for k in range(n_site)])
    resid = target - target.mean()
    x = count.astype(int).copy()
    if not np.any(x):
        a = (model[:, lim, :] / lim).T                                              # mean field of one cube of a site
        aug = np.vstack([a, math.sqrt(lam) * np.eye(n_site)])
        rhs = np.concatenate([-resid, np.zeros(n_site)])
        x = np.clip(np.round(lsq_linear(aug, rhs, bounds=(-lim, lim), method="bvls").x), -lim, lim).astype(int)
        new = np.array([site_field(k, x[k]) for k in range(n_site)])
        resid = resid + (new - cur).sum(axis=0)
        cur = new
    order = np.argsort(-np.einsum("kp,kp->k", model[:, 1, :], model[:, 1, :]))

    def single_moves():
        nonlocal resid
        moved = False
        for _ in range(30):
            changed = False
            for k in order:
                base = resid - cur[k]
                best_n, best_cost = x[k], float(resid @ resid) + lam * abs(x[k])
                for n in range(-lim, lim + 1):
                    if n == x[k]:
                        continue
                    r = base + site_field(k, n)
                    cost = float(r @ r) + lam * abs(n)
                    if cost < best_cost - 1e-30:
                        best_n, best_cost = n, cost
                if best_n != x[k]:
                    x[k] = best_n
                    cur[k] = site_field(k, best_n)
                    resid = base + cur[k]
                    changed = moved = True
            if not changed:
                break
        return moved

    def pair_moves():
        """Best simultaneous change of one cube at each of two sites (a single-site search cannot find the
        small difference patterns of two cubes)."""
        nonlocal resid
        moved = False
        for _ in range(200):
            site, step = [], []
            for k in range(n_site):
                for d in (-1, 1):
                    if abs(x[k] + d) <= lim:
                        site.append(k)
                        step.append(d)
            site, step = np.array(site), np.array(step)
            dm = np.array([site_field(k, x[k] + d) for k, d in zip(site, step)]) - cur[site]
            dcount = np.abs(x[site] + step) - np.abs(x[site])
            c = dm @ resid
            gram = dm @ dm.T
            one = 2.0 * c + np.diag(gram) + lam * dcount
            cost = one[:, None] + one[None, :] + 2.0 * gram
            cost[site[:, None] == site[None, :]] = np.inf
            p, q = np.unravel_index(np.argmin(cost), cost.shape)
            if cost[p, q] >= -1e-30:
                break
            for m in (p, q):
                k = site[m]
                x[k] += step[m]
                new = site_field(k, x[k])
                resid = resid + new - cur[k]
                cur[k] = new
            moved = True
        return moved

    single_moves()
    for _ in range(10):
        if not pair_moves():
            break
        single_moves()
    return x


def commission(su: Setup, b_slab, b_map, g_map, rng, drift=None, **overrides):
    """One build through the procedure.

    b_slab (P, 3): true field of the magnet on the diamond voxels; b_map (M, 3) and g_map (M, 3, 3): true field
    and its gradient dB_i/dx_j at the map points; drift: optional (P, 3) change of the field on the slab when the
    registration of the half-stacks moves by the limits of REQ-MAG-007 after shimming.
    Returns a dict of results; fields on the slab after each stage under the key 'fields'."""
    o = dict(DEFAULTS, **overrides)
    b = su.b
    if o["map_noise"] is None:
        o["map_noise"] = b["shim_map_noise_max_T"]
    if o["map_position"] is None:
        o["map_position"] = b["shim_map_position_error_max_m"]
    if o["cube_moment"] is None:
        o["cube_moment"] = b["shim_cube_moment_tolerance_fraction"]
    out = dict(as_built=spread(b_slab))
    fields = dict(as_built=b_slab.copy())
    # ---- stage 1: map and tray
    shift = rng.normal(0.0, o["frame_offset"], 3) if o["frame_offset"] else np.zeros(3)
    tray = Tray(su, rng, o, shift)
    pinv = np.linalg.pinv(su.h_map)
    after_pass = []
    fit_err = []
    if o["use_tray"]:
        for p in range(o["passes"]):
            dpos = rng.normal(0.0, o["map_position"], (su.n_map, 3))
            where = su.map + dpos
            true_vec = b_map + np.einsum("mij,mj->mi", g_map, dpos) + tray.field(where)
            meas = np.linalg.norm(true_vec, axis=1) + rng.normal(0.0, o["map_noise"], su.n_map)
            pred = su.h_slab @ (pinv @ meas)                             # predicted |B| on the diamond voxels
            truth_now = np.linalg.norm(b_slab + tray.field(su.slab), axis=1)
            fit_err.append(float(np.std((pred - pred.mean()) - (truth_now - truth_now.mean()))))
            tray.set(_tray_solve(su, pred, tray.count, o["cube_price"]))
            after_pass.append(spread(b_slab + tray.field(su.slab)))
    b_tray = b_slab + tray.field(su.slab)
    out.update(after_pass=after_pass, map_fit_error=fit_err, after_tray=spread(b_tray), cubes=int(np.abs(tray.count).sum()),
               cubes_max_site=int(np.abs(tray.count).max()), sites_used=int(np.count_nonzero(tray.count)))
    fields["after_tray"] = b_tray.copy()
    # ---- stage 2: coil modes from the line width alone
    lorentz_true = su.fwhm_l
    model = WidthModel(su.fwhm_l * (1.0 + rng.normal(0.0, o["width_lorentz_error"])))      # the operator's line model
    n_spectra = 0

    def variance_estimate(base, cur):
        nonlocal n_spectra
        n_spectra += 1
        bb = base + np.einsum("k,kpc->pc", cur, su.mode_resp)
        w = line_width(su.gamma * np.linalg.norm(bb, axis=1), lorentz_true, A14_HZ)[0]
        w = w * (1.0 + rng.normal(0.0, o["width_noise"]))
        return (model.sigma(w) / su.gamma) ** 2

    def coil_cycle(base, cur, passes):
        lam_r = o["power_price"] * su.r_mode
        for p in range(passes):
            g = np.zeros(len(cur))
            for k in range(len(cur)):
                step = min(o["coil_step"] / su.sk[k], su.i_max)
                up, dn = min(cur[k] + step, su.i_max), max(cur[k] - step, -su.i_max)
                t1, t2 = up - cur[k], cur[k] - dn
                e = np.zeros(len(cur))
                e[k] = 1.0
                vp, vm = variance_estimate(base, cur + t1 * e), variance_estimate(base, cur - t2 * e)
                g[k] = (vp - vm - su.sk[k] ** 2 * (t1 * t1 - t2 * t2)) / (2.0 * (t1 + t2))
            delta = -(g + lam_r * cur) / (su.sk**2 + lam_r)
            cur = np.clip(cur + delta / (p + 1.0), -su.i_max, su.i_max)        # later passes average the noisy estimates
        return cur

    cur = np.zeros(len(su.sk))
    if o["use_coils"]:
        cur = coil_cycle(b_tray, cur, o["coil_passes"])
    b_fin = b_tray + np.einsum("k,kpc->pc", cur, su.mode_resp)
    out.update(final=spread(b_fin), coil_power=float(np.sum(cur**2 * su.r_mode)), coil_current_max=float(np.abs(cur).max()),
               coils_at_limit=int(np.sum(np.abs(cur) >= su.i_max * (1 - 1e-9))), spectra=n_spectra)
    fields["final"] = b_fin.copy()
    # bounded least squares on the true field with the same power term: what a perfect observable would reach
    a8 = (su.mode_resp @ su.e_b0).T
    ac = a8 - a8.mean(axis=0)
    mag = np.linalg.norm(b_tray, axis=1)
    lam_r = o["power_price"] * su.r_mode * su.n_slab
    ideal = lsq_linear(np.vstack([ac, np.diag(np.sqrt(lam_r))]), np.concatenate([-(mag - mag.mean()), np.zeros(len(cur))]),
                       bounds=(-su.i_max, su.i_max), method="bvls").x
    out["ideal_coils"] = spread(b_tray + np.einsum("k,kpc->pc", ideal, su.mode_resp))
    w_fin, _, _ = line_width(su.gamma * np.linalg.norm(b_fin, axis=1), lorentz_true, A14_HZ)
    out["final_width_hz"] = float(w_fin)
    # ---- registration moves after shimming
    if drift is not None and o["drift_scale"]:
        b_d = b_fin + o["drift_scale"] * drift
        out["after_drift"] = spread(b_d)
        if o["reshim_after_drift"]:
            cur2 = coil_cycle(b_tray + o["drift_scale"] * drift, cur.copy(), 1)
            out["after_drift_reshim"] = spread(b_tray + o["drift_scale"] * drift + np.einsum("k,kpc->pc", cur2, su.mode_resp))
    out["fields"] = fields
    return out
