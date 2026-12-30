"""s1 - the RF coil of the basis by an axisymmetric eddy-current network (own model).

Claim checked (DESIGN_BASIS 3.2, 8.1, REQ-RFC-001, -003, -004, -005):  L 0.50 uH, total resistance
109.4 / 105.1 / 100.2 / 95.2 mohm, Q 83.7 / 80.1 / 76.0 / 71.6 at 2.937 / 2.697 / 2.441 / 2.186 MHz,
B1 perpendicular to B0 108.0 / 62.5 / 34.3 / 19.3 uT/A at 5 / 10 / 15 / 20 mm.

Method (differs from the panel's first-order formulas and from the first verifier's Dodd-Deeds solution):
  * five concentric turns of 1.0 mm round copper wire, radii 9 to 18 mm; every wire cross-section is cut into
    cells (15 skin layers of 3 to 75 um times 36 sectors, plus a core); every cell is a ring filament group;
  * the copper foil 4.5 mm behind the wire centres is a ring-cell sheet with the surface impedance
    eta coth(gamma t) of a sheet with field on one side (t = 35 um or thick);
  * unknown ring currents I_k:  V_turn = Z_k I_k + j w sum_j M_kj I_j, the five turns in series (equal total
    current), the foil cells shorted.  M between cells = mean mutual inductance of their sub-filaments
    (exact elliptic integrals); the self term uses the geometric mean distance of a rectangle.
  The solution contains skin effect, proximity effect of all orders, the field of each turn's own curvature,
  the image currents in the real foil and the field that leaks through it.
Outputs: L, winding and foil resistance, Q with the basis allowances (w L / 2000 + 10 mohm for capacitors and
joints, tissue loss of a 0.55 S/m half space), B1 on the axis with the real foil, loss in the magnet behind
the foil (upper bound from the leaked field).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s1_coil/run.py   (about 30 s, 2 threads, 1 GB)
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import special
import sv

mm, um = 1e-3, 1e-6
MU0 = sv.MU0
t0 = time.time()

BASIS = {  # values under test (c1 results.json, quoted in DESIGN_BASIS 8.1)
    "f0_Hz": [2.9365380742713634e6, 2.696517535974152e6, 2.441290327422243e6, 2.1860081117021255e6],
    "R_total_mohm": [109.4324, 105.06551, 100.24471, 95.20877], "Q": [83.70688, 80.0598, 75.96778, 71.62197],
    "L_uH": 0.49647, "b1_uT_per_A": [108.02664, 62.53476, 34.28554, 19.26144],
}
F_CASSETTES = {"7x8x1": [3.4389018674385055e6, 3.0978493755983125e6, 2.7485870489432727e6, 2.411428288035482e6],
               "6x8x1": [4.036982286669656e6, 3.5466887545320267e6, 3.0654966530520937e6, 2.6215297644855746e6]}


def mutual(r1, z1, r2, z2):
    """Mutual inductance of two coaxial circular filaments (Maxwell), broadcasting."""
    d2 = (r1 - r2) ** 2 + (z1 - z2) ** 2
    q = (r1 + r2) ** 2 + (z1 - z2) ** 2
    pm = np.maximum(d2 / q, 1e-300)
    m = 1.0 - pm
    k = np.sqrt(m)
    return MU0 * np.sqrt(r1 * r2) * ((2.0 / k - k) * special.ellipkm1(pm) - (2.0 / k) * special.ellipe(m))


def gmd_rect(a, b):
    """Geometric mean distance of a rectangle a x b from itself (Grover)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = np.sqrt(a * a + b * b)
    ln = (np.log(d) - a * a / (6 * b * b) * np.log(d / a) - b * b / (6 * a * a) * np.log(d / b)
          + 2 * a / (3 * b) * np.arctan(b / a) + 2 * b / (3 * a) * np.arctan(a / b) - 25.0 / 12.0)
    return np.exp(ln)


class Conductor:
    """A set of ring cells; each cell is a group of sub-filaments (r, z, side a, side b) with equal current."""

    def __init__(self, name):
        self.name = name
        self.cell_r, self.cell_z, self.cell_z_ohm = [], [], []
        self.sub_r, self.sub_z, self.sub_g, self.sub_cell = [], [], [], []

    def add_cell(self, r, z, zs_ohm, subs):
        """subs: list of (r, z, gmd)."""
        i = len(self.cell_r)
        self.cell_r.append(r)
        self.cell_z.append(z)
        self.cell_z_ohm.append(zs_ohm)
        for (sr, sz, g) in subs:
            self.sub_r.append(sr)
            self.sub_z.append(sz)
            self.sub_g.append(g)
            self.sub_cell.append(i)

    def finish(self):
        for k in ("cell_r", "cell_z", "sub_r", "sub_z", "sub_g"):
            setattr(self, k, np.array(getattr(self, k), float))
        self.cell_z_ohm = np.array(self.cell_z_ohm, complex)
        self.sub_cell = np.array(self.sub_cell, int)
        self.n = len(self.cell_r)
        return self

    def self_matrix(self):
        """Cell-to-cell inductance matrix inside this conductor: averages over sub-filament pairs."""
        ns = len(self.sub_r)
        msub = mutual(self.sub_r[:, None], self.sub_z[:, None], self.sub_r[None, :], self.sub_z[None, :])
        np.fill_diagonal(msub, MU0 * self.sub_r * (np.log(8.0 * self.sub_r / self.sub_g) - 2.0))
        a = np.zeros((ns, self.n))
        a[np.arange(ns), self.sub_cell] = 1.0
        cnt = a.sum(axis=0)
        return (a.T @ msub @ a) / np.outer(cnt, cnt)


LAYERS_UM = (3, 4, 5, 6, 8, 10, 12, 15, 19, 24, 30, 38, 48, 60, 75)


def wire(rc, zc, aw, rho_cu, layers_um=LAYERS_UM, n_ang=36, name="wire"):
    c = Conductor(name)
    rho_out = aw
    for t_um in layers_um:
        t = t_um * um
        rho_in = rho_out - t
        rho_mid = 0.5 * (rho_in + rho_out)
        w = 2 * math.pi * rho_mid / n_ang
        nsub = max(1, int(math.ceil(w / (2.0 * t))))
        area = math.pi * (rho_out ** 2 - rho_in ** 2) / n_ang
        for k in range(n_ang):
            th = 2 * math.pi * (k + 0.5) / n_ang
            r_c = rc + rho_mid * math.cos(th)
            subs = []
            for i in range(nsub):
                ths = 2 * math.pi * (k + (i + 0.5) / nsub) / n_ang
                subs.append((rc + rho_mid * math.cos(ths), zc + rho_mid * math.sin(ths), float(gmd_rect(w / nsub, t))))
            c.add_cell(r_c, zc + rho_mid * math.sin(th), rho_cu * 2 * math.pi * r_c / area, subs)
        rho_out = rho_in
    c.add_cell(rc, zc, rho_cu * 2 * math.pi * rc / (math.pi * rho_out ** 2), [(rc, zc, 0.7788 * rho_out)])
    return c.finish()


def sheet_impedance(f, t, rho):
    """Surface impedance (ohm per square) of a conducting sheet of thickness t with field on one side only."""
    delta = math.sqrt(rho / (math.pi * f * MU0))
    g = (1 + 1j) / delta
    return rho * g / np.tanh(g * t), delta


def foil(z_front, t, f, rho, r_max=50 * mm, dr_fine=0.25 * mm, r_fine=32 * mm, name="foil"):
    """One layer of ring cells; edges: fine up to r_fine, then growing by 12 % per cell."""
    edges = list(np.arange(0.0, r_fine + 1e-9, dr_fine))
    while edges[-1] < r_max:
        edges.append(min(r_max, edges[-1] + (edges[-1] - edges[-2]) * 1.12))
    edges = np.array(edges)
    zs, _ = sheet_impedance(f, t, rho)
    t_geo = min(t, math.sqrt(rho / (math.pi * f * MU0)))              # current layer (one skin depth at most) for position and mean distance
    c = Conductor(name)
    for r1, r2 in zip(edges[:-1], edges[1:]):
        dr = r2 - r1
        nsub = max(1, int(math.ceil(dr / (2.0 * t_geo))))
        subs = [(r1 + (i + 0.5) * dr / nsub, z_front - 0.5 * t_geo, float(gmd_rect(dr / nsub, t_geo))) for i in range(nsub)]
        rm = 0.5 * (r1 + r2)
        c.add_cell(rm, z_front - 0.5 * t_geo, zs * 2 * math.pi * rm / dr, subs)
    return c.finish()


def assemble_l(conds):
    """Inductance matrix of all cells (frequency independent)."""
    n = sum(c.n for c in conds)
    m = np.zeros((n, n))
    off = np.cumsum([0] + [c.n for c in conds])
    for i, ci in enumerate(conds):
        m[off[i]:off[i + 1], off[i]:off[i + 1]] = ci.self_matrix()
        for j in range(i + 1, len(conds)):
            cj = conds[j]
            blk = mutual(ci.cell_r[:, None], ci.cell_z[:, None], cj.cell_r[None, :], cj.cell_z[None, :])
            m[off[i]:off[i + 1], off[j]:off[j + 1]] = blk
            m[off[j]:off[j + 1], off[i]:off[i + 1]] = blk.T
    return m, off


def solve(conds, m, off, f, n_turns):
    """Series connection of the first n_turns conductors, all others shorted.  Returns dict."""
    w = 2 * math.pi * f
    n = m.shape[0]
    zdiag = np.concatenate([c.cell_z_ohm for c in conds])
    zmat = 1j * w * m.astype(complex)
    zmat[np.arange(n), np.arange(n)] += zdiag
    e = np.zeros((n, n_turns))
    for t in range(n_turns):
        e[off[t]:off[t + 1], t] = 1.0
    x = np.linalg.solve(zmat, e.astype(complex))
    y = e.T @ x
    v = np.linalg.solve(y, np.ones(n_turns, complex))
    cur = x @ v
    z_term = v.sum()
    p = 0.5 * np.real(zdiag) * np.abs(cur) ** 2
    r_parts = [2.0 * p[off[i]:off[i + 1]].sum() for i in range(len(conds))]
    rr = np.concatenate([c.cell_r for c in conds])
    zz = np.concatenate([c.cell_z for c in conds])
    return dict(z=z_term, L=z_term.imag / w, R=z_term.real, r_parts=r_parts, cur=cur, r=rr, zc=zz, turn_voltage=v)


def bessel_skin_r_per_m(d, f, rho):
    a = 0.5 * d
    delta = math.sqrt(rho / (math.pi * f * MU0))
    zc = (1 - 1j) * a / delta
    return float(((1 - 1j) / delta * rho / (2 * math.pi * a) * special.jve(0, zc) / special.jve(1, zc)).real)


def bessel_prox_d(d, f, rho):
    a = 0.5 * d
    delta = math.sqrt(rho / (math.pi * f * MU0))
    zc = (1 - 1j) * a / delta
    return float(-(zc * special.jve(1, zc) / special.jve(0, zc)).real)


res = {"script": "studies/design_basis/_verify_basis_signal/s1_coil/run.py", "basis_under_test": BASIS,
       "mesh": dict(layers_um=LAYERS_UM, sectors=36, foil_cell_mm=0.25, foil_radius_mm=50.0)}

# ---------------------------------------------------------------- validation of the network model
val = {}
# (a) one ring of large radius = straight round wire: exact Bessel resistance
for f in (0.5e6, 2.7e6, 4.0e6):
    wv = wire(200 * mm, 0.0, 0.5 * mm, sv.RHO_CU)
    mv, ov = assemble_l([wv])
    s = solve([wv], mv, ov, f, 1)
    exact = bessel_skin_r_per_m(1.0 * mm, f, sv.RHO_CU) * 2 * math.pi * 0.2
    l_hf = MU0 * 0.2 * (math.log(8 * 0.2 / 0.5e-3) - 2.0)
    val[f"single_ring_r200mm_{f / 1e6:.1f}MHz"] = dict(R_network_mohm=s["R"] * 1e3, R_bessel_mohm=exact * 1e3, rel_error=s["R"] / exact - 1,
                                                    L_network_uH=s["L"] * 1e6, L_surface_current_formula_uH=l_hf * 1e6)
# (b) coarser and finer meshes of the same ring at 2.7 MHz
for label, lay, na in (("coarse", (6, 9, 13, 19, 28, 41, 60, 88, 100), 24), ("fine", (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 21, 26, 32, 40, 50, 60, 70), 48)):
    wv = wire(200 * mm, 0.0, 0.5 * mm, sv.RHO_CU, layers_um=lay, n_ang=na)
    mv, ov = assemble_l([wv])
    s = solve([wv], mv, ov, 2.7e6, 1)
    exact = bessel_skin_r_per_m(1.0 * mm, 2.7e6, sv.RHO_CU) * 2 * math.pi * 0.2
    val[f"single_ring_{label}_mesh_rel_error"] = s["R"] / exact - 1
# (c) two rings of large radius 2.25 mm apart, same current: first-order proximity estimate for comparison
f = 2.7e6
w1 = wire(200 * mm, 0.0, 0.5 * mm, sv.RHO_CU)
w2 = wire(200 * mm, 2.25 * mm, 0.5 * mm, sv.RHO_CU)
mv, ov = assemble_l([w1, w2])
s = solve([w1, w2], mv, ov, f, 2)
r_skin = 2 * bessel_skin_r_per_m(1.0 * mm, f, sv.RHO_CU) * 2 * math.pi * 0.2
h0 = 1.0 / (2 * math.pi * 2.25 * mm)
r_prox_first = 2 * (2 * 2 * math.pi * sv.RHO_CU * h0 ** 2 * bessel_prox_d(1.0 * mm, f, sv.RHO_CU)) * 2 * math.pi * 0.2
val["two_parallel_wires_pitch_2p25mm"] = dict(R_network_mohm=s["R"] * 1e3, R_skin_bessel_mohm=r_skin * 1e3,
                                              proximity_network_mohm=(s["R"] - r_skin) * 1e3, proximity_first_order_mohm=r_prox_first * 1e3,
                                              ratio_network_over_first_order=(s["R"] - r_skin) / r_prox_first)
# (d) ring 4.5 mm above thick copper: sheet loss against the surface-resistance integral of the perfect-image field
wv = wire(13.5 * mm, 0.0, 0.5 * mm, sv.RHO_CU)
fo = foil(-4.5 * mm, 1.0 * mm, f, sv.RHO_CU)
mv, ov = assemble_l([wv, fo])
s = solve([wv, fo], mv, ov, f, 1)
rs = math.sqrt(math.pi * f * MU0 * sv.RHO_CU)
rr = np.linspace(1e-5, 0.2, 400001)
hr = sv.loop_field(rr, np.full_like(rr, -4.5 * mm), 13.5 * mm, 0.0)[0] / MU0
r_sibc = rs * np.trapezoid((2 * hr) ** 2 * 2 * math.pi * rr, rr)
m_img = mutual(13.5 * mm, 0.0, 13.5 * mm, -9.0 * mm)
l_free = MU0 * 13.5 * mm * (math.log(8 * 13.5 / 0.5) - 2.0)
val["ring_over_thick_copper"] = dict(R_sheet_network_mohm=s["r_parts"][1] * 1e3, R_sheet_surface_resistance_integral_mohm=float(r_sibc) * 1e3,
                                     rel_difference=s["r_parts"][1] / float(r_sibc) - 1, L_network_uH=s["L"] * 1e6,
                                     L_surface_current_ring_minus_image_uH=(l_free - m_img) * 1e6)
# (e) isolated rings of the coil's radii: the loss a turn adds through its own curvature, against the surface
#     current of a perfectly conducting torus (Shafranov): K(theta) = K0 [1 - (a / R)(ln(8 R / a) - 1/2) cos(theta)],
#     theta from the outboard side; with the path length 2 pi (R + a cos(theta)) the loss ratio is
#     1 + (a / R)^2 [(L - 1/2)^2 / 2 - (L - 1/2)], L = ln(8 R / a), in the limit of a thin skin layer
for r_ring in (9.0, 13.5, 18.0):
    wv = wire(r_ring * mm, 0.0, 0.5 * mm, sv.RHO_CU)
    mv, ov = assemble_l([wv])
    s = solve([wv], mv, ov, f, 1)
    straight = bessel_skin_r_per_m(1.0 * mm, f, sv.RHO_CU) * 2 * math.pi * r_ring * mm
    big_l = math.log(8 * r_ring / 0.5) - 0.5
    val[f"isolated_ring_r{r_ring:g}mm_own_curvature"] = dict(excess_over_straight_wire_network=s["R"] / straight - 1,
                                                          excess_torus_theory_thin_skin=(0.5 / r_ring) ** 2 * (big_l ** 2 / 2 - big_l))
res["validation"] = val
for k, v in val.items():
    print("VAL", k, v, flush=True)


def first_order_winding(f, shield=True, own_curvature=False):
    """Winding resistance in excess of the isolated straight wire, dipole order, filaments at the wire centres.

    own_curvature=False is the model of the basis: each turn in the field of the other turns and of all images.
    own_curvature=True adds the turn's own curvature (torus surface current) and the path-length term.
    Returns (total, per turn) in ohm.
    """
    a = 0.5 * sv.WIRE_D
    d_fac = bessel_prox_d(sv.WIRE_D, f, sv.RHO_CU)
    rs = math.sqrt(math.pi * f * MU0 * sv.RHO_CU)
    loops = sv.coil_loops(shield)
    per = []
    for i, r_i in enumerate(sv.COIL_RADII):
        hr = hz = 0.0
        for j, (b, z0, sg) in enumerate(loops):
            if j == i:
                continue
            br_, bz_ = sv.loop_field(np.array([r_i]), np.array([sv.COIL_Z]), b, z0)
            hr += sg * br_[0] / MU0
            hz += sg * bz_[0] / MU0
        extra = 0.0
        if own_curvature:
            h_self = (math.log(8 * r_i / a) - 0.5) / (4 * math.pi * r_i)
            hz += h_self
            extra = -rs * 4 * math.pi * a * hz                      # correlation of the cos(theta) current with the path length
        per.append(4 * math.pi * sv.RHO_CU * d_fac * (hr * hr + hz * hz) * 2 * math.pi * r_i + extra)
    return float(sum(per)), [float(p) for p in per]

# ---------------------------------------------------------------- the coil of the basis
wires = [wire(float(a), sv.COIL_Z, 0.5 * sv.WIRE_D, sv.RHO_CU, name=f"turn{i}") for i, a in enumerate(sv.COIL_RADII)]
length = float(2 * math.pi * sv.COIL_RADII.sum())
m_w, off_w = assemble_l(wires)
print("wire block assembled, cells", m_w.shape[0], "t=%.0fs" % (time.time() - t0), flush=True)


def with_foil(t_foil, f):
    fo = foil(sv.SHIELD_Z, t_foil, f, sv.RHO_CU)
    n = m_w.shape[0] + fo.n
    m = np.zeros((n, n))
    m[:m_w.shape[0], :m_w.shape[0]] = m_w
    m[m_w.shape[0]:, m_w.shape[0]:] = fo.self_matrix()
    allr = np.concatenate([c.cell_r for c in wires])
    allz = np.concatenate([c.cell_z for c in wires])
    blk = mutual(allr[:, None], allz[:, None], fo.cell_r[None, :], fo.cell_z[None, :])
    m[:m_w.shape[0], m_w.shape[0]:] = blk
    m[m_w.shape[0]:, :m_w.shape[0]] = blk.T
    return wires + [fo], m, np.append(off_w, n)


def b1_axis(sol, depths_mm=sv.DEPTHS_MM):
    out = []
    for d in depths_mm:
        zt = d * mm
        out.append(complex(np.sum(sol["cur"] * MU0 * sol["r"] ** 2 / (2 * (sol["r"] ** 2 + (zt - sol["zc"]) ** 2) ** 1.5))))
    return np.array(out)


def body_integral(loops, n=700, ext=0.6):
    """integral over the half space z > 0 of |A_phi / I|^2 dV (axisymmetric midpoint rule on a stretched grid)."""
    u = (np.arange(n) + 0.5) / n
    beta = 6.0
    g = ext * np.sinh(beta * u) / math.sinh(beta)
    dg = ext * beta * np.cosh(beta * u) / math.sinh(beta) / n
    rho, z = np.meshgrid(g, g, indexing="ij")
    aphi = np.zeros_like(rho)
    for a, z0, s in loops:
        aphi += s * sv.loop_aphi(rho, z, a, z0)
    return float(np.sum(aphi ** 2 * 2 * math.pi * rho * dg[:, None] * dg[None, :]))


BODY_INT = body_integral(sv.coil_loops())
res["body_integral_T2m5_per_A2"] = BODY_INT


def leak_loss(sol, f):
    """Upper bound of the loss in conductors behind the foil: surface resistance times |2 H_tan|^2 on the magnet face."""
    rr = np.linspace(1e-4, 60 * mm, 1200)
    hr = np.zeros(len(rr), complex)
    for i0 in range(0, len(sol["cur"]), 400):
        sl = slice(i0, i0 + 400)
        br = sv.loop_field(rr[None, :], np.full((1, len(rr)), -sv.FACE), sol["r"][sl, None], sol["zc"][sl, None])[0]
        hr += (sol["cur"][sl, None] * br).sum(axis=0) / MU0
    integ = float(np.trapezoid(np.abs(2 * hr) ** 2 * 2 * math.pi * rr, rr))
    rs_nd = math.sqrt(math.pi * f * MU0 * 1.05 * 1.5e-6)          # NdFeB 150 uohm cm (L via the imaging memo), mu_r 1.05
    rs_ni = math.sqrt(math.pi * f * MU0 * 100.0 * 7.0e-8)         # nickel plating, mu_r 100 assumed (E), 7e-8 ohm m
    return integ * rs_nd, integ * rs_ni


def centroids(sol):
    """Current centroid of each turn relative to the wire centre (mm): radial (outboard positive), axial (towards the skin positive)."""
    out = []
    for i, a in enumerate(sv.COIL_RADII):
        sl = slice(off_w[i], off_w[i + 1])
        c = sol["cur"][sl]
        tot = c.sum()
        out.append([float(np.real((c * sol["r"][sl]).sum() / tot) - a) / mm, float(np.real((c * sol["zc"][sl]).sum() / tot) - sv.COIL_Z) / mm])
    return out


def station(f, t_foil):
    conds, m, off = with_foil(t_foil, f)
    s = solve(conds, m, off, f, 5)
    STATION_SOL[(round(f), t_foil)] = s
    r_wire = float(sum(s["r_parts"][:5]))
    r_foil = float(s["r_parts"][5])
    r_skin = bessel_skin_r_per_m(sv.WIRE_D, f, sv.RHO_CU) * length
    w = 2 * math.pi * f
    r_circ = w * s["L"] / 2000.0 + 0.010
    r_body = 0.55 * w * w * BODY_INT
    lk = leak_loss(s, f)
    r_tot = r_wire + r_foil + r_circ + r_body
    return dict(f_MHz=f / 1e6, L_uH=s["L"] * 1e6, R_winding_mohm=r_wire * 1e3, R_skin_isolated_wire_mohm=r_skin * 1e3,
                R_proximity_and_curvature_mohm=(r_wire - r_skin) * 1e3, R_foil_mohm=r_foil * 1e3,
                R_capacitors_joints_allowance_mohm=r_circ * 1e3, R_tissue_mohm=r_body * 1e3, R_total_mohm=r_tot * 1e3,
                Q=w * s["L"] / r_tot, energy_check_R_terminal_mohm=s["R"] * 1e3,
                magnet_behind_foil_upper_bound_mohm=dict(ndfeb=lk[0] * 1e3, nickel_plating_mu100=lk[1] * 1e3),
                b1_axis_uT_per_A=(np.abs(b1_axis(s)) * 1e6).tolist(), b1_axis_phase_deg=np.degrees(np.angle(b1_axis(s))).tolist(),
                winding_excess_per_turn_mohm=[float(p - bessel_skin_r_per_m(sv.WIRE_D, f, sv.RHO_CU) * 2 * math.pi * a) * 1e3
                                              for p, a in zip(s["r_parts"][:5], sv.COIL_RADII)],
                current_centroid_shift_mm_radial_axial=centroids(s),
                turn_voltage_share=(np.abs(s["turn_voltage"]) / np.abs(s["turn_voltage"]).sum()).tolist())


STATION_SOL = {}
# the winding without any shield, and the dipole-order formulas, at the 10 mm station
f10 = BASIS["f0_Hz"][1]
s_free = solve(wires, m_w, off_w, f10, 5)
skin10 = bessel_skin_r_per_m(sv.WIRE_D, f10, sv.RHO_CU)
fo_basis = first_order_winding(f10, True, False)
fo_curv = first_order_winding(f10, True, True)
fo_free = first_order_winding(f10, False, False)
fo_free_curv = first_order_winding(f10, False, True)
res["winding_loss_at_10mm_station"] = dict(
    f_MHz=f10 / 1e6, skin_isolated_straight_wire_mohm=skin10 * length * 1e3,
    no_shield=dict(network_excess_mohm=(s_free["R"] - skin10 * length) * 1e3,
                   network_excess_per_turn_mohm=[float(p - skin10 * 2 * math.pi * a) * 1e3 for p, a in zip(s_free["r_parts"], sv.COIL_RADII)],
                   dipole_formula_of_the_basis_mohm=fo_free[0] * 1e3, dipole_formula_per_turn_mohm=[p * 1e3 for p in fo_free[1]],
                   dipole_formula_with_own_curvature_mohm=fo_free_curv[0] * 1e3, with_own_curvature_per_turn_mohm=[p * 1e3 for p in fo_free_curv[1]],
                   L_uH=s_free["L"] * 1e6),
    over_perfect_shield=dict(dipole_formula_of_the_basis_mohm=fo_basis[0] * 1e3, dipole_formula_per_turn_mohm=[p * 1e3 for p in fo_basis[1]],
                             dipole_formula_with_own_curvature_mohm=fo_curv[0] * 1e3, with_own_curvature_per_turn_mohm=[p * 1e3 for p in fo_curv[1]]))
print("WINDING", res["winding_loss_at_10mm_station"], flush=True)

out = {}
for label, t_foil in (("foil_35um", sv.FOIL_T), ("foil_70um", 70e-6), ("thick_copper", 1.0 * mm)):
    rows = []
    for f in BASIS["f0_Hz"]:
        rows.append(station(f, t_foil))
        print(label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ("turn_voltage_share", "b1_axis_phase_deg")},
              "t=%.0fs" % (time.time() - t0), flush=True)
    out[label] = rows
res["coil_8x8x1_stations"] = out
for key, fl in F_CASSETTES.items():
    res[f"coil_{key}_stations_foil_35um"] = [station(f, sv.FOIL_T) for f in fl]
    print(key, [(round(r["R_total_mohm"], 2), round(r["Q"], 2)) for r in res[f"coil_{key}_stations_foil_35um"]], flush=True)

# perfect-image field on the axis (no network): the B1 of the basis
zt = np.array(sv.DEPTHS_MM) * mm
b1_img = sv.coil_b1(np.stack([0 * zt, 0 * zt, zt], 1))[:, 2] * 1e6
b1_free = sv.coil_b1(np.stack([0 * zt, 0 * zt, zt], 1), sv.coil_loops(shield=False))[:, 2] * 1e6
res["b1_axis_perfect_image_uT_per_A"] = b1_img.tolist()
res["b1_axis_no_shield_uT_per_A"] = b1_free.tolist()

# ---------------------------------------------------------------- comparison
cmp_rows = []
for i, d in enumerate(sv.DEPTHS_MM):
    a, b, c = out["foil_35um"][i], out["thick_copper"][i], out["foil_70um"][i]
    cmp_rows.append(dict(depth_mm=d, f_MHz=a["f_MHz"], basis_R_total_mohm=BASIS["R_total_mohm"][i], basis_Q=BASIS["Q"][i],
                         own_R_total_thick_copper_mohm=b["R_total_mohm"], own_Q_thick_copper=b["Q"],
                         own_R_total_foil_35um_mohm=a["R_total_mohm"], own_Q_foil_35um=a["Q"],
                         own_R_total_foil_70um_mohm=c["R_total_mohm"], own_Q_foil_70um=c["Q"],
                         rel_R_thick_vs_basis=b["R_total_mohm"] / BASIS["R_total_mohm"][i] - 1,
                         rel_R_35um_vs_basis=a["R_total_mohm"] / BASIS["R_total_mohm"][i] - 1,
                         rel_Q_35um_vs_basis=a["Q"] / BASIS["Q"][i] - 1,
                         basis_b1_uT_per_A=BASIS["b1_uT_per_A"][i], own_b1_perfect_image=float(b1_img[i]),
                         own_b1_foil_35um=a["b1_axis_uT_per_A"][i], rel_b1_35um_vs_basis=a["b1_axis_uT_per_A"][i] / BASIS["b1_uT_per_A"][i] - 1,
                         snr_factor_35um_vs_thick_same_b1=math.sqrt(b["R_total_mohm"] / a["R_total_mohm"]) * a["b1_axis_uT_per_A"][i] / b["b1_axis_uT_per_A"][i]))
res["comparison"] = cmp_rows
for r in cmp_rows:
    print("CMP", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
print("done %.0f s" % res["runtime_s"])
