"""b00 - validation of the verifier's own solvers (bslib.py) against closed forms and against magpylib.

magpylib is used here only as a general reference library (field of a cuboid, getFT); none of the panel's or the
chief's study code is imported.

  V1  cuboid field: random outside points against magpylib; centre of a cube face against the textbook axis formula
  V2  far field of the plate against its point dipole
  V3  Akoun-Yonnet force: far-field dipole formula; gradient of the Akoun-Yonnet energy; surface-charge
      quadrature; magpylib getFT (two cubes 1 mm apart; neighbours 0.05 mm apart; diagonal neighbours)
  V4  circular filament: axis field, flux from A_phi against the integral of B_z, mutual inductance
  V5  straight segments: long wire, square loop centre, curl of A against B
  V6  inductance of a rectangle from partial inductances against the handbook closed form
  V7  finite volumes: slab with film coefficients, hollow cylinder, perfused half space, heated disc on a
      half space, transient surface flux, lumped cooling, coaxial capacitor, wire over a plane (staircase)
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b00_validation/run.py   (about 2 s)
Writes results.json next to this file.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import magpylib as magpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t0 = time.time()
MU0, mm = b.MU0, 1e-3
rng = np.random.default_rng(20261229)
V = []


def add(check, model, reference, note=""):
    model_a, ref_a = np.atleast_1d(np.asarray(model, float)), np.atleast_1d(np.asarray(reference, float))
    err = float(np.max(np.abs(model_a - ref_a) / np.maximum(np.abs(ref_a), 1e-300)))
    V.append(dict(check=check, model=model, reference=reference, max_rel_error=err, note=note))
    print(f"{check[:100]:100s} {err:9.2e}", flush=True)


# ------------------------------------------------------------------ V1 cuboid field
cube = magpy.magnet.Cuboid(polarization=(1.45, 0, 0), dimension=(b.CUBE,) * 3, position=(0, 0, 0))
pts = rng.uniform(-40 * mm, 40 * mm, (4000, 3))
pts = pts[np.max(np.abs(pts), axis=1) > 6.6 * mm]
ref = cube.getB(pts)
mine = b.cuboid_bx(pts, [[0, 0, 0]], (b.CUBE,) * 3, 1.45)
V.append(dict(check="cuboid field at 3,900 random outside points against magpylib (largest |dB| / largest |B|)",
              model=float(np.abs(mine - ref).max()), reference=0.0, max_rel_error=float(np.abs(mine - ref).max() / np.abs(ref).max())))
print(V[-1]["check"], V[-1]["max_rel_error"])
a = b.CUBE
x = 1e-9
axis = 1.45 / math.pi * (math.atan(a * a / (2 * x * math.sqrt(4 * x * x + 2 * a * a))) - math.atan(a * a / (2 * (a + x) * math.sqrt(4 * (a + x) ** 2 + 2 * a * a))))
add("centre of a cube pole face: B_x against the block axis formula (T)", float(b.cuboid_bx([[a / 2 + x, 0, 0]], [[0, 0, 0]], (a,) * 3, 1.45)[0, 0]), axis)
c64 = b.plate_cubes(8, 8)
col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(1.45, 0, 0), dimension=(a,) * 3, position=tuple(c)) for c in c64])
pz = np.array([[0, 0, d * mm] for d in (5, 10, 15, 20)] + [[10 * mm, 0, 10 * mm], [0, 10 * mm, 10 * mm], [60 * mm, 20 * mm, -3 * mm]])
add("8 x 8 plate (pitch 12.75 mm, face 7.0 mm): |B| at seven points against magpylib (T)",
    np.linalg.norm(b.cuboid_bx(pz, c64, (a,) * 3, 1.45), axis=1).tolist(), np.linalg.norm(col.getB(pz), axis=1).tolist())

# ------------------------------------------------------------------ V2 far field
m = b.dipole_moment(c64, (a,) * 3, 1.45)
r5 = 5.0
far = b.cuboid_bx([[r5, 0, -13.35 * mm], [0, r5, -13.35 * mm]], c64, (a,) * 3, 1.45)
add("plate far field at 5 m, along and across the moment, against the point dipole (T)",
    [float(far[0, 0]), float(far[1, 0])], [MU0 * m / (2 * math.pi * r5**3), -MU0 * m / (4 * math.pi * r5**3)])

# ------------------------------------------------------------------ V3 forces
d3 = (a, a, a)
m1 = 1.45 / MU0 * a**3
sep = 20 * a
f = b.ay_force([0, 0, 0], d3, 1.45, [sep, 0, 0], d3, 1.45)
add("two cubes 20 edges apart head to tail: Akoun-Yonnet F_x against the dipole formula -3 mu0 m^2 / (2 pi r^4) (N)",
    float(f[0]), -3 * MU0 * m1**2 / (2 * math.pi * sep**4), "dipole formula is accurate to (a/r)^2 ~ 1e-3 here")
f = b.ay_force([0, 0, 0], d3, 1.45, [0, sep, 0], d3, 1.45)
add("same, side by side: F_y against +3 mu0 m^2 / (4 pi r^4) (N)", float(f[1]), 3 * MU0 * m1**2 / (4 * math.pi * sep**4), "repulsion")
add("same, head to tail: Akoun-Yonnet energy against the dipole energy -mu0 m^2 / (2 pi r^3) (J)",
    float(b.ay_energy([0, 0, 0], d3, 1.45, [sep, 0, 0], d3, 1.45)), -MU0 * m1**2 / (2 * math.pi * sep**3), "fixes the sign of the energy")
cases = {"head to tail, gap 1 mm": [a + 1 * mm, 0, 0], "head to tail, gap 0.05 mm": [a + 0.05 * mm, 0, 0],
         "side by side, gap 0.05 mm": [0, a + 0.05 * mm, 0], "diagonal neighbour": [a + 0.05 * mm, a + 0.05 * mm, 0],
         "general offset": [9 * mm, 15 * mm, 4 * mm], "stacked in z with lateral shift": [3 * mm, 1 * mm, a + 2 * mm]}
h = 0.2e-6
for label, c2 in cases.items():
    c2 = np.array(c2, float)
    fa = b.ay_force([0, 0, 0], d3, 1.45, c2, d3, 1.45)
    fe = np.array([-(b.ay_energy([0, 0, 0], d3, 1.45, c2 + h * e, d3, 1.45) - b.ay_energy([0, 0, 0], d3, 1.45, c2 - h * e, d3, 1.45)) / (2 * h)
                   for e in np.eye(3)])
    fq, _ = b.charge_force([[0, 0, 0]], 1.45, [c2], 1.45, n_panel=8, n_gauss=10)
    tgt = magpy.magnet.Cuboid(polarization=(1.45, 0, 0), dimension=d3, position=tuple(c2))
    fm = np.asarray(magpy.getFT(cube, tgt, meshing=(6, 6, 6))[0]).reshape(-1, 3).sum(axis=0)
    scale = np.linalg.norm(fa)
    V.append(dict(check=f"two cubes, {label}: Akoun-Yonnet force (N) against the gradient of its energy, the surface-charge quadrature and magpylib getFT",
                  model=fa.tolist(), reference=dict(energy_gradient=fe.tolist(), charge_quadrature=fq.tolist(), magpylib_getFT_meshing_6=fm.tolist()),
                  max_rel_error=float(np.linalg.norm(fa - fe) / scale),
                  rel_difference_charge_quadrature=float(np.linalg.norm(fa - fq) / scale),
                  rel_difference_magpylib_getFT=float(np.linalg.norm(fa - fm) / scale)))
    print(f"force {label:34s} AY {np.round(fa, 3)}  dE {np.linalg.norm(fa - fe) / scale:.1e}  quad {np.linalg.norm(fa - fq) / scale:.1e}  getFT {np.linalg.norm(fa - fm) / scale:.1e}", flush=True)
# one cube on a steel plate through a 20 um coating gap: image is a cube head to tail at twice the gap
f = b.ay_force([0, 0, 0], d3, 1.45, [a + 40e-6, 0, 0], d3, 1.45)
V.append(dict(check="one 12.7 mm N52 cube on thick steel, 20 um gap (image method): pull (N); vendor value quoted by the system memo 103.0 N (not opened by me)",
              model=float(-f[0]), reference=103.0, max_rel_error=float(abs(-f[0] / 103.0 - 1)), note="information: Br of the real cube and the plating are unknown"))
print(V[-1]["check"][:70], V[-1]["model"])

# ------------------------------------------------------------------ V4 circular filament
a0, z0 = 13.5 * mm, 10 * mm
br, bz = b.loop_b(np.array([0.0, 5 * mm]), z0, a0, 0.0)
add("loop: B_z on the axis against mu0 a^2 / (2 (a^2 + z^2)^1.5)", float(bz[0]), MU0 * a0**2 / (2 * (a0**2 + z0**2) ** 1.5))
rr = np.linspace(0, 9 * mm, 20001)
_, bzz = b.loop_b(rr, z0, a0, 0.0)
flux = float(np.trapezoid(bzz * 2 * math.pi * rr, rr))
add("loop: 2 pi r A_phi at r = 9 mm against the integral of B_z over the disc", float(2 * math.pi * 9 * mm * b.loop_aphi(9 * mm, z0, a0, 0.0)), flux)
ang = np.linspace(0, 2 * math.pi, 4001)
da = ang[1] - ang[0]
b0_, d0 = 9 * mm, 4 * mm
neu = 0.0
phi2 = ang[:-1] + da / 2
for p1 in ang[:-1] + da / 2:
    dist = np.sqrt(a0**2 + b0_**2 - 2 * a0 * b0_ * np.cos(phi2 - p1) + d0**2)
    neu += np.sum(np.cos(phi2 - p1) / dist) * a0 * b0_ * da * da
add("mutual inductance of two coaxial loops (Maxwell) against a Neumann double sum", b.loop_mutual(a0, b0_, d0), MU0 / (4 * math.pi) * neu)

# ------------------------------------------------------------------ V5 straight segments
Lw = 200.0
bw = b.seg_b([[0.01, 0, 0]], [[0, 0, -Lw]], [[0, 0, Lw]], 3.0)
add("long straight wire: B at 10 mm against mu0 I / (2 pi r)", float(bw[0, 1]), MU0 * 3.0 / (2 * math.pi * 0.01))
s = 0.03
sq0 = np.array([[-s / 2, -s / 2, 0], [s / 2, -s / 2, 0], [s / 2, s / 2, 0], [-s / 2, s / 2, 0]])
sq1 = np.roll(sq0, -1, axis=0)
add("square loop: B_z at the centre against 2 sqrt(2) mu0 I / (pi a)", float(b.seg_b([[0, 0, 0]], sq0, sq1, 1.0)[0, 2]), 2 * math.sqrt(2) * MU0 / (math.pi * s))
p = np.array([0.004, -0.007, 0.011])
hh = 1e-6
curl = np.zeros(3)
A = lambda q: b.seg_a([q], sq0, sq1, 1.0)[0]
dA = np.array([(A(p + hh * e) - A(p - hh * e)) / (2 * hh) for e in np.eye(3)])          # dA[i, j] = d A_j / d x_i
curl = np.array([dA[1, 2] - dA[2, 1], dA[2, 0] - dA[0, 2], dA[0, 1] - dA[1, 0]])
add("square loop: curl of the vector potential against the Biot-Savart field at an off-axis point (T)", curl.tolist(), b.seg_b([p], sq0, sq1, 1.0)[0].tolist())

# ------------------------------------------------------------------ V6 inductance of a rectangle
la, lb, w_, t_ = 0.060, 0.026, 0.6e-3, 0.07e-3
rho = 0.2235 * (w_ + t_) / math.exp(-0.25)          # round wire with the same geometric mean distance
dg = math.hypot(la, lb)
hand = MU0 / math.pi * (-2 * (la + lb) + 2 * dg - la * math.log((la + dg) / lb) - lb * math.log((lb + dg) / la)
                        + la * math.log(2 * la / rho) + lb * math.log(2 * lb / rho)) + MU0 * (la + lb) / (4 * math.pi)
r0 = np.array([[0, 0, 0], [lb, 0, 0], [lb, la, 0], [0, la, 0]])
add("rectangle 60 x 26 mm of 0.6 x 0.07 mm tape: partial-inductance sum against the handbook formula for the equivalent round wire (H)",
    b.neumann_L(r0, np.roll(r0, -1, axis=0), w_, t_), hand, "checks the bookkeeping of self and mutual terms; tape self term after Ruehli")
# parallel-filament formula against a numerical double integral
l1, l2, s_, d_ = 0.06, 0.045, 0.012, 0.0008
xa = (np.arange(4000) + 0.5) / 4000 * l1
xb = s_ + (np.arange(4000) + 0.5) / 4000 * l2
num = MU0 / (4 * math.pi) * np.sum(1.0 / np.sqrt((xa[:, None] - xb[None, :]) ** 2 + d_**2)) * (l1 / 4000) * (l2 / 4000)
add("mutual inductance of two parallel filaments (closed form) against a numerical double integral (H)", float(b._m_parallel(l1, l2, s_, d_)), float(num))

# ------------------------------------------------------------------ V7 finite volumes
# (a) slab: two layers, film coefficients both sides, planar
e1 = np.linspace(0, 0.01, 4)
e2 = b.lines([0, 0.002, 0.007], 0.00025)
g = b.FV2D(e1, e2, axisym=False)
g.paint(g.box(-1, 1, 0, 0.002), k=0.2)
g.paint(g.box(-1, 1, 0.002, 0.007), k=2.0)
g.assemble()
g.robin(g.box(-1, 1, 0, e2[1]), "2-", 50.0, 40.0)
g.robin(g.box(-1, 1, e2[-2], 1), "2+", 10.0, 20.0)
u = g.steady()
q_exact = (40.0 - 20.0) / (1 / 50 + 0.002 / 0.2 + 0.005 / 2.0 + 1 / 10)
add("two-layer slab with film coefficients: heat flux (W/m2)", float(sum(gg * (u.ravel()[c] - ui) for c, gg, ui, _ in g._bc if ui == 20.0)) / 0.01, q_exact)
# (b) hollow cylinder: inner radius fixed, outer film
e1 = b.lines([0.005, 0.03], 0.0005)
g = b.FV2D(e1, np.linspace(0, 0.01, 3), axisym=True)
g.paint(g.box(0, 1, -1, 1), k=1.5)
g.assemble()
g.robin(g.box(0, e1[1], -1, 1), "1-", None, 80.0)
g.robin(g.box(e1[-2], 1, -1, 1), "1+", 12.0, 20.0)
u = g.steady()
q_cyl = (80.0 - 20.0) / (math.log(0.03 / 0.005) / (2 * math.pi * 1.5 * 0.01) + 1 / (12.0 * 2 * math.pi * 0.03 * 0.01))
add("hollow cylinder, fixed inside, film outside: heat flow (W)", float(sum(gg * (u.ravel()[c] - ui) for c, gg, ui, _ in g._bc if ui == 20.0)), q_cyl,
    "half-cell film resistance is linear in r, the bulk is logarithmic")
# (c) perfused half space with a uniform surface flux, planar: rise = q / sqrt(k p)
e2 = b.lines([0, 0.02, 0.2], lambda z: 0.0002 if z < 0.02 else 0.002)
g = b.FV2D(np.linspace(0, 0.01, 3), e2, axisym=False)
g.paint(g.box(-1, 1, -1, 1), k=0.5, perf=2700.0)
g.perf_u = 37.0
g.src[:, 0] = 500.0 / g.d2[0]
g.assemble()
u = g.steady()
surf = 1.5 * u[0, 0] - 0.5 * u[0, 1]
add("perfused half space, uniform surface flux 500 W/m2: surface rise against q / sqrt(k p) (K)", float(surf - 37.0), 500.0 / math.sqrt(0.5 * 2700.0),
    "flux put into the first 0.2 mm cell; surface value by linear extrapolation")
# (d) heated disc on a half space: centre rise q a / k, mean 8 q a / (3 pi k); two domain sizes, extrapolated in 1/R
a_d, q_d, k_d = 0.01, 1000.0, 0.5


def disc(scale):
    hr = lambda r: 0.00025 if r < 0.015 else (0.001 if r < 0.05 else 0.008 * scale / 20)
    e1 = b.lines([0, a_d, 0.015, 0.05, scale * a_d], hr)
    e2 = b.lines([0, 0.015, 0.05, scale * a_d], hr)
    g = b.FV2D(e1, e2, axisym=True)
    g.paint(g.box(-1, 1e9, -1, 1e9), k=k_d)
    g.src[g.c1 < a_d, 0] = q_d / g.d2[0]
    g.assemble()
    g.robin(g.box(e1[-2], 1e9, -1, 1e9), "1+", None, 0.0)
    g.robin(g.box(-1, 1e9, e2[-2], 1e9), "2+", None, 0.0)
    u = g.steady()
    s_ = 1.5 * u[:, 0] - 0.5 * u[:, 1]
    inside = g.c1 < a_d
    return float(s_[0]), float(np.sum(s_[inside] * g.a2[inside]) / np.sum(g.a2[inside]))


c20, m20 = disc(20)
c40, m40 = disc(40)
add("uniform-flux disc on a half space: centre rise, boxes of 20 and 40 radii extrapolated in 1/R (K)", 2 * c40 - c20, q_d * a_d / k_d)
add("same: mean rise over the disc against 8 q a / (3 pi k) (K)", 2 * m40 - m20, 8 * q_d * a_d / (3 * math.pi * k_d))
# (e) transient: half space with a constant surface flux, planar
e2 = b.lines([0, 0.01, 0.1], lambda z: 0.0001 if z < 0.01 else 0.001)
g = b.FV2D(np.linspace(0, 0.01, 3), e2, axisym=False)
g.paint(g.box(-1, 1, -1, 1), k=0.5, cap=3.78e6)
g.src[:, 0] = 800.0 / g.d2[0]
g.assemble()
res_t = {}
for per in (24, 48):
    times = b.time_ladder(60.0, 0.02 * 24 / per, per_level=per)
    hist = g.transient(np.zeros((g.n1, g.n2)), times)
    res_t[per] = np.interp(60.0, times, [1.5 * hh_[0, 0] - 0.5 * hh_[0, 1] for hh_ in hist])
alpha = 0.5 / 3.78e6
add("half space, constant surface flux 800 W/m2 for 60 s: surface rise, Richardson of two step ladders (K)", float(2 * res_t[48] - res_t[24]),
    2 * 800.0 / 0.5 * math.sqrt(alpha * 60.0 / math.pi), f"single ladders: {res_t[24]:.4f} and {res_t[48]:.4f}")
# (f) lumped cooling through a film at one time constant
g = b.FV2D(np.linspace(0, 0.001, 2), np.linspace(0, 0.001, 2), axisym=False)
g.paint(g.box(-1, 1, -1, 1), k=400.0, cap=3.45e6)
g.assemble()
g.robin(g.box(-1, 1, -1, 1), "2+", 10.0, 0.0)
tau = 3.45e6 * 0.001 / 10.0
for per in (200, 400):
    times = np.linspace(0, tau, per + 1)
    res_t[per] = g.transient(np.ones((1, 1)), times)[-1][0, 0]
add("lumped cooling after one time constant, Richardson of 200 and 400 backward-Euler steps", float(2 * res_t[400] - res_t[200]), math.exp(-1.0),
    f"single runs: {res_t[200]:.5f} and {res_t[400]:.5f}; the 0.5 um half cell adds 1e-5 to the film resistance")
# (g) coaxial capacitor per metre, axisymmetric with fixed cells
e1 = b.lines([0, 0.0005, 0.004], 0.00005)
g = b.FV2D(e1, np.linspace(0, 1.0, 3), axisym=True)
g.paint(g.box(-1, 1, -1, 2), k=3.0 * b.EPS0)
inner = g.box(-1, 0.0005, -1, 2)
g.paint(inner, k=1e9 * b.EPS0, fixed=1.0)          # conductor: no potential drop inside its own half cell
g.assemble()
g.robin(g.box(e1[-2], 1, -1, 2), "1+", None, 0.0)
u = g.steady()
add("coaxial capacitor (eps_r 3, radii 0.5 and 4 mm): charge per volt and metre against 2 pi eps / ln(b/a) (F/m)", g.fixed_flow(u, inner),
    2 * math.pi * 3.0 * b.EPS0 / math.log(8.0), "conductor cells carry a very large permittivity, so its surface is the cell face")
# (h) round wire over a plane, planar, staircase circle: C' = 2 pi eps / acosh(h / a)
aw, hw = 0.5e-3, 1.2e-3
for cell in (0.05e-3, 0.025e-3):
    hx = lambda x: cell if abs(x) < 2.5e-3 else 0.25e-3
    e1 = b.lines([-0.03, -2.5e-3, -aw, 0, aw, 2.5e-3, 0.03], hx)
    e2 = b.lines([0, hw - aw, hw, hw + aw, 3.5e-3, 0.03], lambda z: cell if z < 3.5e-3 else 0.25e-3)
    g = b.FV2D(e1, e2, axisym=False)
    g.paint(g.box(-1, 1, -1, 1), k=b.EPS0)
    wire = g.circle(0.0, hw, aw)
    g.paint(wire, k=1e9 * b.EPS0, fixed=1.0)
    g.assemble()
    g.robin(g.box(-1, 1, -1, e2[1]), "2-", None, 0.0, "plane")
    u = g.steady()
    res_t[cell] = g.bc_flow(u, "plane")
add("round wire (1 mm) 1.2 mm above a plane, staircase circle on 50 and 25 um cells: charge on the plane per volt (F/m)",
    [float(res_t[0.05e-3]), float(res_t[0.025e-3])], [2 * math.pi * b.EPS0 / math.acosh(hw / aw)] * 2,
    "box of +-30 mm, open top and sides (zero normal flux); the staircase error bounds the accuracy of the coil capacitance in b05")

out = {"script": "studies/design_basis/_verify_basis_safety/b00_validation/run.py", "validation": V,
       "largest_error_of_the_closed_form_checks": max(v["max_rel_error"] for v in V if "vendor" not in v["check"]),
       "runtime_s": time.time() - t0}
b.dump(HERE / "results.json", out)
print("done in %.1f s" % out["runtime_s"])
