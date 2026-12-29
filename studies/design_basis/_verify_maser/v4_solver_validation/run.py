"""Verifier study 4 - validation of the verifier's own solvers (vfd.py) against closed forms.

  A. empty can 33 x 24 mm, TE011: frequency, copper wall Q (two ways: boundary integral and the
     Wheeler rule, i.e. the frequency change when every wall recedes by half a skin depth), mode volume
  B. exact three-layer problem: full-height eps 24 ring (bore 3.0, outer diameter 6.29) in an 18 x 12 mm can,
     transcendental equation solved here with Bessel functions
  C. all-order solver (BOR): empty-can TE/TM modes of orders m = 0, 1, 2 against the Bessel-zero formula,
     and a can completely filled with a uniaxial dielectric (eps_perp 9.394, eps_par 11.58)
  D. conduction solver: coaxial shell and plane slab against closed forms
Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v4_solver_validation/run.py   (about 1 min, 1 thread)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv, jn_zeros, jnp_zeros, jv, kv, yv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vfd  # noqa: E402

C = vfd.C_MM_NS
res: dict = {"script": "studies/design_basis/_verify_maser/v4_solver_validation/run.py"}
t0 = time.time()

# ------------------------------------------------------------------ A empty can TE011
a, d = 16.5, 24.0
x01 = jnp_zeros(0, 1)[0]                                  # 3.8317 (zero of J0' = -J1)
f_exact = C / (2 * math.pi) * math.sqrt((x01 / a) ** 2 + (math.pi / d) ** 2)
delta = vfd.skin_depth_mm(f_exact)
lam = C / f_exact
pa = math.pi * a / d
q_exact = lam / delta * (x01**2 + pa**2) ** 1.5 / (2 * math.pi * (x01**2 + (2 * a / d) * pa**2))
# mode volume by direct quadrature of the analytic field: H_z ~ J0(k r) sin, H_r ~ (kz/k) J1(k r) cos
kc, kz = x01 / a, math.pi / d
rr = np.linspace(0, a, 20001)
int_r = np.trapezoid((jv(0, kc * rr) ** 2 + (kz / kc) ** 2 * jv(1, kc * rr) ** 2) * rr, rr)
vm_exact = 2 * math.pi * int_r * d / 2                    # sin^2 and cos^2 both average 1/2; |H_z(0, d/2)| = 1
A = {"f_exact_GHz": f_exact, "Q_wall_exact_copper": q_exact, "Vm_exact_mm3": vm_exact, "runs": {}}
for h in (0.4, 0.2, 0.1):
    g = vfd.Grid(a, -d / 2, d / 2, [], h)
    te = vfd.TE0(g)
    f, psi = te.solve(f_exact * 1.01)[0]
    qi, _ = te.q_wall_integral(psi, f)
    # Wheeler: all walls recede by s; Q = f / (delta * |df/ds|)
    s = 0.02
    fp = vfd.TE0(vfd.Grid(a + s, -d / 2 - s, d / 2 + s, [], h, counts=g.counts)).solve(f)[0][0]
    fm = vfd.TE0(vfd.Grid(a - s, -d / 2 + s, d / 2 - s, [], h, counts=g.counts)).solve(f)[0][0]
    qw = f / (delta * abs((fp - fm) / (2 * s)))
    A["runs"][str(h)] = {"f_err_ppm": (f / f_exact - 1) * 1e6, "Q_boundary_integral_err_pct": (qi / q_exact - 1) * 100,
                         "Q_wheeler_err_pct": (qw / q_exact - 1) * 100,
                         "Vm_err_pct": (te.mode_volume(psi, f) / vm_exact - 1) * 100,
                         "rayleigh_residual": te.rayleigh_residual(psi, f), "unknowns": int(te.free.sum())}
    print("A", h, A["runs"][str(h)], f"{time.time() - t0:.0f}s", flush=True)
res["A_empty_can_TE011"] = A

# ------------------------------------------------------------------ B exact three-layer radial problem
ri, ro, b, H, eps = 1.5, 3.145, 9.0, 12.0, 24.0


def char(k0):
    """det of the 4x4 matching problem for E_phi(r) sin(pi z/H): bore (air), ring, outside (air), wall at b."""
    kz2 = (math.pi / H) ** 2
    q1 = eps * k0 * k0 - kz2                 # ring, propagating
    q0 = k0 * k0 - kz2                       # air
    k1 = math.sqrt(q1)

    def air_funcs(r):
        """two independent solutions and their derivatives in air (regular / singular)."""
        if q0 > 0:
            k = math.sqrt(q0)
            return (jv(1, k * r), k * (jv(0, k * r) - jv(1, k * r) / (k * r)),
                    yv(1, k * r), k * (yv(0, k * r) - yv(1, k * r) / (k * r)))
        k = math.sqrt(-q0)
        return (iv(1, k * r), k * (iv(0, k * r) - iv(1, k * r) / (k * r)),
                kv(1, k * r), -k * (kv(0, k * r) + kv(1, k * r) / (k * r)))

    def ring_funcs(r):
        return (jv(1, k1 * r), k1 * (jv(0, k1 * r) - jv(1, k1 * r) / (k1 * r)),
                yv(1, k1 * r), k1 * (yv(0, k1 * r) - yv(1, k1 * r) / (k1 * r)))

    f_i, df_i, _, _ = air_funcs(ri)                       # bore: regular solution only
    j1, dj1, y1, dy1 = ring_funcs(ri)
    j2, dj2, y2, dy2 = ring_funcs(ro)
    f_o, df_o, g_o, dg_o = air_funcs(ro)
    f_b, _, g_b, _ = air_funcs(b)
    # outside: u(r) = f(r) g(b) - g(r) f(b), zero at the wall
    u, du = f_o * g_b - g_o * f_b, df_o * g_b - dg_o * f_b
    m = np.array([[f_i, -j1, -y1, 0.0], [df_i, -dj1, -dy1, 0.0], [0.0, j2, y2, -u], [0.0, dj2, dy2, -du]])
    return np.linalg.det(m / np.abs(m).max(axis=1, keepdims=True))


ks = np.linspace(0.12, 0.40, 2801)                        # 5.7 .. 19 GHz
vals = np.array([char(k) for k in ks])
roots = [brentq(char, ks[i], ks[i + 1], xtol=1e-14) for i in range(len(ks) - 1) if vals[i] * vals[i + 1] < 0]
f_ring_exact = C * roots[0] / (2 * math.pi)
B = {"f_exact_GHz": f_ring_exact, "runs": {}}
blk = [vfd.Block("ring", ri, ro, -H / 2, H / 2, eps)]
for h in (0.2, 0.1, 0.05):
    te = vfd.TE0(vfd.Grid(b, -H / 2, H / 2, blk, h))
    f, _ = te.solve(f_ring_exact)[0]
    B["runs"][str(h)] = {"f_GHz": f, "err_ppm": (f / f_ring_exact - 1) * 1e6}
    print("B", h, B["runs"][str(h)], f"{time.time() - t0:.0f}s", flush=True)
e = [B["runs"][k]["err_ppm"] for k in ("0.2", "0.1", "0.05")]
B["observed_order"] = math.log2(abs(e[0] / e[1])) if e[1] != 0 else None
res["B_three_layer_ring"] = B

# ------------------------------------------------------------------ C all-order solver, empty can 18 x 12 mm
a, d = 9.0, 12.0


def f_mode(x, p):
    return C / (2 * math.pi) * math.sqrt((x / a) ** 2 + (p * math.pi / d) ** 2)


# the solver returns the modes just above a lower frequency bound (see vfd.BOR.solve)
Cc = {}
F_SHIFT = 5.0
for h in (0.3, 0.15):
    g = vfd.Grid(a, -d / 2, d / 2, [], h)
    row = {}
    for m in (0, 1, 2):
        exact = sorted([("TM", f_mode(x, p)) for x in jn_zeros(m, 4) for p in (0, 1, 2, 3)]
                       + [("TE", f_mode(x, p)) for x in jnp_zeros(m, 4) for p in (1, 2, 3)], key=lambda t: t[1])
        found = vfd.BOR(g, m).solve(F_SHIFT, n=6)
        errs = []
        for fn, *_ in found:
            kind, fe = min(exact, key=lambda t: abs(t[1] - fn))
            errs.append((kind, fe, (fn / fe - 1) * 100))
        row[f"m={m}"] = {"max_abs_err_pct": max(abs(t[2]) for t in errs),
                         "modes": [{"kind": k, "f_exact_GHz": fe, "err_pct": er} for k, fe, er in errs]}
        print("C", h, m, row[f"m={m}"]["max_abs_err_pct"], [round(t[1], 3) for t in errs], f"{time.time() - t0:.0f}s", flush=True)
    Cc[str(h)] = row
res["C_bor_empty_can_18x12"] = Cc
# can filled with a uniaxial dielectric, c on the axis: TE modes see eps_perp, TM modes
# kc^2/eps_par + kz^2/eps_perp = k0^2
ep, epar = 9.394, 11.58
g = vfd.Grid(a, -d / 2, d / 2, [vfd.Block("fill", 0, a, -d / 2, d / 2, ep, eps_par=epar)], 0.15)
row = {}
for m in (0, 1):
    exact = sorted([C / (2 * math.pi) * math.sqrt((x / a) ** 2 / epar + (p * math.pi / d) ** 2 / ep) for x in jn_zeros(m, 4) for p in (0, 1, 2, 3)]
                   + [C / (2 * math.pi) * math.sqrt(((x / a) ** 2 + (p * math.pi / d) ** 2) / ep) for x in jnp_zeros(m, 4) for p in (1, 2, 3)])
    found = vfd.BOR(g, m).solve(1.5, n=6)
    errs = [(min(exact, key=lambda v: abs(v - fn)), fn) for fn, *_ in found]
    row[f"m={m}"] = {"max_abs_err_pct": max(abs(fn / fe - 1) * 100 for fe, fn in errs), "f_exact_GHz": [t[0] for t in errs],
                     "note": "for m >= 1 the modes of a uniaxially filled can are still pure TE (eps_perp) or TM"}
    print("C uniaxial", m, row[f"m={m}"]["max_abs_err_pct"], flush=True)
res["C_bor_uniaxial_filled_can"] = row

# ------------------------------------------------------------------ D conduction
# coaxial shell: heat P released in r < r1 (k very high), shell r1..r2 of conductivity k, outer block fixed
r1, r2, L, k, P = 1.0, 3.0, 4.0, 2.0, 1.5
blk = [vfd.Block("core", 0, r1, 0, L, k_th=1e6), vfd.Block("shell", r1, r2, 0, L, k_th=k),
       vfd.Block("sink", r2, 3.5, 0, L, k_th=1e6, fixed_t=0.0)]
T, means = vfd.thermal_solve(vfd.Grid(3.5, 0, L, blk, 0.05), "core", P)
exact = P * math.log(r2 / r1) / (2 * math.pi * k * 1e-3 * L)
D = {"coaxial_shell": {"T_core_K": means["core"]["mean"], "exact_K": exact, "err_pct": (means["core"]["mean"] / exact - 1) * 100}}
# slab: P through a rod of radius 1.4, length 5, k 38, fixed far end; source in a thin high-k cap
blk = [vfd.Block("air", 0, 3, 0, 6, k_th=1e-9), vfd.Block("cap", 0, 1.4, 5.0, 5.2, k_th=1e6), vfd.Block("rod", 0, 1.4, 0, 5.0, k_th=38.0),
       vfd.Block("sink", 0, 3, -0.5, 0, k_th=1e6, fixed_t=0.0)]
T, means = vfd.thermal_solve(vfd.Grid(3, -0.5, 6, blk, 0.05), "cap", P)
exact = P * 5.0 / (38e-3 * math.pi * 1.4**2)
D["rod"] = {"T_cap_K": means["cap"]["mean"], "exact_K": exact, "err_pct": (means["cap"]["mean"] / exact - 1) * 100}
res["D_conduction"] = D
print("D", D, flush=True)

res["runtime_s"] = time.time() - t0
(HERE / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
print(json.dumps({k: v for k, v in res.items() if k != "C_bor_empty_can_18x12"}, indent=1))
