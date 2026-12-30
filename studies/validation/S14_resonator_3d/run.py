"""S14 - the maser resonator XF in three dimensions.

What is modelled
  V  solver checks.  The axisymmetric solver of the panel against the closed form of an empty can.
     The 3D edge-element solver (fem3d.py) against: the closed-form modes of the empty can
     (TM010, TE111, TE011: frequency, wall Q by two routes); a can filled with a lossy uniaxial
     crystal (closed forms of the ordinary and the extraordinary modes, Q); a dielectric tube in
     a can (exact TE0 solution of the layered cylinder); a coaxial quarter-wave line that
     radiates into a matched line (closed-form complex frequency: the external-Q route); and
     the axisymmetric solver on the body-of-revolution version of XF, with mesh convergence.
  A  the baseline: XF as the panel solved it, with the dimensions of the design basis.
  B  the real part, one part after the other: ring in the closed can, the two tilted diamond
     plates, the stepped uniaxial sapphire rods with wedge ends, the spacer tubes, counterbores
     and holes, the coupling loop on its cable.  Frequency, Q0, loss by part, filling factor
     with B1 perpendicular to B0, angles between B1 and B0, leakage through the holes, mount A.
  C  every mode within 1.5 GHz of 9.8 GHz, without and with the loop.
  D  external Q against insertion, rotation and radius of the loop, for the plain cable and for
     the cable with a series gap; frequency pull.
  E  sensitivities (axisymmetric solver; ring off axis and plate thickness in 3D), temperature
     coefficient, tolerance table, yield of 9.800 GHz +- 10 MHz after lapping (Monte Carlo).
  F  the B1 field over the diamond as a text file for the pump and line-shape studies.

Run:   python studies/validation/S14_resonator_3d/run.py            (the full run: cloud machine,
           4 threads; every 3D solve is cached in out/ and the run can be started again)
       python studies/validation/S14_resonator_3d/run.py --quick    (first-order elements, a
           handful of cases; under a minute; proves nothing)
       python tools/cloud/nvcloud.py run --out studies/validation/S14_resonator_3d --timeout 14000 \
           -- python studies/validation/S14_resonator_3d/run.py
Writes results.json, b1_diamond.csv and the figures next to this file.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
THREADS = min(8, int(os.environ["OMP_NUM_THREADS"]))

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

try:
    import ngsolve  # noqa: F401
except ImportError:                      # the rented machine starts without it
    if os.environ.get("NVCLOUD") != "1":
        raise
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ngsolve>=6.2.2404"], check=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import axi  # noqa: E402
import fem3d  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xfgeo  # noqa: E402
import xflib  # noqa: E402
from scipy.special import jn_zeros, jnp_zeros  # noqa: E402
from vp import Record, basis, basis_sha256  # noqa: E402

QUICK = "--quick" in sys.argv
FRESH = "--fresh" in sys.argv
B = basis()
ORDER = 1 if QUICK else 2            # elements of the resonator models
ORDER_CHECK = 2                      # elements of the small closed-form checks, also in a quick run
F0 = B["res_frequency_Hz"] / 1e9
OUT = HERE / "out" / ("quick" if QUICK else "full")
T_START = time.time()
MS_LOOP = dict(wire=0.3, coax=0.4, grading=0.5, curvature=1.0)
B_ROUGH = 1.2          # the surface-resistance factor REQ-RES-007 allows (the first issue has no key for it)
RC_MODEL = 3.7         # mm: the cable of REQ-RES-009 at 3.6 mm leaves 5 um to the spacer tube, see the README
TIPS = [0.2, 0.6, 1.0, 1.5, 1.9]      # clearance of the loop wire above the ring face, mm
GAP_MM = 0.1           # length of the dielectric-filled gap that stands for the series capacitor
GAP_EPS = 12.0
CODE = "".join(hashlib.sha256((HERE / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in ("fem3d.py", "xfgeo.py", "xflib.py", "axi.py"))


def log(*a) -> None:
    print(*a, f"[{time.time() - T_START:.0f} s]", flush=True)


def stage(name: str, fn, **params) -> dict:
    """Run one chunk of the study, or read it from out/ if code, inputs and basis are unchanged."""
    key = hashlib.sha256((CODE + inspect.getsource(fn) + json.dumps(params, sort_keys=True, default=str)
                          + basis_sha256() + str(ORDER)).encode()).hexdigest()
    path = OUT / f"{name}.json"
    if path.is_file() and not FRESH:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("key") == key:
            return data["result"]
    t0 = time.time()
    result = fn(**params)
    OUT.mkdir(parents=True, exist_ok=True)
    data = dict(key=key, seconds=round(time.time() - t0, 1), machine="colab" if os.environ.get("NVCLOUD") == "1" else "local",
                threads=THREADS, result=result)
    path.write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    log(f"  {name}: {data['seconds']} s")
    return json.loads(json.dumps(result, default=float))


def stage_seconds() -> dict:
    out = {}
    for path in sorted(OUT.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        out[path.stem] = (d["seconds"], d["machine"], d["threads"])
    return out


# ════════════════════════════════════════════════════════════════════ solver checks (3D)
def _cylinder_mesh(b: float, H: float, h: float, order: int, inner: tuple | None = None, hin: float | None = None):
    import ngsolve as ng
    from netgen.occ import Cylinder, Glue, OCCGeometry, Pnt, Z

    cyl = Cylinder(Pnt(0, 0, 0), Z, r=b, h=H)
    cyl.faces.name = "wall"
    if inner is None:
        cyl.mat("fill")
        shape = cyl
    else:
        r0, r1 = inner
        tube = Cylinder(Pnt(0, 0, 0), Z, r=r1, h=H) - Cylinder(Pnt(0, 0, -1), Z, r=r0, h=H + 2)
        tube.faces.name = "iface"
        tube.faces.Min(Z).name = "wall"
        tube.faces.Max(Z).name = "wall"
        rest = cyl - tube
        tube.mat("tube")
        tube.maxh = hin
        rest.mat("fill")
        shape = Glue([rest, tube])
    mesh = ng.Mesh(OCCGeometry(shape).GenerateMesh(maxh=h))
    mesh.Curve(max(order, 2) + 1)
    return mesh


def _azimuthal(prob, mode) -> complex:
    ng = prob.ng
    e, _ = prob.field(mode)
    r = ng.sqrt(ng.x * ng.x + ng.y * ng.y + 1e-30)
    return complex(prob.integrate(e * ng.CoefficientFunction((-ng.y / r, ng.x / r, 0))))


def _te0_of(prob, modes):
    """The TE0 member of a group of modes: the combination with the largest net azimuthal field.
    (TE011 of an empty cylinder has the frequency of the two TM111 modes.)"""
    a = np.array([_azimuthal(prob, m) for m in modes])
    if modes[0].info["complex"]:
        return modes[int(np.argmax(np.abs(a)))]
    c = a.real / np.linalg.norm(a.real)
    k = complex(sum(ci**2 * m.k.real for ci, m in zip(c, modes)))
    return fem3d.Mode(k, sum(ci * m.vec for ci, m in zip(c, modes)), modes[0].info)


def check_empty(b: float, H: float, h: float, order: int) -> dict:
    """Empty copper can: TM010, TE111 and TE011 against the closed forms."""
    mesh = _cylinder_mesh(b, H, h, order)
    prob = fem3d.Problem(mesh, {}, order=order, pec="wall", threads=THREADS)
    c = fem3d.C_MM_GHZ / (2 * math.pi)
    x01, x11p = jn_zeros(0, 1)[0], jnp_zeros(1, 1)[0]
    f_tm010 = c * x01 / b
    f_te111 = c * math.hypot(x11p / b, math.pi / H)
    te = axi.analytic.empty_te0np(b, H)
    out = dict(h=h, order=order, elements=int(mesh.ne))
    rs1 = fem3d.surface_resistance(1.0, xflib.SIGMA_CU)
    # TM010
    m = prob.solve(f_tm010, n=1)[0]
    rs = rs1 * math.sqrt(f_tm010)
    q_exact = fem3d.Z0 / rs * x01 / (2 * (1 + b / H))
    ml = prob.solve(f_tm010, n=1, rs_wall=rs1, track=lambda p, md: 1.0)[0]
    out["tm010"] = dict(f=m.f, f_exact=f_tm010, q_energy=prob.loss_budget(m, rs)["q_wall"], q_impedance=ml.q, q_exact=q_exact,
                        pull=(ml.f - m.f) / m.f, pull_exact=-1 / (2 * q_exact))
    out["ndof"] = prob.ndof
    # TE111 (a pair)
    pair = prob.solve(f_te111, n=2)
    out["te111"] = dict(f=[md.f for md in pair], f_exact=f_te111)
    # TE011 (with the TM111 pair at the same frequency)
    trio = prob.solve(te["f_ghz"], n=3)
    m = _te0_of(prob, trio)
    rs = rs1 * math.sqrt(te["f_ghz"])
    q_exact = te["geometry_factor_ohm"] / rs
    lossy = prob.solve(te["f_ghz"], n=3, rs_wall=rs1, track=lambda p, md: abs(_azimuthal(p, md)))
    ml = _te0_of(prob, lossy)
    hc = prob.h_at(m, np.array([[0.0, 0.0, H / 2]]))[0]
    out["te011"] = dict(f=[md.f for md in trio], f_exact=te["f_ghz"], q_energy=prob.loss_budget(m, rs)["q_wall"], q_impedance=ml.q,
                        q_exact=q_exact, vm_axis=prob.h2_total(m) / float((np.abs(hc) ** 2).sum()), vm_axis_exact=te["vm_axis_mm3"])
    return out


def check_uniaxial(b: float, H: float, h: float, order: int, eps_perp: float, eps_par: float, tand: float) -> dict:
    """Can filled with a lossy uniaxial crystal, c on the axis: ordinary and extraordinary modes."""
    mesh = _cylinder_mesh(b, H, h, order)
    prob = fem3d.Problem(mesh, {"fill": fem3d.Dielectric((eps_perp, eps_perp, eps_par), tand)}, order=order, pec="wall", threads=THREADS)
    c = fem3d.C_MM_GHZ / (2 * math.pi)
    x01, x11p = jn_zeros(0, 1)[0], jnp_zeros(1, 1)[0]
    beta = math.pi / H
    exact = dict(tm010=c * x01 / b / math.sqrt(eps_par), te111=c * math.hypot(x11p / b, beta) / math.sqrt(eps_perp),
                 tm011=c * math.sqrt((x01 / b) ** 2 / eps_par + beta**2 / eps_perp))
    te = axi.analytic.empty_te0np(b, H)
    exact["te011"] = te["f_ghz"] / math.sqrt(eps_perp)
    out = dict(h=h, order=order, elements=int(mesh.ne), exact=exact, f={})
    for name, n in (("tm010", 1), ("te111", 2), ("tm011", 1)):
        out["f"][name] = [md.f for md in prob.solve(exact[name], n=n)]
    rs1 = fem3d.surface_resistance(1.0, xflib.SIGMA_CU)
    lossy = prob.solve(exact["te011"], n=3, lossy=True, rs_wall=rs1, track=lambda p, md: abs(_azimuthal(p, md)))
    ml = _te0_of(prob, lossy)
    q_wall = te["geometry_factor_ohm"] / math.sqrt(eps_perp) / (rs1 * math.sqrt(exact["te011"]))
    out["f"]["te011"] = [ml.f]
    out["q_te011"] = ml.q
    out["q_te011_exact"] = 1 / (tand + 1 / q_wall)
    out["ndof"] = prob.ndof
    return out


def check_tube(b: float, H: float, r0: float, r1: float, eps: float, h: float, hin: float, order: int) -> dict:
    """Dielectric tube of full height in a can: exact TE0 solution of the layered cylinder."""
    mesh = _cylinder_mesh(b, H, h, order, inner=(r0, r1), hin=hin)
    prob = fem3d.Problem(mesh, {"tube": fem3d.Dielectric.iso(eps)}, order=order, pec="wall", threads=THREADS)
    exact = axi.analytic.radial_layers_f([r0, r1, b], [1.0, eps, 1.0], H)[0]
    modes = prob.solve(exact, n=3)
    a = [abs(_azimuthal(prob, m)) for m in modes]
    m = modes[int(np.argmax(a))]
    en = prob.energies(m)
    return dict(f=m.f, f_exact=exact, elements=int(mesh.ne), ndof=prob.ndof, energy_balance=en["balance"], share_tube=en["share"]["tube"])


def check_coax(a: float, bo: float, l1: float, l2: float, eps1: float, h: float, order: int, m_axial: int) -> dict:
    """A shorted coaxial line of permittivity eps1 that opens into an air line with a matched port.

    The field is the TEM wave everywhere, so the complex resonances are those of a transmission
    line: k = ((2 m + 1) pi + j ln(1 / G)) / (2 sqrt(eps1) l1), G = (sqrt(eps1) - 1) / (sqrt(eps1) + 1).
    """
    import ngsolve as ng
    from netgen.occ import Cylinder, Glue, OCCGeometry, Pnt, Z

    def ann(z0, z1):
        return Cylinder(Pnt(0, 0, z0), Z, r=bo, h=z1 - z0) - Cylinder(Pnt(0, 0, z0 - 1), Z, r=a, h=z1 - z0 + 2)

    s1, s2 = ann(0, l1), ann(l1, l1 + l2)
    for s in (s1, s2):
        s.faces.name = "wall"
    s1.faces.Max(Z).name = "iface"
    s2.faces.Min(Z).name = "iface"
    s2.faces.Max(Z).name = "port"
    s1.mat("core")
    s2.mat("line")
    mesh = ng.Mesh(OCCGeometry(Glue([s1, s2])).GenerateMesh(maxh=h))
    mesh.Curve(max(order, 2) + 1)
    prob = fem3d.Problem(mesh, {"core": fem3d.Dielectric.iso(eps1)}, order=order, pec="wall", port=("port", 1.0), threads=THREADS)
    g = (math.sqrt(eps1) - 1) / (math.sqrt(eps1) + 1)
    k_exact = ((2 * m_axial + 1) * math.pi + 1j * math.log(1 / g)) / (2 * math.sqrt(eps1) * l1)
    modes = prob.solve(float(fem3d.f_of_k(k_exact.real)), n=2, use_port=True, track=lambda p, md: -abs(md.k - k_exact), max_passes=8)
    m = min(modes, key=lambda md: abs(md.k - k_exact))
    return dict(f=m.f, f_exact=float(fem3d.f_of_k(k_exact.real)), q=m.q, q_exact=k_exact.real / (2 * k_exact.imag),
                q_energy=prob.port_q(m), elements=int(mesh.ne), ndof=prob.ndof)


# ════════════════════════════════════════════════════════════════════ XF in 3D
def _xf(spec: dict) -> xfgeo.XF:
    over = dict(spec.get("xf", {}))
    xf = xflib.design(B, **over)
    if spec.get("axisymmetric"):
        xf = xflib.axisymmetric(xf)
    if spec.get("loop") is not None:
        xf = xf.but(loop=xflib.loop_of(B, **spec["loop"]))
    return xf


def xf_case(spec: dict) -> dict:
    """One build of XF on one mesh.  spec: xf (overrides of the as-drawn part), axisymmetric,
    loop (None or its settings), mats (arguments of xflib.materials), ms (mesh sizes), order,
    what: evaluate | frequency | modes | qe | loaded | holes."""
    xf = _xf(spec)
    ms = xfgeo.MeshSize(**spec.get("ms", {}))
    order = spec.get("order", ORDER)
    mats = xflib.materials(B, F0, **spec.get("mats", {}))
    what = spec["what"]
    if what in ("qe", "holes", "modes", "frequency"):
        mats = {n: fem3d.Dielectric(d.eps, 0.0) for n, d in mats.items()}
    case = xflib.Case(xf, mats, ms, order, threads=THREADS)
    res: dict = {}
    if what == "evaluate":
        res = xflib.evaluate(case, f_guess=F0, q0=spec.get("q0", "impedance"), rough=spec.get("rough", 1.0))
    elif what == "frequency":
        mode, score, modes = case.working_mode(F0)
        res = dict(f_GHz=mode.f, te_score=score, ndof=case.prob.ndof)
    elif what == "holes":
        mode, score, _ = case.working_mode(F0, tol=1e-13)
        open_ = fem3d.Problem(case.mesh, mats, order=order, pec="wall.*", threads=THREADS)
        m2 = max(open_.solve(F0, n=3, tol=1e-13), key=lambda md: xflib.te_score(open_, md))
        res = dict(f_closed_GHz=mode.f, f_open_GHz=m2.f, relative_difference=abs(mode.f - m2.f) / mode.f, ndof=case.prob.ndof)
    elif what == "modes":
        modes = case.prob.solve(F0, n=spec["n"], tol=1e-9)
        rows = []
        for md in sorted(modes, key=lambda m: m.f):
            en = case.prob.energies(md)
            rows.append(dict(f_GHz=md.f, te_score=xflib.te_score(case.prob, md), azimuthal_order=_azimuthal_order(case, md),
                             share={k: round(v, 4) for k, v in en["share"].items()}, **case.non_te(md)))
        res = dict(modes=rows, ndof=case.prob.ndof)
    elif what == "qe":
        mode, score, _ = case.working_mode(F0, use_port=True, max_passes=spec.get("passes", 1))
        res = dict(f_GHz=mode.f, q_e=mode.q, q_e_energy=case.prob.port_q(mode), te_score=score, ndof=case.prob.ndof)
    elif what == "loaded":
        rs1 = fem3d.surface_resistance(1.0, xflib.SIGMA_CU) * spec.get("rough", 1.0)
        loaded, score, _ = case.working_mode(F0, lossy=True, rs_wall=rs1, use_port=True, max_passes=1)
        free = fem3d.Problem(case.mesh, {n: fem3d.Dielectric(d.eps, 0.0) for n, d in mats.items()}, order=order, pec=case.pec,
                             port=case.prob.port, threads=THREADS)
        ext = max(free.solve(F0, n=3, use_port=True, track=xflib.te_score, max_passes=1), key=lambda md: xflib.te_score(free, md))
        en = case.prob.energies(loaded)
        fl = case.filling(loaded)
        q0 = 1 / (1 / loaded.q - 1 / ext.q)
        inv_d = {n: mats[n].tand * s for n, s in en["share"].items() if n in mats and mats[n].tand > 0}
        res = dict(f_GHz=loaded.f, q_loaded=loaded.q, q_e=ext.q, q0=q0, te_score=score, eta=fl["eta"], q0_eta=q0 * fl["eta"],
                   inv_q_dielectric=inv_d, inv_q_walls=1 / q0 - sum(inv_d.values()), ndof=case.prob.ndof,
                   filling={k: v for k, v in fl.items() if k not in ("points", "h", "dv", "plate", "h2_total")})
    else:
        raise ValueError(what)
    res["mesh"] = {k: v for k, v in case.info.items() if k != "materials"}
    return res


def _azimuthal_order(case, mode) -> int:
    """Dominant azimuthal order of the electric field on a circle inside the ring."""
    n = 32
    phi = 2 * math.pi * np.arange(n) / n
    r = 0.5 * (case.xf.ri + case.xf.ro)
    best = np.zeros(n // 2)
    for z in (0.9, -1.3):
        pts = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.full(n, z)])
        e = case.prob.e_at(mode, pts)
        comps = [e[:, 2], -e[:, 0] * np.sin(phi) + e[:, 1] * np.cos(phi), e[:, 0] * np.cos(phi) + e[:, 1] * np.sin(phi)]
        for cmp_ in comps:
            sp = np.abs(np.fft.fft(cmp_)) ** 2
            best += sp[: n // 2] + np.concatenate([[0.0], sp[:0:-1][: n // 2 - 1]])
    return int(np.argmax(best))


def b1_export(spec: dict) -> dict:
    """The working mode of the as-drawn part sampled over the two diamond plates and on the plane y = 0."""
    xf = _xf(spec)
    mats = {n: fem3d.Dielectric(d.eps, 0.0) for n, d in xflib.materials(B, F0).items()}
    case = xflib.Case(xf, mats, xfgeo.MeshSize(**spec.get("ms", {})), spec.get("order", ORDER), threads=THREADS)
    mode, score, _ = case.working_mode(F0)
    fl = case.filling(mode, n=spec.get("n", 22))
    w = 2 * math.pi * mode.f * 1e9
    norm = math.sqrt(fem3d.MU0 * fem3d.HBAR * w / (2 * fl["h2_total"] * 1e-9))      # tesla per unit of curl E
    sign = 1.0 if fl["h"][:, 2].sum() >= 0 else -1.0
    xs, zs = np.linspace(-xf.b + 0.05, xf.b - 0.05, 121), np.linspace(-xf.H / 2 + 0.05, xf.H / 2 - 0.05, 81)
    X, Zg = np.meshgrid(xs, zs)
    pts = np.column_stack([X.ravel(), np.full(X.size, 1e-3), Zg.ravel()])
    hmap = np.abs(case.prob.h_at(mode, pts)).reshape(len(zs), len(xs), 3) * norm
    emap = np.abs(case.prob.e_at(mode, pts)).reshape(len(zs), len(xs), 3)
    return dict(f_GHz=mode.f, te_score=score, points_mm=fl["points"].round(4).tolist(), plate=fl["plate"].tolist(),
                dv_mm3=fl["dv"], b1_T=(sign * fl["h"] * norm).tolist(), volume_mm3=fl["volume_mm3"], eta=fl["eta"],
                map_x_mm=xs.tolist(), map_z_mm=zs.tolist(), map_b_T=np.linalg.norm(hmap, axis=2).round(15).tolist(),
                map_e=(np.linalg.norm(emap, axis=2) / np.linalg.norm(emap, axis=2).max()).round(4).tolist())


# ════════════════════════════════════════════════════════════════════ axisymmetric studies
def baseline2d(hs: list[float]) -> dict:
    d = axi.design(B)
    plates = xflib.design(B)
    rows = [dict(h=h, **axi.solve(d, h, fill=True, plates=plates)) for h in hs]
    return dict(rows=rows, check=axi.empty_can(B["res_can_inner_diameter_m"] * 500, B["res_can_inner_height_m"] * 1e3, 0.5))


def sensitivities2d(h: float) -> dict:
    """Frequency and Q0 against every axisymmetric dimension and material value (central differences)."""
    d0 = axi.design(B)
    from dataclasses import replace

    base = axi.solve(d0, h)
    f0 = base["f_GHz"]

    def df(dp, dm, step):
        return (axi.solve(dp, h, lossy=False)["f_GHz"] - axi.solve(dm, h, lossy=False)["f_GHz"]) / (2 * step) * 1e3   # MHz per unit

    s = 0.01          # mm
    out = dict(f0_GHz=f0, q0=base["q0"], inv_q=base["inv_q"], h=h, per_mm={}, log={}, q0_rough={}, lapping=[])
    out["per_mm"]["ring_outer_diameter"] = df(replace(d0, ro=d0.ro + s / 2), replace(d0, ro=d0.ro - s / 2), s)
    out["per_mm"]["ring_bore"] = df(replace(d0, ri=d0.ri + s / 2), replace(d0, ri=d0.ri - s / 2), s)
    out["per_mm"]["ring_height"] = df(replace(d0, L=d0.L + s), replace(d0, L=d0.L - s), 2 * s)
    out["per_mm"]["can_diameter"] = df(replace(d0, b=d0.b + s / 2), replace(d0, b=d0.b - s / 2), s)
    out["per_mm"]["can_height"] = df(replace(d0, H=d0.H + s), replace(d0, H=d0.H - s), 2 * s)
    out["per_mm"]["rod_diameter_in_bore"] = df(replace(d0, rod_r=d0.rod_r + s / 2), replace(d0, rod_r=d0.rod_r - s / 2), s)
    out["per_mm"]["rod_diameter_outside"] = df(replace(d0, rod_wide_r=d0.rod_wide_r + s / 2), replace(d0, rod_wide_r=d0.rod_wide_r - s / 2), s)
    out["per_mm"]["rod_step_position"] = df(replace(d0, rod_step=d0.rod_step + 0.05), replace(d0, rod_step=d0.rod_step - 0.05), 0.1)
    out["per_mm"]["diamond_height"] = df(replace(d0, hs=d0.hs + 0.05), replace(d0, hs=d0.hs - 0.05), 0.1)
    e = 0.005
    out["MHz_per_percent_permittivity"] = df(replace(d0, eps_scale=d0.eps_scale * (1 + e)), replace(d0, eps_scale=d0.eps_scale * (1 - e)), 200 * e)
    # logarithmic sensitivities d ln f / d ln x for the temperature coefficient
    t = 2e-3

    def dln(fp, fm):
        return (fp - fm) / (2 * t) / f0

    def f_of(d=d0, **kw):
        return axi.solve(d, h, lossy=False, **kw)["f_GHz"]

    out["log"]["ring_permittivity"] = dln(f_of(replace(d0, eps_scale=d0.eps_scale * (1 + t))), f_of(replace(d0, eps_scale=d0.eps_scale * (1 - t))))
    out["log"]["ring_size"] = dln(f_of(replace(d0, ri=d0.ri * (1 + t), ro=d0.ro * (1 + t), L=d0.L * (1 + t))),
                                  f_of(replace(d0, ri=d0.ri * (1 - t), ro=d0.ro * (1 - t), L=d0.L * (1 - t))))
    out["log"]["can_size"] = dln(f_of(replace(d0, b=d0.b * (1 + t), H=d0.H * (1 + t), ra=d0.ra * (1 + t), ta=d0.ta * (1 + t), rod_depth=d0.rod_depth * (1 + t))),
                                 f_of(replace(d0, b=d0.b * (1 - t), H=d0.H * (1 - t), ra=d0.ra * (1 - t), ta=d0.ta * (1 - t), rod_depth=d0.rod_depth * (1 - t))))
    out["log"]["rod_permittivity"] = dln(f_of(eps={"rod": 1 + t}), f_of(eps={"rod": 1 - t}))
    out["log"]["rod_size"] = dln(f_of(replace(d0, rod_r=d0.rod_r * (1 + t), rod_wide_r=d0.rod_wide_r * (1 + t))),
                                 f_of(replace(d0, rod_r=d0.rod_r * (1 - t), rod_wide_r=d0.rod_wide_r * (1 - t))))
    out["log"]["spacer_permittivity"] = dln(f_of(eps={"spacer": 1 + t}), f_of(eps={"spacer": 1 - t}))
    out["log"]["diamond_permittivity"] = dln(f_of(eps={"sample": 1 + t}), f_of(eps={"sample": 1 - t}))
    for rough in (1.0, 1.2, 1.5):
        out["q0_rough"][str(rough)] = axi.solve(d0, h, rough=rough)["q0"]
    for L in (B["res_ring_height_as_ordered_m"] * 1e3, 4.1, 4.0, 3.9, 3.8):
        out["lapping"].append(dict(height_mm=L, f_GHz=f_of(replace(d0, L=L))))
    # the eccentric can not be modelled here; ring displaced along the axis
    out["ring_0p1_mm_off_centre_axially_MHz"] = (f_of(replace(d0, z_shift=0.1)) - f0) * 1e3
    return out


def yield_monte_carlo(sens: dict, n: int, seed: int, tol: dict, offset_mhz: float = 0.0) -> dict:
    """Rings ordered over height, measured in the can and lapped to 9.800 GHz in steps.

    offset_mhz: where the nominal part with a ring 4.00 mm high sits against the target."""
    rng = np.random.default_rng(seed)
    per = sens["per_mm"]

    def u(t):
        return rng.uniform(-t, t, n)

    lap = sorted(sens["lapping"], key=lambda r: r["height_mm"])
    hh, ff = np.array([r["height_mm"] for r in lap]), np.array([r["f_GHz"] for r in lap]) * 1e3
    f_nom = float(np.interp(4.0, hh, ff))
    eps_resid = u(tol["permittivity_residual_percent"])
    shift = (per["ring_outer_diameter"] * u(tol["ring_outer_diameter_mm"]) + per["ring_bore"] * rng.uniform(0, tol["ring_bore_oversize_mm"], n)
             + per["can_diameter"] * u(tol["can_mm"]) + per["can_height"] * u(tol["can_mm"])
             + per["rod_diameter_in_bore"] * u(tol["rod_mm"]) + per["rod_diameter_outside"] * u(tol["rod_mm"])
             + per["rod_step_position"] * u(tol["rod_step_mm"]) + tol["MHz_per_mm_plate_thickness"] * u(tol["plate_thickness_mm"])
             + sens["MHz_per_percent_permittivity"] * eps_resid)
    h_start = B["res_ring_height_as_ordered_m"] * 1e3 + u(tol["ring_height_as_ordered_mm"])
    f_start = np.interp(h_start, hh, ff) - f_nom + shift + offset_mhz + F0 * 1e3          # MHz, absolute
    target = F0 * 1e3
    step = tol["lapping_step_mm"]
    slope = per["ring_height"]                                              # MHz per mm (negative)
    need = np.maximum(0.0, (target - f_start) / (-slope))                   # mm to remove
    removed = np.floor(need / step + 0.5) * step
    f_end = f_start + removed * (-slope) + u(tol["reassembly_MHz"])
    h_end = h_start - removed
    lim = B["res_frequency_tolerance_Hz"] / 1e6
    ok = np.abs(f_end - target) <= lim
    return dict(n=n, seed=seed, yield_fraction=float(ok.mean()), too_high_before_lapping=float((f_start > target + lim).mean()),
                f_start_MHz_from_target=[float(np.percentile(f_start - target, p)) for p in (0.5, 50, 99.5)],
                final_height_mm=[float(np.percentile(h_end, p)) for p in (0.5, 50, 99.5)],
                residual_MHz=[float(np.percentile(f_end - target, p)) for p in (0.5, 50, 99.5)],
                residual_abs_max_MHz=float(np.abs(f_end - target).max()), shift_rss_like_MHz=float(shift.std()),
                hist=np.histogram(f_end - target, bins=40, range=(-20, 20))[0].tolist())


# ════════════════════════════════════════════════════════════════════ the study
def main() -> None:
    rec = Record("S14", "Maser resonator XF in three dimensions", __file__, quick=QUICK, seed=14, package="vp-resonator")
    import ngsolve
    import skfem

    rec.solver("NGSolve edge elements (fem3d.py), order %d; axisymmetric: resfem on scikit-fem" % ORDER, ngsolve.__version__)
    rec.version("ngsolve", ngsolve.__version__)
    rec.version("skfem", skfem.__version__)
    for name, (value, source) in xflib.MATERIAL_SOURCES.items():
        rec.input(name, value, source)
    rec.input("copper_conductivity_S_per_m", xflib.SIGMA_CU, "bulk copper at 293 K, as in the panel's solver (E, handbook)")
    out: dict = {}
    b_mm, h_mm = B["res_can_inner_diameter_m"] * 500, B["res_can_inner_height_m"] * 1e3

    # ── V: solver checks ────────────────────────────────────────────────────
    log("V  solver checks")
    base2d = stage("baseline2d", baseline2d, hs=[0.3, 0.2] if QUICK else [0.3, 0.2, 0.12, 0.08, 0.06])
    chk = base2d["check"]
    rec.validate("axisymmetric solver: TE011 of the empty can, frequency", chk["f_GHz"], chk["f_exact_GHz"], 1e-5, "closed form")
    rec.validate("axisymmetric solver: TE011 of the empty can, wall Q", chk["q_wall"], chk["q_wall_exact"], 1e-3, "closed form")
    empties = [stage(f"empty_{i}", check_empty, b=b_mm, H=h_mm, h=h, order=ORDER_CHECK) for i, h in enumerate([3.0] if QUICK else [3.0, 2.0, 1.4])]
    e = empties[-1]
    ref = "closed form, empty can %.0f x %.0f mm" % (2 * b_mm, h_mm)
    rec.validate("3D: TM010 frequency", e["tm010"]["f"], e["tm010"]["f_exact"], 1e-3, ref)
    rec.validate("3D: TE111 frequency (the worse of the pair)", max(e["te111"]["f"], key=lambda f: abs(f - e["te111"]["f_exact"])), e["te111"]["f_exact"], 1e-3, ref)
    rec.validate("3D: TE011 frequency (the worst of the three modes at that frequency)", max(e["te011"]["f"], key=lambda f: abs(f - e["te011"]["f_exact"])),
                 e["te011"]["f_exact"], 1e-3, ref)
    rec.validate("3D: wall Q of TM010, impedance eigenvalue", e["tm010"]["q_impedance"], e["tm010"]["q_exact"], 0.02, ref)
    rec.validate("3D: wall Q of TE011, impedance eigenvalue", e["te011"]["q_impedance"], e["te011"]["q_exact"], 0.02, ref)
    rec.validate("3D: wall Q of TE011, field integral over the walls", e["te011"]["q_energy"], e["te011"]["q_exact"], 0.02, ref)
    rec.validate("3D: frequency pull of TM010 by the wall reactance", e["tm010"]["pull"], e["tm010"]["pull_exact"], 0.02, "-1 / (2 Q)")
    rec.validate("3D: mode volume of TE011 on the axis", e["te011"]["vm_axis"], e["te011"]["vm_axis_exact"], 0.01, ref)
    out["check_empty_can"] = empties
    uni = stage("uniaxial", check_uniaxial, b=4.0, H=5.0, h=1.2 if QUICK else 0.8, order=ORDER_CHECK, eps_perp=xflib.MATERIAL_SOURCES["sapphire_eps_perp"][0],
                eps_par=xflib.MATERIAL_SOURCES["sapphire_eps_par"][0], tand=1e-4)
    ref = "closed form, can 8 x 5 mm filled with a uniaxial crystal 9.394 / 11.58"
    for name in ("tm010", "te111", "tm011", "te011"):
        worst = max(uni["f"][name], key=lambda f: abs(f - uni["exact"][name]))
        rec.validate(f"3D: uniaxial filling, {name.upper()} frequency", worst, uni["exact"][name], 1e-3, ref)
    rec.validate("3D: uniaxial lossy filling, Q of TE011 (dielectric and walls)", uni["q_te011"], uni["q_te011_exact"], 0.02, ref)
    out["check_uniaxial"] = uni
    tube = stage("tube", check_tube, b=6.0, H=4.0, r0=B["res_ring_bore_m"] * 500, r1=B["res_ring_outer_diameter_m"] * 500,
                 eps=B["res_ring_permittivity"], h=2.0, hin=1.0 if QUICK else 0.7, order=ORDER_CHECK)
    rec.validate("3D: ring-sized tube of permittivity 24 through a can, TE0 frequency", tube["f"], tube["f_exact"], 1e-3,
                 "exact solution of the layered cylinder (resfem.analytic)")
    out["check_tube"] = tube
    coax = stage("coax", check_coax, a=0.2, bo=0.6, l1=4.19, l2=2.5, eps1=30.0, h=0.5 if QUICK else 0.35, order=1 if QUICK else ORDER_CHECK, m_axial=1)
    rec.validate("3D: matched port, frequency of a radiating coaxial resonator", coax["f"], coax["f_exact"], 2e-3, "transmission-line closed form")
    rec.validate("3D: matched port, external Q of a radiating coaxial resonator", coax["q"], coax["q_exact"], 0.02, "transmission-line closed form")
    out["check_coax"] = coax

    # 3D against the axisymmetric solver, with mesh convergence
    best2d = base2d["rows"][-1]
    conv_specs = [("order 1, size 1.0", dict(order=1, ms=dict(scale=1.0)))]
    if not QUICK:
        conv_specs += [("order 2, size 1.3", dict(order=2, ms=dict(scale=1.3))), ("order 2, size 1.0", dict(order=2, ms=dict(scale=1.0))),
                       ("order 2, size 0.75", dict(order=2, ms=dict(scale=0.75))), ("order 3, size 1.0", dict(order=3, ms=dict(scale=1.0)))]
    conv = []
    for i, (label, kw) in enumerate(conv_specs):
        r = stage(f"conv_{i}", xf_case, spec=dict(axisymmetric=True, what="evaluate", mats=dict(uniaxial=False), **kw))
        conv.append(dict(label=label, **{k: r[k] for k in ("f_GHz", "q0", "q0_energy", "q_dielectric", "q_wall", "eta", "vm_centre_mm3", "ndof", "elements", "seconds")}))
    work = next((c for c in conv if c["label"] == "order 2, size 1.0"), conv[-1])
    ref = "axisymmetric solver, element size %.2f mm" % best2d["h"]
    rec.validate("3D against axisymmetric, body-of-revolution XF: frequency", work["f_GHz"], best2d["f_GHz"], 2e-3, ref)
    rec.validate("3D against axisymmetric: Q0 (impedance eigenvalue)", work["q0"], best2d["q0"], 0.03, ref)
    rec.validate("3D against axisymmetric: dielectric Q (field integrals)", work["q_dielectric"], best2d["q_dielectric"], 0.03, ref)
    rec.validate("3D against axisymmetric: mode volume at the centre", work["vm_centre_mm3"], best2d["vm_centre_mm3"], 0.03, ref)
    out["convergence_3d"] = conv
    out["baseline_axisymmetric"] = base2d["rows"]

    # ── A: baseline ─────────────────────────────────────────────────────────
    log("A  baseline")
    rec.require("REQ-TWN-004", "axisymmetric model with the basis dimensions (outer diameter 6.290 mm): frequency", best2d["f_GHz"] * 1e9, "Hz",
                (B["res_frequency_Hz"] - 1e6, B["res_frequency_Hz"] + 1e6), "within",
                "the panel tuned the outer diameter to 6.2898 mm; the basis rounds it to 6.290, which is -0.3 MHz")
    rec.require("REQ-TWN-004", "axisymmetric model: Q0 with the catalogue ceramic and bulk copper", best2d["q0"], "-",
                (B["res_q0_catalogue_upside"] * 0.99, B["res_q0_catalogue_upside"] * 1.01), "within", "reference 27,900")
    rec.require("REQ-TWN-004", "axisymmetric model: mode volume at the diamond centre", best2d["vm_centre_mm3"] * 1e-9, "m3",
                (B["res_mode_volume_m3"] * 0.99, B["res_mode_volume_m3"] * 1.01), "within")
    rec.require("REQ-TWN-004", "axisymmetric model: single-spin coupling at the centre", best2d["g0_Hz"], "Hz", note="basis %.4f Hz" % B["res_single_spin_coupling_Hz"])

    # ── B: the real part ────────────────────────────────────────────────────
    log("B  the real part")
    bare = dict(spacers=False, rods=None, diamond=None, holes=False)
    steps = [("ring in the closed can", dict(xf=bare)),
             ("+ two tilted diamond plates", dict(xf=dict(bare, diamond="plates"))),
             ("+ stepped uniaxial rods with wedge ends", dict(xf=dict(spacers=False, holes=False))),
             ("+ spacer tubes", dict(xf=dict(holes=False))),
             ("+ counterbores and holes (as drawn, no loop)", dict())]
    if QUICK:
        steps = steps[-1:]
    build = []
    for i, (label, kw) in enumerate(steps):
        r = stage(f"build_{i}" if not QUICK else "build_4", xf_case, spec=dict(what="evaluate", **kw))
        build.append(dict(label=label, **{k: r.get(k) for k in ("f_GHz", "q0", "q0_energy", "q_dielectric", "q_wall", "eta", "q0_eta", "vm_centre_mm3",
                                                                "electric_energy_not_azimuthal", "te_score", "ndof", "elements")}))
    drawn = stage("build_4", xf_case, spec=dict(what="evaluate"))
    out["build_up"] = build
    out["as_drawn_no_loop"] = drawn
    variants = {}
    if not QUICK:
        variants["rods isotropic 9.394"] = stage("var_isorods", xf_case, spec=dict(what="evaluate", mats=dict(uniaxial=False)))
        variants["mount A (strip stack, flat rod ends)"] = stage("var_mount_a", xf_case, spec=dict(what="evaluate", xf=dict(rods="flat", diamond="box")))
        variants["second-source ceramic"] = stage("var_second_source", xf_case, spec=dict(what="evaluate", mats=dict(ring_qf=xflib.MATERIAL_SOURCES["ring_qf_second_source_GHz"][0])))
        variants["surface-resistance factor 1.2"] = stage("var_rough", xf_case, spec=dict(what="evaluate", rough=B_ROUGH))
        variants["ring 0.05 mm off axis"] = stage("var_offaxis", xf_case, spec=dict(what="evaluate", xf=dict(ring_dx=0.05)))
        variants["plates 0.4 mm thick"] = stage("var_thin", xf_case, spec=dict(what="evaluate", xf=dict(plate_t=0.4)))
        variants["plates 0.6 mm thick"] = stage("var_thick", xf_case, spec=dict(what="evaluate", xf=dict(plate_t=0.6)))
    out["variants"] = {k: {kk: v.get(kk) for kk in ("f_GHz", "q0", "q_dielectric", "q_wall", "eta", "q0_eta", "vm_centre_mm3", "filling")} for k, v in variants.items()}
    holes = {} if QUICK else {"as drawn, no loop": stage("holes_noloop", xf_case, spec=dict(what="holes"))}
    out["holes"] = holes

    # ── C: modes ────────────────────────────────────────────────────────────
    log("C  modes")
    modes = stage("modes_noloop", xf_case, spec=dict(what="modes", n=6 if QUICK else 30))
    out["modes_no_loop"] = modes["modes"]

    # ── D: coupling ─────────────────────────────────────────────────────────
    log("D  coupling")
    rc = RC_MODEL
    ref_loopmesh = drawn if QUICK else stage("ref_loopmesh", xf_case, spec=dict(what="frequency", ms=MS_LOOP))
    tips = [0.6] if QUICK else TIPS
    coupling = []

    def qe(tag, **lp):
        gap = lp.get("gap", 0.0) > 0
        r = stage(f"qe_{tag}", xf_case, spec=dict(what="qe", loop={**dict(rc=rc), **lp}, ms=MS_LOOP,
                                                   mats=dict(gap_eps=lp.get("gap_eps", 1.0))))
        row = dict(tag=tag, rc=lp.get("rc", rc), tip=lp["tip"], turn_deg=lp.get("turn_deg", 0.0), gap_eps=lp.get("gap_eps") if gap else None,
                   q_e=r["q_e"], q_e_energy=r["q_e_energy"], f_GHz=r["f_GHz"], pull_MHz=(r["f_GHz"] - ref_loopmesh["f_GHz"]) * 1e3, te_score=r["te_score"])
        coupling.append(row)
        return row

    for t in tips:
        qe(f"plain_tip{t}", tip=t)
    if not QUICK:
        for turn in (30.0, 60.0, 85.0):
            qe(f"plain_tip{TIPS[0]}_turn{turn:.0f}", tip=TIPS[0], turn_deg=turn)
        qe(f"plain_tip{TIPS[-1]}_turn85", tip=TIPS[-1], turn_deg=85.0)
        for t in (TIPS[0], TIPS[-1]):
            qe(f"plain_rc4.5_tip{t}", tip=t, rc=4.5)
        for t in TIPS:
            qe(f"gap_tip{t}", tip=t, gap=GAP_MM, gap_eps=GAP_EPS)
        for fac in (0.7, 1.4):
            qe(f"gap_tip{TIPS[0]}_eps{fac}", tip=TIPS[0], gap=GAP_MM, gap_eps=GAP_EPS * fac)
        loaded = stage("loaded_tip1.0", xf_case, spec=dict(what="loaded", loop=dict(rc=rc, tip=1.0), ms=MS_LOOP))
        loaded_in = stage("loaded_tip0.2", xf_case, spec=dict(what="loaded", loop=dict(rc=rc, tip=TIPS[0]), ms=MS_LOOP))
        out["with_loop"] = {"loop tip 1.0 mm above the ring": loaded, "loop tip %.1f mm above the ring" % TIPS[0]: loaded_in}
        holes["with the loop fully inserted"] = stage("holes_loop", xf_case, spec=dict(what="holes", loop=dict(rc=rc, tip=TIPS[0]), ms=MS_LOOP))
        modes_loop = stage("modes_loop", xf_case, spec=dict(what="modes", n=30, loop=dict(rc=rc, tip=1.0), ms=MS_LOOP))
        out["modes_with_loop"] = modes_loop["modes"]
    out["coupling"] = coupling

    # ── E: sensitivities ────────────────────────────────────────────────────
    log("E  sensitivities")
    sens = stage("sensitivities2d", sensitivities2d, h=0.3 if QUICK else 0.12)
    out["sensitivities"] = sens

    # ── F: field export ─────────────────────────────────────────────────────
    log("F  field export")
    b1 = stage("b1_export", b1_export, spec=dict(n=12 if QUICK else 22))
    report(rec, out, b1)


def report(rec: Record, out: dict, b1: dict) -> None:
    from report import write_report

    write_report(rec, out, b1, dict(B=B, QUICK=QUICK, HERE=HERE, F0=F0, ORDER=ORDER, RC_MODEL=RC_MODEL, TIPS=TIPS, GAP_MM=GAP_MM, GAP_EPS=GAP_EPS,
                                    B_ROUGH=B_ROUGH, yield_monte_carlo=yield_monte_carlo, stage_seconds=stage_seconds, plt=plt, log=log))


if __name__ == "__main__":
    main()
