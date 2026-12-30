"""b04 - temperature of the patient-contact face, of the trip sensor and of the magnet (REQ-SAF-001, -002, REQ-RFC-011, -015, REQ-PLT-009).

Own model: cell-centred finite volumes in (r, z) about the coil axis (bslib.FV2D, validated in b00), tissue with
Pennes perfusion at z > 0, the head at z < 0.  Temperatures in degrees C.

  R  replica of the system memo's geometry (48-cube plate as a disc, housing radius 57 mm, 0.1 mm slotted shield),
     to see whether an independent solver gives its numbers (45.7 C on plastic, 41.7 C at 2 W/m/K, 40.8 C on alumina)
  B  the head of the basis: 64 cubes (disc of 57.5 mm), housing 126 x 118 x 38 mm (disc of 68.8 mm), continuous
     35 um foil; steady states, allowed coil power for 39 / 40 / 41 / 43 C, sensitivities (tissue, room, wire model)
  T  transients: 1 W switched on in a head that sits in equilibrium on skin; cold head put on skin (magnet drift)
  S  where the trip sensor has to sit: sensor reading minus hottest face temperature, steady and transient
  F  faults: RF stuck at 100 W until a trip acts after 0.1 / 0.3 / 1 s; gradient current stuck at 10 A (98 W or 138 W)
  L  Larmor drift from the magnet temperature (-0.12 %/K) against the bandwidth of the fixed-tuned coil
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b04_heat/run.py   (about 2 min, 2 threads)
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t_start = time.time()
mm = 1e-3
T_CORE = 37.0
COIL_R = np.array([9.0, 11.25, 13.5, 15.75, 18.0])          # mm
# conductivity W/m/K and volumetric heat capacity J/m3/K (E unless noted)
PC = dict(k=0.20, cap=1.5e6)
AIR = dict(k=0.026, cap=1.2e3)
CU = dict(k=390.0, cap=3.45e6)
FR4 = dict(k1=10.0, k2=0.35, cap=2.0e6)          # board with copper tracks: in-plane 10, through 0.35
NDFEB = dict(k1=5.9, k2=6.75, cap=3.5e6)         # L, Arnold N52 sheet: 6.2 / 6.7 W/m/K, 460 J/kg/K, 7.6 g/cm3; in-plane lowered by the joints
TRAY = dict(k=0.4, cap=1.9e6)
GLUE = dict(k=0.3, cap=1.8e6)
FORMERS = {"plastic": dict(k=0.20, cap=1.5e6), "cast 1": dict(k=1.0, cap=2.0e6), "cast 2": dict(k=2.0, cap=2.0e6), "cast 3": dict(k=3.0, cap=2.0e6),
           "cast 5": dict(k=5.0, cap=2.0e6), "alumina": dict(k=25.0, cap=3.4e6)}
TISSUE = dict(k=0.5, cap=3.78e6, perf=2700.0)

GEOM = {
    "memo": dict(r_face=57.0, r_mag=49.6, depth=34.2, wall=2.5, r_board=50.0, shield_k1=195.0, shield_k2=390.0, z_fe=(-27.0, -25.4)),
    # 64 cubes: sqrt(101.95^2 / pi) = 57.5; housing sqrt(126 x 118 / pi) = 68.8; board 82 x 106 -> 52.6; continuous 35 um foil in a 0.1 mm cell
    "basis": dict(r_face=68.8, r_mag=57.5, depth=38.0, wall=2.6, r_board=52.6, shield_k1=390.0 * 0.35, shield_k2=390.0, z_fe=(-29.0, -27.4)),
}


class Head:
    def __init__(self, geom="basis", former="cast 2", p_coil=1.0, p_fe=0.6, p_grad=0.1, contact=True, t_amb=25.0, tissue=None, layers=None,
                 wire="square 1.0", p_grad_fault=0.0, front_fill="plastic", bay_k=None, refine=1.0):
        gm = GEOM[geom]
        self.gm, self.contact, self.t_amb = gm, contact, t_amb
        rf, rm, depth, wall = gm["r_face"], gm["r_mag"], gm["depth"], gm["wall"]
        half = 0.5 if wire == "square 1.0" else 0.5 * math.sqrt(math.pi) / 2          # equal-area square of a 1 mm round wire: 0.886 mm
        zc = -1.2                                                                       # wire centre
        rb = [0, 7.5, 19.5, 22.0, 30.0, 37.1, rm, rm + 2.0, gm["r_board"], rf - wall, rf, 120.0] + [r + s * half for r in COIL_R for s in (-1, 1)]
        zb = [-depth, -depth + wall, gm["z_fe"][0], gm["z_fe"][1], -21.7, -19.7, -7.0, -6.8, -5.8, -5.7, -2.2, zc - half, zc + half, -0.7, 0.0,
              2.0, 3.0, 7.0, 12.0, 30.0, 80.0]
        hr = lambda r: 0.5 if r < 7.5 else (0.125 if r < 19.5 else (0.25 if r < 22 else (1.0 if r < rf else 4.0)))

        def hz(z):
            if z > 0:
                return 0.125 if z < 3 else (0.5 if z < 12 else (2.0 if z < 30 else 5.0))
            if z > -2.2:
                return 0.1
            if z > -5.7:
                return 0.25
            if z > -7.0:
                return 0.25 if z < -5.8 else 0.1
            return 1.0 if z > -19.7 else 1.3

        g = b.FV2D(b.lines(rb, lambda r: hr(r) / refine) * mm, b.lines(zb, lambda z: hz(z) / refine) * mm, axisym=True)
        self.g = g
        R, Z = g.c1[:, None] / mm, g.c2[None, :] / mm
        R, Z = np.broadcast_to(R, g.k1.shape), np.broadcast_to(Z, g.k1.shape)
        self.R, self.Z = R, Z
        inside = (Z < 0) & (R < rf)
        tis = Z > 0
        tp = dict(TISSUE)
        if tissue:
            tp.update(tissue)
        if contact:
            g.paint(tis, name="tissue", k=tp["k"], cap=tp["cap"], perf=tp["perf"])
            if layers:          # list of (depth to, k, perf)
                z0 = 0.0
                for z1, k_, perf_ in layers:
                    g.paint(tis & (Z > z0) & (Z < z1), k=k_, perf=perf_)
                    z0 = z1
        g.perf_u = T_CORE
        air = dict(AIR)
        if bay_k:
            air["k"] = bay_k
        g.paint(inside, name="bay air", **air)
        g.paint(inside & (Z < -depth + wall), name="housing", **PC)
        g.paint(inside & (R > rf - wall), name="housing", **PC)
        front = inside & (R < rf - wall) & (Z > -5.7) & (Z < -0.7)
        g.paint(front, name="front", **(PC if front_fill == "plastic" else air))
        if front_fill == "plastic to 40 mm":          # solid only out to 40 mm radius, air beyond
            g.paint(front & (R < 40.0), **PC)
        g.paint(front & (R < 22.0), name="former", **FORMERS[former])
        g.paint(inside & (Z > -0.7), name="cover", **PC)
        g.paint(inside & (R < rm + 2.0) & (Z > -21.7) & (Z < -5.8), name="tray", **TRAY)
        g.paint(inside & (R < rm) & (Z > -19.7) & (Z < -7.0), name="magnet", **NDFEB)
        g.paint(inside & (R < rm) & (Z > -7.0) & (Z < -6.8), name="glue", **GLUE)
        board = inside & (R < gm["r_board"]) & (Z > -6.8) & (Z < -5.8)
        g.paint(board, name="gradient board", **FR4)
        g.paint(board, power=p_grad)
        if p_grad_fault:
            g.src[board & (R < 37.1)] += p_grad_fault / g.vol[board & (R < 37.1)].sum()
        g.paint(inside & (R < gm["r_board"]) & (Z > -5.8) & (Z < -5.7), name="shield", k1=gm["shield_k1"], k2=gm["shield_k2"], cap=CU["cap"])
        fe = inside & (R < 30.0) & (Z > gm["z_fe"][0]) & (Z < gm["z_fe"][1])
        g.paint(fe, name="front-end board", **FR4)
        g.paint(fe, power=p_fe)
        rsum = COIL_R.sum()
        self.coil = np.zeros_like(inside)
        for rc in COIL_R:
            turn = inside & (np.abs(R - rc) < half) & (np.abs(Z - zc) < half)
            g.paint(turn, name="coil", **CU)
            g.paint(turn, power=p_coil * rc / rsum)
            self.coil |= turn
        g.assemble()
        self.j0 = int(np.nonzero(g.c2 < 0)[0][-1])          # last head row; the skin plane is its upper face
        under = g.c1 / mm < rf
        self.under = under
        row0 = np.zeros_like(inside)
        row0[:, 0] = True
        g.robin(row0 & inside, "2-", 9.0, t_amb, "housing")
        i_side = int(np.nonzero(under)[0][-1])
        col = np.zeros_like(inside)
        col[i_side, :] = True
        g.robin(col & inside, "1+", 9.0, t_amb, "housing")
        if contact:
            skin = np.zeros_like(inside)
            skin[~under, self.j0 + 1] = True
            g.robin(skin, "2-", 8.0, t_amb, "free skin")
            bot = np.zeros_like(inside)
            bot[:, -1] = True
            g.robin(bot, "2+", None, T_CORE, "core")
        else:
            face = np.zeros_like(inside)
            face[under, self.j0] = True
            g.robin(face, "2+", 9.0, t_amb, "face")
        self.magnet = g.name == "magnet"
        self.board = g.name == "gradient board"

    def face(self, u):
        """Temperature of the patient-contact plane under the head, per radial cell."""
        g = self.g
        if self.contact:
            return g.interface_values(u, self.j0)[self.under]
        ga = 2 * g.k2[:, self.j0] / g.d2[self.j0]
        return ((ga * u[:, self.j0] + 9.0 * self.t_amb) / (ga + 9.0))[self.under]

    def probe(self, u, r_mm, z_mm):
        i = int(np.argmin(np.abs(self.g.c1 / mm - r_mm)))
        j = int(np.argmin(np.abs(self.g.c2 / mm - z_mm)))
        return float(u[i, j])

    def summary(self, u):
        f = self.face(u)
        g = self.g
        return {"face_max_C": float(f.max()), "face_max_at_r_mm": float(g.c1[self.under][int(np.argmax(f))] / mm),
                "coil_C": g.mean(u, self.coil), "magnet_mean_C": g.mean(u, self.magnet), "board_max_C": float(u[self.board].max()),
                "magnet_face_max_C": float(u[self.magnet & (self.Z > -8.0)].max())}


SENSORS = {"back of the former, on the axis": (0.0, -5.5), "back of the former, under the winding": (13.5, -5.5),
           "in the former 1 mm behind the winding": (13.5, -2.7), "between two turns, wire plane": (12.4, -1.2),
           "front of the former, on the axis": (0.0, -0.9)}
res = {"script": "studies/design_basis/_verify_basis_safety/b04_heat/run.py",
       "model": "axisymmetric finite volumes; tissue k 0.5 W/m/K, perfusion 2,700 W/m3/K to 37 C; free skin 8 W/m2/K and housing 9 W/m2/K to the room; "
                "coil power shared by turn length; 0.6 W in the front-end board and 0.1 W in the gradient board unless stated"}

# ------------------------------------------------------------------ R replica of the system memo's cases
R_ = {}
memo = {"idle on skin": (dict(p_coil=0, p_fe=0, p_grad=0), 35.6), "electronics only": (dict(p_coil=0), 36.7), "coil 0.25 W, plastic": (dict(p_coil=0.25, former="plastic"), 39.0),
        "coil 1 W, plastic": (dict(former="plastic"), 45.7), "coil 1 W, cast 1": (dict(former="cast 1"), 42.4), "coil 1 W, cast 2": (dict(former="cast 2"), 41.7),
        "coil 1 W, cast 3": (dict(former="cast 3"), 41.4), "coil 1 W, cast 5": (dict(former="cast 5"), 41.2), "coil 1 W, alumina": (dict(former="alumina"), 40.8),
        "coil 1 W, plastic, poorly perfused (k 0.3, 1,000 W/m3/K)": (dict(former="plastic", tissue=dict(k=0.3, perf=1000.0)), 49.5),
        "coil 1 W, plastic, room 30 C": (dict(former="plastic", t_amb=30.0), 46.3),
        "free air, coil 1 W, plastic": (dict(former="plastic", contact=False), 49.3), "free air, coil 1 W, alumina": (dict(former="alumina", contact=False), 37.9)}
for label, (kw, ref) in memo.items():
    kw = dict(kw)
    if label in ("idle on skin", "electronics only", "coil 0.25 W, plastic"):
        kw.setdefault("former", "plastic")
    h = Head(geom="memo", **kw)
    s = h.summary(h.g.steady())
    R_[label] = {"face_max_C": s["face_max_C"], "memo_C": ref, "difference_K": s["face_max_C"] - ref, "magnet_mean_C": s["magnet_mean_C"]}
    print(f"R {label:58s} {s['face_max_C']:6.2f} C (memo {ref}) magnet {s['magnet_mean_C']:.1f}", flush=True)
res["R_replica_of_the_memo_geometry"] = R_
res["cells"] = int(h.g.n1 * h.g.n2)
# grid check: every spacing halved
gc = {}
for geom, former in (("memo", "plastic"), ("basis", "cast 2")):
    h1, h2 = Head(geom=geom, former=former), Head(geom=geom, former=former, refine=2.0)
    f1_, f2_ = h1.summary(h1.g.steady())["face_max_C"], h2.summary(h2.g.steady())["face_max_C"]
    gc[f"{geom}, {former}, coil 1 W"] = {"face_max_C": f1_, "face_max_C_spacing_halved": f2_, "cells": [int(h1.g.n1 * h1.g.n2), int(h2.g.n1 * h2.g.n2)]}
    print(f"R grid check {geom} {former}: {f1_:.3f} -> {f2_:.3f} C with every spacing halved", flush=True)
res["R_grid_check"] = gc


def allowed_power(geom="basis", limits=(39.0, 40.0, 41.0, 43.0), **kw):
    """Coil power at which the hottest face point reaches each limit (electronics on); linear in the coil power."""
    h0 = Head(geom=geom, p_coil=0.0, **kw)
    h1 = Head(geom=geom, p_coil=1.0, **kw)
    f0, f1 = h0.face(h0.g.steady()), h1.face(h1.g.steady())
    du = f1 - f0
    return {f"{lim:.0f} C": float(np.min((lim - f0)[du > 1e-9] / du[du > 1e-9])) for lim in limits}, float(f0.max()), float(f1.max())


# ------------------------------------------------------------------ B the head of the basis
B_ = {"steady_face_C_at_1W": {}, "allowed_coil_power_W": {}}
for former in ("plastic", "cast 1", "cast 2", "cast 3", "cast 5", "alumina"):
    for geom in ("memo", "basis"):
        ap, f0, f1 = allowed_power(geom=geom, former=former)
        B_["steady_face_C_at_1W"][f"{geom}, {former}"] = f1
        B_["allowed_coil_power_W"][f"{geom}, {former}"] = ap
        print(f"B {geom:6s} {former:8s} face at 0 W {f0:5.2f}, at 1 W {f1:5.2f} C; allowed {({k: round(v, 2) for k, v in ap.items()})}", flush=True)
B_["face_at_the_protocol_powers_cast_2_C"] = {}
for p in (0.05, 0.15, 0.42, 0.70, 0.75, 1.0):
    h = Head(former="cast 2", p_coil=p)
    B_["face_at_the_protocol_powers_cast_2_C"][f"{p} W"] = h.summary(h.g.steady())["face_max_C"]
sens = {
    "baseline (uniform muscle-like tissue, room 25 C)": {},
    "poorly perfused tissue, k 0.3, 1,000 W/m3/K": dict(tissue=dict(k=0.3, perf=1000.0)),
    "skin 2 mm, fat 5 mm, muscle": dict(layers=[(2.0, 0.37, 7400.0), (7.0, 0.21, 1900.0), (80.0, 0.49, 2550.0)]),
    "skin 2 mm, fat 15 mm, muscle": dict(layers=[(2.0, 0.37, 7400.0), (17.0, 0.21, 1900.0), (80.0, 0.49, 2550.0)]),
    "bone 5 mm under 3 mm of skin (shin, forehead)": dict(layers=[(3.0, 0.37, 7400.0), (8.0, 0.32, 600.0), (80.0, 0.49, 2550.0)]),
    "room 30 C": dict(t_amb=30.0),
    "room 20 C": dict(t_amb=20.0),
    "wire as an equal-area square (0.886 mm), 57 um of former in front of it": dict(wire="equal area"),
    "front of the head outside the former is air, not solid plastic": dict(front_fill="air"),
    "front solid out to 40 mm radius only (13 g instead of 50 g)": dict(front_fill="plastic to 40 mm"),
    "hollow front, skin 2 mm and fat 15 mm, room 30 C (adverse but plausible together)": dict(
        front_fill="air", t_amb=30.0, layers=[(2.0, 0.37, 7400.0), (17.0, 0.21, 1900.0), (80.0, 0.49, 2550.0)]),
    "solid front, radiation in the bay, room 20 C (favourable together)": dict(bay_k=0.09, t_amb=20.0),
    "air bay with radiation (effective 0.09 W/m/K)": dict(bay_k=0.09),
    "front-end board 1.4 W instead of 0.6 W (head total 2.5 W at 1 W of coil power, the maximum of REQ-SYS-003)": dict(p_fe=1.4),
}
B_["sensitivity_cast_2"] = {}
for label, kw in sens.items():
    ap, f0, f1 = allowed_power(former="cast 2", **kw)
    B_["sensitivity_cast_2"][label] = {"face_at_0_W_C": f0, "face_at_1_W_C": f1, "allowed_coil_power_W": ap}
    print(f"B cast 2, {label:106s} {f0:5.2f} / {f1:5.2f} C; allowed {({k: round(v, 2) for k, v in ap.items()})}", flush=True)
ap, f0, f1 = allowed_power(former="alumina", layers=[(2.0, 0.37, 7400.0), (17.0, 0.21, 1900.0), (80.0, 0.49, 2550.0)])
B_["sensitivity_alumina_skin_fat_15"] = {"face_at_0_W_C": f0, "face_at_1_W_C": f1, "allowed_coil_power_W": ap}
B_["tissue_values"] = ("layers: conductivity and perfusion of skin 0.37 / 7,400, fat 0.21 / 1,900, muscle 0.49 / 2,550, cortical bone 0.32 / 600 (W/m/K, W/m3/K); "
                       "E: values of a tissue database as I remember them; its pages were opened but the tables are script-rendered: UNVERIFIED")
res["B_basis_head"] = B_

# ------------------------------------------------------------------ T transients
LAD = b.time_ladder(7200.0, 0.5, per_level=24)
LAD2 = b.time_ladder(7200.0, 0.25, per_level=48)


def march(h_on, u0, times):
    hist = h_on.g.transient(u0, times)
    face = np.array([h_on.face(u).max() for u in hist])
    mag = np.array([h_on.g.mean(u, h_on.magnet) for u in hist])
    return hist, face, mag


def crossing(times, y, level):
    k = np.nonzero(y >= level)[0]
    if k.size == 0 or k[0] == 0:
        return None
    i = k[0]
    return float(times[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (times[i] - times[i - 1]))


T_ = {}
for geom, former in (("memo", "plastic"), ("memo", "cast 2"), ("memo", "alumina"), ("basis", "plastic"), ("basis", "cast 2"), ("basis", "alumina")):
    h_idle = Head(geom=geom, former=former, p_coil=0, p_fe=0, p_grad=0)
    u0 = h_idle.g.steady()
    h_on = Head(geom=geom, former=former)
    out = {}
    for name, lad in (("ladder", LAD), ("ladder_halved", LAD2)):
        _, face, mag = march(h_on, u0, lad)
        out[name] = {"t41_s": crossing(lad, face, 41.0), "t43_s": crossing(lad, face, 43.0),
                     "face_C": {f"{int(t)} s": float(np.interp(t, lad, face)) for t in (60, 600, 1800, 3600, 7200)},
                     "magnet_rise_K": {f"{int(t)} s": float(np.interp(t, lad, mag) - mag[0]) for t in (600, 1800, 7200)}}
    T_[f"{geom}, {former}"] = out
    print(f"T {geom:6s} {former:8s} 41 C after {out['ladder_halved']['t41_s']} s (coarser steps {out['ladder']['t41_s']}), 43 C after {out['ladder_halved']['t43_s']} s; "
          f"face {({k: round(v, 2) for k, v in out['ladder_halved']['face_C'].items()})}; magnet {({k: round(v, 2) for k, v in out['ladder_halved']['magnet_rise_K'].items()})}", flush=True)
res["T_one_watt_switched_on"] = T_
# cold head (25 C) put on skin: (a) tissue as under a head in equilibrium (the memo's start), (b) tissue as under bare skin
cold = {}
for geom, former in (("memo", "plastic"), ("memo", "cast 2"), ("basis", "cast 2"), ("basis", "alumina")):
    h_idle = Head(geom=geom, former=former, p_coil=0, p_fe=0, p_grad=0)
    u_eq = h_idle.g.steady()
    g = h_idle.g
    head_cells = (h_idle.Z < 0) & (g.k1 > 0)
    for start in ("tissue as under a seated head", "tissue as under bare skin"):
        u0 = u_eq.copy()
        if start == "tissue as under bare skin":
            # one-dimensional bare-skin profile: perfused half space with a film coefficient of 8 W/m2/K to the room
            mroot = math.sqrt(TISSUE["perf"] / TISSUE["k"])
            ts = (TISSUE["k"] * mroot * T_CORE + 8.0 * 25.0) / (TISSUE["k"] * mroot + 8.0)
            zz = np.broadcast_to(g.c2[None, :], u0.shape)
            u0 = np.where(h_idle.Z > 0, T_CORE - (T_CORE - ts) * np.exp(-mroot * zz), u0)
        u0[head_cells] = 25.0
        hist, face, mag = march(h_idle, u0, LAD2)
        rate = np.diff(mag) / np.diff(LAD2) * 60.0
        cold[f"{geom}, {former}, {start}"] = {"magnet_C": {f"{int(t / 60)} min": float(np.interp(t, LAD2, mag)) for t in (0, 120, 600, 1800, 3600, 7200)},
                                    "magnet_equilibrium_C": g.mean(u_eq, h_idle.magnet), "largest_rate_K_per_min": float(rate.max()),
                                    "rate_K_per_min": {f"{int(t / 60)} min": float(np.interp(t, 0.5 * (LAD2[1:] + LAD2[:-1]), rate)) for t in (120, 600, 1800, 3600)}}
        print("T cold head,", geom, former, start, {k: round(v, 2) for k, v in cold[f"{geom}, {former}, {start}"]["magnet_C"].items()},
              "largest rate %.3f K/min" % rate.max(), flush=True)
res["T_cold_head_on_skin"] = cold

# ------------------------------------------------------------------ S where the trip sensor has to sit
S_ = {}
for former in ("cast 2", "alumina", "plastic"):
    ap, _, _ = allowed_power(former=former, limits=(41.0,))
    p41 = ap["41 C"]
    h = Head(former=former, p_coil=p41)
    u = h.g.steady()
    row = {"coil_power_for_a_41_C_face_W": p41, "steady_reading_minus_41_C_K": {k: h.probe(u, *rz) - 41.0 for k, rz in SENSORS.items()},
           "coil_C": h.g.mean(u, h.coil)}
    # transient at 1.0 W from the idle equilibrium: reading at the moment the face reaches 41 C
    h_idle = Head(former=former, p_coil=0, p_fe=0, p_grad=0)
    h_on = Head(former=former)
    hist, face, _ = march(h_on, h_idle.g.steady(), LAD2)
    t41 = crossing(LAD2, face, 41.0)
    if t41 is not None:
        row["at_1W_face_reaches_41_C_after_s"] = t41
        row["reading_minus_41_C_when_the_face_reaches_41_C_at_1W_K"] = {
            k: float(np.interp(t41, LAD2, [h_on.probe(u_, *rz) for u_ in hist])) - 41.0 for k, rz in SENSORS.items()}
    S_[former] = row
    print("S", former, "p41 %.2f W" % p41, {k: round(v, 2) for k, v in row["steady_reading_minus_41_C_K"].items()},
          {k: round(v, 2) for k, v in row.get("reading_minus_41_C_when_the_face_reaches_41_C_at_1W_K", {}).items()}, flush=True)
res["S_trip_sensor_position"] = S_

# ------------------------------------------------------------------ F faults
F_ = {"rf_stuck_at_100_W": {}, "gradient_stuck_at_10_A": {}}
after = np.concatenate([[0.0], np.cumsum(np.concatenate([np.full(40, 0.05), np.full(40, 0.25), np.full(40, 1.0), np.full(40, 5.0), np.full(30, 20.0)]))])
for former in ("cast 2", "alumina", "plastic"):
    for start_p in (0.0, 0.70):
        h_start = Head(former=former, p_coil=start_p)
        u_start = h_start.g.steady()
        f_start = float(h_start.face(u_start).max())
        for t_trip in (0.1, 0.3, 1.0):
            h_fault = Head(former=former, p_coil=100.0)
            n = max(10, int(round(t_trip / 0.01)))
            hist1 = h_fault.g.transient(u_start, np.linspace(0.0, t_trip, n + 1))
            h_off = Head(former=former, p_coil=0.0)
            hist2 = h_off.g.transient(hist1[-1], after)
            face = np.array([h_off.face(u).max() for u in hist2])
            tt = t_trip + after
            above = lambda lev: float(np.sum(np.diff(tt)[(0.5 * (face[1:] + face[:-1])) > lev]))
            F_["rf_stuck_at_100_W"][f"{former}, from {start_p} W, trip after {t_trip} s"] = {
                "energy_J": 100.0 * t_trip, "face_before_C": f_start, "wire_at_the_trip_C": h_fault.g.mean(hist1[-1], h_fault.coil),
                "face_peak_C": float(face.max()), "time_of_the_peak_after_the_trip_s": float(after[int(np.argmax(face))]),
                "seconds_above_41_C": above(41.0), "seconds_above_43_C": above(43.0)}
            r = F_["rf_stuck_at_100_W"][f"{former}, from {start_p} W, trip after {t_trip} s"]
            print(f"F RF 100 W, {former}, from {start_p} W, {t_trip} s: wire {r['wire_at_the_trip_C']:.0f} C, face {f_start:.1f} -> {r['face_peak_C']:.1f} C "
                  f"after {r['time_of_the_peak_after_the_trip_s']:.1f} s; above 41 C {r['seconds_above_41_C']:.0f} s, above 43 C {r['seconds_above_43_C']:.0f} s", flush=True)
# energy of a stuck transmitter that keeps the face at or below 43 C, cast former, starting at the 20 mm protocol power
h_start = Head(former="cast 2", p_coil=0.70)
u_start = h_start.g.steady()


def peak_for(energy, power=100.0):
    t_trip = energy / power
    n = max(10, int(round(t_trip / 0.01)))
    hist1 = Head(former="cast 2", p_coil=power).g.transient(u_start, np.linspace(0.0, t_trip, n + 1))
    h_off = Head(former="cast 2", p_coil=0.0)
    return max(float(h_off.face(u).max()) for u in h_off.g.transient(hist1[-1], after[:121]))


lo, hi = 1.0, 100.0
for _ in range(9):
    mid = 0.5 * (lo + hi)
    if peak_for(mid) > 43.0:
        hi = mid
    else:
        lo = mid
F_["rf_stuck_at_100_W"]["energy_that_keeps_the_face_at_43_C_cast_2_from_0p70_W_J"] = 0.5 * (lo + hi)
print("F RF: energy for a 43 C peak, cast former, from 0.70 W: %.0f J" % (0.5 * (lo + hi)), flush=True)

tg = np.concatenate([[0.0], np.cumsum(np.concatenate([np.full(40, 0.25), np.full(50, 1.0), np.full(48, 5.0)]))])          # to 300 s
for label, p in (("Gx, 10 A in 0.98 ohm", 98.0), ("Gy, 10 A in 1.38 ohm", 138.0), ("Gx at the operating 8 A", 62.7)):
    h_start = Head(former="cast 2", p_coil=0.70)
    u_start = h_start.g.steady()
    h_f = Head(former="cast 2", p_coil=0.70, p_grad_fault=p)
    hist = h_f.g.transient(u_start, tg)
    face = np.array([h_f.face(u).max() for u in hist])
    board = np.array([u[h_f.board].max() for u in hist])
    magf = np.array([u[h_f.magnet & (h_f.Z > -8.0)].max() for u in hist])
    row = {"power_W": p, "face_before_C": float(face[0]), "face_reaches_41_C_after_s": crossing(tg, face, 41.0), "face_reaches_43_C_after_s": crossing(tg, face, 43.0),
           "board_reaches_100_C_after_s": crossing(tg, board, 100.0), "board_reaches_130_C_after_s": crossing(tg, board, 130.0),
           "magnet_face_reaches_80_C_after_s": crossing(tg, magf, 80.0), "sensors": {}}
    for sname, rz in SENSORS.items():
        s = np.array([h_f.probe(u, *rz) for u in hist])
        t_trip = crossing(tg, s, 41.0)
        entry = {"reads_41_C_after_s": t_trip}
        if t_trip is not None:
            k = int(np.searchsorted(tg, t_trip))
            h_off = Head(former="cast 2", p_coil=0.0, p_grad=0.0)
            hist2 = h_off.g.transient(hist[k], after)
            f2 = np.array([h_off.face(u).max() for u in hist2])
            entry.update({"board_then_C": float(np.interp(t_trip, tg, board)), "magnet_face_then_C": float(np.interp(t_trip, tg, magf)),
                          "face_then_C": float(np.interp(t_trip, tg, face)), "face_peak_after_the_trip_C": float(f2.max()),
                          "energy_put_in_J": p * t_trip})
        row["sensors"][sname] = entry
    F_["gradient_stuck_at_10_A"][label] = row
    print("F gradient", label, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if k != "sensors"}, flush=True)
    for sname, e in row["sensors"].items():
        print("     sensor", sname, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in e.items()}, flush=True)
F_["gradient_stuck_at_10_A"]["note"] = ("power spread evenly over the board inside 37 mm radius; the tracks themselves are hotter: 0.6 x 0.07 mm of copper at 10 A "
                                        "dissipates 41 W per metre (see b06)")
res["F_faults"] = F_

# ------------------------------------------------------------------ L Larmor drift
f0 = np.array([2.9365, 2.6965, 2.4413, 2.1860]) * 1e6
grad = np.array([1.0613, 1.1770, 1.2091, 1.1809])
b0 = f0 / b.GAMMA_BAR
q = np.array([83.7, 80.1, 76.0, 71.6])
tc = -0.0012
bw_half = f0 / (2 * q)
drift_hz_per_k = tc * f0
rate = cold["basis, cast 2, tissue as under bare skin"]["largest_rate_K_per_min"]
warm30 = cold["basis, cast 2, tissue as under bare skin"]["magnet_C"]["30 min"] - 25.0
rf30 = T_["basis, cast 2"]["ladder_halved"]["magnet_rise_K"]["1800 s"]
L_ = {"larmor_drift_Hz_per_K": drift_hz_per_k.tolist(), "depth_shift_mm_per_K_at_fixed_frequency": (-tc * b0 / grad * 1e3).tolist(),
      "largest_warm_up_rate_K_per_min": rate, "largest_drift_Hz_per_min": (drift_hz_per_k * rate).tolist(),
      "coil_half_bandwidth_Hz": bw_half.tolist(), "kelvin_to_move_the_line_by_half_a_coil_bandwidth": (bw_half / np.abs(drift_hz_per_k)).tolist(),
      "magnet_rise_in_the_first_30_min_K": {"body heat": warm30, "1 W of coil power": rf30},
      "larmor_shift_after_30_min_Hz": (drift_hz_per_k * (warm30 + rf30)).tolist(),
      "detuning_x_after_30_min_if_the_frequency_follows_the_magnet": (2 * q * np.abs(drift_hz_per_k) * (warm30 + rf30) / f0).tolist(),
      "depth_shift_after_30_min_if_the_frequency_stays_on_the_tank_mm": (-tc * b0 / grad * 1e3 * (warm30 + rf30)).tolist(),
      "table_interval_of_REQ_PLT_009": {"0.5 K in Hz": (np.abs(drift_hz_per_k) * 0.5).tolist(), "0.5 K in mm": (-tc * b0 / grad * 1e3 * 0.5).tolist()},
      "range_of_T_V12_20_to_35_C_in_Hz": (np.abs(drift_hz_per_k) * 15.0).tolist(),
      "basis": {"rate_K_per_min": 0.24, "temperature_coefficient_per_K": -0.0012, "depth_mm_per_K_at_10_mm": 0.065}}
x = np.array(L_["detuning_x_after_30_min_if_the_frequency_follows_the_magnet"])
L_["after_30_min_untuned"] = {"transmit_amplitude_at_fixed_drive (loaded Q/2)": (1 / np.sqrt(1 + (x / 2) ** 2)).tolist(),
                              "receive_SNR_factor_75_K_preamplifier (noise 1 + x^2/2)": np.sqrt(375.0 / (300.0 + 75.0 * (1 + x**2 / 2))).tolist(),
                              "signal_phase_shift_deg": np.degrees(np.arctan(x)).tolist()}
res["L_larmor_drift"] = L_
print("L drift Hz/K", np.round(drift_hz_per_k), "mm/K", np.round(-tc * b0 / grad * 1e3, 4), "half bandwidth Hz", np.round(bw_half), "K per half bandwidth", np.round(bw_half / np.abs(drift_hz_per_k), 2))
print("L after 30 min: rise %.2f + %.2f K, x %s" % (warm30, rf30, np.round(x, 2)))

res["runtime_s"] = time.time() - t_start
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
