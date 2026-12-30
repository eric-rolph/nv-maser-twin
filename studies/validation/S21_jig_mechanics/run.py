"""S21: the jig of magnet XA under load.

    python studies/validation/S21_jig_mechanics/run.py            full study (about three minutes on two threads)
    python studies/validation/S21_jig_mechanics/run.py --quick    coarse mesh, fewer draws, under a minute

Model: (1) the force table of the nominal magnet from surface charges; (2) the jig cross-section as an
aluminium ring with the 30 bars of a half-stack as bonded inclusions, plane strain, under the in-plane force
and the torque on every bar; (3) the axial hold of the bars, by a bond or by a cover plate; (4) the joint of
the two half-stacks as springs: three gap-stop pads, three clamp screws, two guide pins, through a 10 K
temperature cycle with scatter of preload and stiffness, settling of the screws and creep of the bond.
The basis fixes the loads and the principle (aluminium, guide pins, metal-to-metal gap stop); the dimensions
of the reference jig below are this study's assumptions and are recorded as inputs.
Nothing here has been built or measured.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "S15_magnet_xa"))
import jiglib as jl  # noqa: E402
import xalib as xa  # noqa: E402
from vp import Record, basis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
T0 = time.time()
SEED = 21
b = basis()
rec = Record("S21", "Magnet jig under load", __file__, quick=args.quick, seed=SEED)


def log(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


# ------------------------------------------------------------------ inputs the basis does not hold
MAT = dict(
    aluminium=dict(E=68.9e9, nu=0.33, alpha=23.6e-6, yield_Pa=276e6, shear_ultimate_Pa=207e6, bearing_yield_Pa=386e6, dE_dT_rel=-4.8e-4),
    sm2co17=dict(E=150e9, nu=0.27, alpha_across=13e-6, flexural_Pa=120e6),
    titanium_gr5=dict(E=114e9, alpha=8.6e-6, yield_Pa=830e6),
    brass=dict(E=100e9, alpha=19e-6, yield_Pa=250e6),
    epoxy=dict(E=3.0e9, G=1.1e9, creep_factor=3.0),
    peek=dict(E=3.6e9, creep_factor=2.0),
)
JIG = dict(
    bore_radius=12.75e-3, outer_radius=38.0e-3,                   # ring that holds the bars of one half-stack
    slit_width=0.4e-3,                                            # one cut from bore to rim through the pockets at azimuth 0
    pad_circle_radius=41.0e-3, pads=3, pad_area=62.6e-6,          # raised lands around the screws: 10 mm outside, 4.5 mm hole
    lug_thickness=8.0e-3, contact_stiffness_Pa_per_m=2.0e12,      # stiffness of a machined metal contact per area
    screw_stress_area=8.78e-6, screw_pitch_diameter=3.545e-3, thread_engagement=6.0e-3, screw_grip=16.0e-3,   # M4
    preload_N=300.0, preload_scatter=0.25, spring_washer_stiffness_N_per_m=1.5e6,
    settling_m=6.0e-6, settling_after_retightening_m=1.0e-6,
    pin_diameter=4.0e-3, pins=2, pin_clearance_max=24e-6, pin_position_tolerance=10e-6, pad_coplanarity=15e-6,
    friction=0.2, handling_acceleration_g=3.0, jig_half_mass_kg=0.15,
    cover_plate_thickness=4.0e-3, cover_screw_circle=36.0e-3, bond_thickness=50e-6,
    load_eccentricity_sigma=0.5e-3, temperature_lag_between_halves_K=1.0,
)
SAFETY_MIN = 2.0
CYCLE_K = 10.0
BAR_POSITION_TOLERANCE = 0.05e-3
if "mag_remanence_range_T" in b:
    BR_HIGH = b["mag_remanence_range_T"][1]
else:                                              # the first issue had the band in the text of the requirement only
    _m = re.search(r"Br [\d.]+ to ([\d.]+) T", str(b["requirements"]["REQ-MAG-002"]["value"]))
    if not _m:
        raise SystemExit("design basis: neither the key mag_remanence_range_T nor the remanence band in the text of REQ-MAG-002 was found")
    BR_HIGH = float(_m.group(1))
rec.input("materials", MAT, "handbook values for 6061-T6, titanium grade 5, half-hard brass, structural epoxy and PEEK (not opened here: UNVERIFIED); "
          "Sm2Co17 expansion across the easy axis and flexural strength as read by _verify_magnet_system.md and system.md (L via the memos); "
          "Young's modulus of Sm2Co17 150 GPa is an engineering estimate")
rec.input("reference jig", JIG, "this study: the basis fixes aluminium, guide pins and a metal-to-metal gap stop (REQ-MAG-006); every dimension here is an "
          "engineering assumption (E), settling of screw joints after VDI 2230 guide values (not opened: UNVERIFIED)")
rec.input("smallest safety factor accepted", SAFETY_MIN, "engineering choice; the basis asks for 'a safety factor' without a number")
rec.input("temperature cycle (K)", CYCLE_K, "validation plan S21 of the design basis")
rec.input("position tolerance of a bar, tier specified (m)", BAR_POSITION_TOLERANCE, "maser_magnet.md 4.2")
rec.input("upper end of the remanence band (T)", BR_HIGH, "mag_remanence_range_T where the basis holds it, otherwise the text of REQ-MAG-002")

# ------------------------------------------------------------------ 1 force table
bars = xa.xa_bars(b["mag_bar_m"], b["mag_layer_bars_per_half_stack_count"], b["mag_layer_radii_m"], b["mag_axial_gap_m"],
                  b["mag_remanence_design_T"] * b["mag_permeability_field_factor"])
top, bottom = np.flatnonzero(bars.top), np.flatnonzero(~bars.top)
n_top = len(top)
a_bar, _, l_bar = b["mag_bar_m"]
forces, torques = np.zeros((n_top, 3)), np.zeros((n_top, 3))
for i, k in enumerate(top):
    forces[i], torques[i] = xa.force_torque(bars, [k], [j for j in range(len(bars)) if j != k], pivot=bars.cen[k])
f_half, _ = xa.force_torque(bars, top, bottom)
rec.validate("repulsion of the half-stacks (N) against the basis", float(f_half[2]), b["mag_half_stack_repulsion_N"], 0.01, "mag_half_stack_repulsion_N (251 N by two methods)")
rec.validate("largest force on a bar (N) against the basis", float(np.linalg.norm(forces, axis=1).max()), b["mag_bar_force_N"], 0.01, "mag_bar_force_N")
rec.validate("sum of the axial forces on the bars of one half-stack against the force between the half-stacks (N)", float(forces[:, 2].sum()), float(f_half[2]), 1e-3,
             "the forces inside one half-stack cancel")
log("force table: half-stacks", round(float(f_half[2]), 2), "N; largest bar force", round(float(np.linalg.norm(forces, axis=1).max()), 2), "N; largest torque about a bar axis",
    round(float(np.abs(torques[:, 2]).max()), 3), "N m")


def half_force(gap=None, shift=(0.0, 0.0, 0.0), tilt=(0.0, 0.0)):
    bb = xa.xa_bars(b["mag_bar_m"], b["mag_layer_bars_per_half_stack_count"], b["mag_layer_radii_m"], b["mag_axial_gap_m"] if gap is None else gap,
                    b["mag_remanence_design_T"] * b["mag_permeability_field_factor"])
    bb = bb.moved(bb.top, xa.rot_small(tilt[0], tilt[1], 0.0), np.zeros(3), np.array(shift, float))
    return xa.force_torque(bb, top, bottom)


gaps = [b["mag_axial_gap_m"], 1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 40e-3] if args.quick else [b["mag_axial_gap_m"], 1e-3, 2e-3, 3.5e-3, 5e-3, 7.5e-3, 10e-3, 15e-3, 20e-3, 30e-3, 40e-3]
closing = [float(half_force(gap=g)[0][2]) for g in gaps]
lg, lf = np.log(gaps), np.log(closing)
gg = np.geomspace(gaps[0], gaps[-1], 2000)
ff = np.exp(np.interp(np.log(gg), lg, lf))
work = float(np.sum(0.5 * (ff[1:] + ff[:-1]) * np.diff(gg)))
slope = (lf[-1] - lf[-2]) / (lg[-1] - lg[-2])
work += closing[-1] * gaps[-1] / (-slope - 1.0)                     # tail beyond the last gap, power law
rec.validate("work to close the half-stacks from far away (J) against the basis", work, b["mag_closing_work_J"], 0.02, "mag_closing_work_J (1.25 J)")
d_off, d_tilt = b["mag_registration_offset_max_m"], b["mag_registration_tilt_max_rad"]
f_off, _ = half_force(shift=(d_off, 0.0, 0.0))
_, t_tilt = half_force(tilt=(0.0, d_tilt))
lateral_stiffness = float(f_off[0] / d_off)                         # N/m, positive pushes the offset further
tilt_stiffness = float(t_tilt[1] / d_tilt)                          # N m/rad about the centre
log("closing work", round(work, 3), "J; lateral force per mm of offset", round(lateral_stiffness * 1e-3, 2), "N; torque per mrad of tilt", round(tilt_stiffness * 1e-3, 4), "N m")

# ------------------------------------------------------------------ 2 cross-section under the bar loads
al, sm = MAT["aluminium"], MAT["sm2co17"]
H = 0.5e-3 if args.quick else 0.3e-3
p0, t0, _ = jl.cross_section_mesh(JIG["bore_radius"], JIG["outer_radius"], np.zeros((0, 4, 2)), 2 * H)
r0 = np.hypot(p0[0], p0[1])
res = jl.solve_plane_strain(p0, t0, np.full(t0.shape[1], al["E"]), np.full(t0.shape[1], al["nu"]), pressure=(lambda x: np.hypot(x[0], x[1]) < JIG["bore_radius"] * 1.05, 1e6))
u = res["u"] - res["u"].mean(axis=1, keepdims=True)
ur = (u[0] * p0[0] + u[1] * p0[1]) / r0
for name, sel, rad in (("bore", r0 < JIG["bore_radius"] * 1.001, JIG["bore_radius"]), ("rim", r0 > JIG["outer_radius"] * 0.999, JIG["outer_radius"])):
    rec.validate(f"plane-strain finite elements, thick-walled cylinder under internal pressure: radial displacement at the {name} (m)", float(ur[sel].mean()),
                 jl.lame_radial(rad, JIG["bore_radius"], JIG["outer_radius"], 1e6, al["E"], al["nu"]), 0.02, "Lame solution, plane strain")
corners = bars.corners_xy()[top]
cen = bars.cen[top]
ip = a_bar**4 / 6.0


def body(x, y, owner):
    fx, fy = np.zeros_like(x), np.zeros_like(x)
    for i in range(n_top):
        sel = owner == i
        if not sel.any():
            continue
        fx[sel] = forces[i, 0] / (a_bar**2 * l_bar) - torques[i, 2] / (ip * l_bar) * (y[sel] - cen[i, 1])
        fy[sel] = forces[i, 1] / (a_bar**2 * l_bar) + torques[i, 2] / (ip * l_bar) * (x[sel] - cen[i, 0])
    return fx, fy


# the load put on the finite elements against the force table: force and torque of the body load on the bar with the largest torque
k_t = int(np.argmax(np.abs(torques[:, 2])))
st = (np.arange(40) + 0.5) / 40
q0, q1, q3 = corners[k_t][0], corners[k_t][1], corners[k_t][3]
xy = (q0[None, None, :] + st[:, None, None] * (q1 - q0)[None, None, :] + st[None, :, None] * (q3 - q0)[None, None, :]).reshape(-1, 2)
bx, by = body(xy[:, 0], xy[:, 1], np.full(len(xy), k_t))
d_vol = a_bar**2 * l_bar / len(xy)
rec.validate("body load on the bar with the largest torque, integrated over the bar: torque about its axis against the force table (N m)",
             float(np.sum((xy[:, 0] - cen[k_t, 0]) * by - (xy[:, 1] - cen[k_t, 1]) * bx) * d_vol), float(torques[k_t, 2]), 0.01, "force table of this study; 1,600 points")
rec.validate("the same: in-plane force against the force table (N)", float(np.hypot(np.sum(bx), np.sum(by)) * d_vol), float(np.linalg.norm(forces[k_t, :2])), 0.01,
             "force table of this study")


def cross_section(h, slit):
    slits = []
    if slit:                                # walls on the +x axis: bore to inner pocket, inner to outer pocket, outer pocket to rim
        w = JIG["slit_width"] / 2
        r1, r2 = b["mag_layer_radii_m"]
        for lo, hi in ((JIG["bore_radius"] - 1e-4, r1 - a_bar / 2 + 1e-5), (r1 + a_bar / 2 - 1e-5, r2 - a_bar / 2 + 1e-5), (r2 + a_bar / 2 - 1e-5, JIG["outer_radius"] + 1e-4)):
            slits.append(np.array([[lo, -w], [hi, -w], [hi, w], [lo, w]]))
    p, t, owner = jl.cross_section_mesh(JIG["bore_radius"], JIG["outer_radius"], corners, h, slits)
    e = np.where(owner >= 0, sm["E"], al["E"])
    nu = np.where(owner >= 0, sm["nu"], al["nu"])
    r = jl.solve_plane_strain(p, t, e, nu, body=lambda x, y: body(x, y, owner))
    move, turn = np.zeros((n_top, 2)), np.zeros(n_top)
    for i in range(n_top):
        nodes = np.unique(t[:, owner == i])
        move[i], turn[i], _ = jl.rigid_fit(p[:, nodes], r["u"][:, nodes])
    # the motion of the half-stack as a whole is arbitrary: remove the rigid motion that fits the bar centres
    g_move, g_turn, g_c = jl.rigid_fit(cen[:, :2].T, move.T)
    rel = move - g_move - g_turn * np.column_stack([-(cen[:, 1] - g_c[1]), cen[:, 0] - g_c[0]])
    return dict(points=p.shape[1], triangles=t.shape[1], bar_area_error=float(abs(jl_area(p, t, owner) / (n_top * a_bar**2) - 1)),
                move=rel, turn=turn - g_turn, mises_aluminium=float(np.percentile(r["mises"][owner < 0], 99.9)), mises_bar=float(r["mises"][owner >= 0].max()),
                reaction=float(np.abs(r["reaction"][r["fixed"]]).max()), load=r["load_sum"])


def jl_area(p, t, owner):
    q = p[:, t[:, owner >= 0]]
    return float(0.5 * np.abs((q[0, 1] - q[0, 0]) * (q[1, 2] - q[1, 0]) - (q[1, 1] - q[1, 0]) * (q[0, 2] - q[0, 0])).sum())


slab, _ = xa.slab_points(b["diamond_ellipse_axes_m"], b["diamond_plate_thickness_m"], b["diamond_plate_count"], b["diamond_tilt_rad"])
probe = np.vstack([np.zeros((1, 3)), slab])
f_nom = bars.field(probe)


def field_change(move_xy=None, turn=None, dz_layers=None, rigid_top=None):
    """Change of the centre field and of the rms spread over the diamond when the bars move."""
    bb = bars.copy()
    for half_stack in (top, bottom):
        for i, k in enumerate(half_stack):
            if move_xy is not None:
                bb.cen[k, :2] += move_xy[i]
                bb.rot[k] = xa.rot_z(turn[i]) @ bb.rot[k]
            if dz_layers is not None:
                bb.cen[k, 2] += dz_layers[bb.layer[k]] * (1.0 if bb.top[k] else -1.0)
    if rigid_top is not None:
        bb = bb.moved(bb.top, xa.rot_small(*rigid_top[0], 0.0), np.zeros(3), np.array(rigid_top[1], float))
    f = bb.field(probe)
    return dict(centre_field_T=float(np.linalg.norm(f[0]) - np.linalg.norm(f_nom[0])),
                spread_T=float(np.linalg.norm(f[1:], axis=1).std()), spread_nominal_T=float(np.linalg.norm(f_nom[1:], axis=1).std()),
                added_spread_T=float(np.std(np.linalg.norm(f[1:], axis=1) - np.linalg.norm(f_nom[1:], axis=1))))


sections = {}
for name, h, slit in (("closed ring, coarse mesh", 2 * H, False), ("closed ring", H, False), ("ring with one slit", H, True)):
    cs = cross_section(h, slit)
    fc = field_change(cs["move"], cs["turn"])
    sections[name] = dict(points=cs["points"], triangles=cs["triangles"], bar_area_error=cs["bar_area_error"],
                          largest_bar_displacement_m=float(np.linalg.norm(cs["move"], axis=1).max()), largest_bar_rotation_rad=float(np.abs(cs["turn"]).max()),
                          stress_aluminium_p999_Pa=cs["mises_aluminium"], stress_bar_max_Pa=cs["mises_bar"], support_reaction_N_per_m=cs["reaction"],
                          field=fc, field_change_through_the_cycle_T=abs(al["dE_dT_rel"]) * CYCLE_K * fc["added_spread_T"])
    log(name, "bars move by at most", round(sections[name]["largest_bar_displacement_m"] * 1e9, 1), "nm; added spread", round(fc["added_spread_T"] * 1e9, 2), "nT")
    last = cs
rec.validate("largest bar displacement, coarse mesh against fine mesh (closed ring)", sections["closed ring, coarse mesh"]["largest_bar_displacement_m"],
             sections["closed ring"]["largest_bar_displacement_m"], 0.05, "mesh halved")

# ------------------------------------------------------------------ 3 axial hold of the bars
rr = np.linspace(1e-9, 0.05, 201)
d_plate = al["E"] * JIG["cover_plate_thickness"] ** 3 / (12 * (1 - al["nu"] ** 2))
rec.validate("axisymmetric plate elements, simply supported circular plate under uniform pressure: deflection at the centre (m)",
             float(jl.plate_axisymmetric(rr, JIG["cover_plate_thickness"], al["E"], al["nu"], pressure=1e4, supports=[0.05], clamp_inner_slope=True)[0]),
             (5 + al["nu"]) / (64 * (1 + al["nu"])) * 1e4 * 0.05**4 / d_plate, 0.02, "Kirchhoff plate, closed form")
layer = bars.layer[top]
ring_loads = [(b["mag_layer_radii_m"][lay], float(forces[layer == lay, 2].sum())) for lay in (0, 1)]
r_mid = 0.5 * (b["mag_layer_radii_m"][0] + b["mag_layer_radii_m"][1])
nodes = np.unique(np.concatenate([np.linspace(JIG["bore_radius"], JIG["outer_radius"], 400), b["mag_layer_radii_m"], [JIG["cover_screw_circle"], r_mid]]))
cover = {}
for name, thick, sup in (("4 mm plate, screws on the rim", 4e-3, [JIG["cover_screw_circle"]]), ("6 mm plate, screws on the rim", 6e-3, [JIG["cover_screw_circle"]]),
                         ("8 mm plate, screws on the rim", 8e-3, [JIG["cover_screw_circle"]]),
                         ("4 mm plate, screws on the rim and between the layers", 4e-3, [JIG["cover_screw_circle"], r_mid])):
    w = jl.plate_axisymmetric(nodes, thick, al["E"], al["nu"], ring_loads=ring_loads, supports=sup)
    dz = [float(np.interp(r, nodes, w)) for r in b["mag_layer_radii_m"]]
    cover[name] = dict(axial_shift_inner_layer_m=dz[0], axial_shift_outer_layer_m=dz[1], field=field_change(dz_layers=dz))
shear = float(np.abs(forces[:, 2]).max()) / (4 * a_bar * l_bar)
ep = MAT["epoxy"]
bond = dict(shear_stress_Pa=shear, slip_m=shear / ep["G"] * JIG["bond_thickness"], slip_after_creep_m=ep["creep_factor"] * shear / ep["G"] * JIG["bond_thickness"],
            side_pressure_Pa=float(np.linalg.norm(forces[:, :2], axis=1).max()) / (a_bar * l_bar))
bond["side_squeeze_after_creep_m"] = ep["creep_factor"] * bond["side_pressure_Pa"] / ep["E"] * JIG["bond_thickness"]
bond["field"] = field_change(dz_layers=[bond["slip_after_creep_m"]] * 2)
gap_per_K = 2 * l_bar * (al["alpha"] - sm["alpha_across"])
seat = dict(gap_growth_per_K_m=gap_per_K, field=field_change(dz_layers=[0.5 * gap_per_K * CYCLE_K] * 2))
log("cover plate", {k: [round(v["axial_shift_inner_layer_m"] * 1e6, 2), round(v["axial_shift_outer_layer_m"] * 1e6, 2)] for k, v in cover.items()}, "um; bond slip after creep",
    round(bond["slip_after_creep_m"] * 1e9, 2), "nm")

# ------------------------------------------------------------------ 4 the joint of the two half-stacks
sens = dict(tilt_T_per_rad=field_change(rigid_top=((0.0, 1e-4), (0, 0, 0)))["added_spread_T"] / 1e-4,
            offset_T_per_m=field_change(rigid_top=((0.0, 0.0), (2e-5, 0, 0)))["added_spread_T"] / 2e-5,
            gap_T_per_m=field_change(dz_layers=[1e-5, 1e-5])["centre_field_T"] / 2e-5)
rng = np.random.default_rng(SEED)
n_draw = 2000 if args.quick else 20000
n_pad = JIG["pads"]
phi = 2 * math.pi * np.arange(n_pad) / n_pad
rp = JIG["pad_circle_radius"]
f_mag = float(f_half[2])
m_half = b["mag_mass_kg"] / 2 + JIG["jig_half_mass_kg"]
f_lateral = abs(lateral_stiffness) * b["mag_registration_offset_max_m"] + m_half * 9.81 * JIG["handling_acceleration_g"]


def joint(screw, washer, n=n_draw, retightened=True):
    """Pad forces, tilt and gap change through the temperature cycle for n draws of the scatter."""
    s = MAT[screw]
    k_screw = s["E"] * JIG["screw_stress_area"] / JIG["screw_grip"] * rng.uniform(0.9, 1.1, (n, n_pad))
    if washer:
        k_screw = 1.0 / (1.0 / k_screw + 1.0 / (JIG["spring_washer_stiffness_N_per_m"] * rng.uniform(0.8, 1.2, (n, n_pad))))
    k_col = al["E"] * JIG["pad_area"] / (2 * JIG["lug_thickness"])
    k_con = JIG["contact_stiffness_Pa_per_m"] * JIG["pad_area"] * np.exp(rng.normal(0.0, 0.3, (n, n_pad)))
    k_pad = 1.0 / (1.0 / k_col + 1.0 / k_con)
    k_eff = 1.0 / (1.0 / k_screw + 1.0 / k_pad)
    pre = JIG["preload_N"] * rng.uniform(1 - JIG["preload_scatter"], 1 + JIG["preload_scatter"], (n, n_pad))
    ecc = rng.normal(0.0, JIG["load_eccentricity_sigma"], (n, 2))
    share = f_mag / n_pad * (1.0 + 2.0 * (ecc[:, :1] * np.cos(phi) + ecc[:, 1:] * np.sin(phi)) / rp)       # magnetic load per pad
    settle = JIG["settling_after_retightening_m"] if retightened else JIG["settling_m"]
    out = {}
    worst_tilt, worst_gap, least_pad = np.zeros(n), np.zeros(n), np.full(n, np.inf)
    plane = np.linalg.inv(np.column_stack([rp * np.cos(phi), rp * np.sin(phi), np.ones(n_pad)]))       # pad heights -> plane z = a x + b y + c
    plane_difference = 0.0
    pad0 = pre - share
    least_pad = np.minimum(least_pad, pad0.min(axis=1))
    for dt in (CYCLE_K, -CYCLE_K):
        d_pre = k_eff * ((al["alpha"] - s["alpha"]) * dt * JIG["screw_grip"] - settle)       # preload change: differential expansion and settling
        pad = pad0 + d_pre
        least_pad = np.minimum(least_pad, pad.min(axis=1))
        dz = -(d_pre / k_pad)                                                               # each pad is compressed further by d_pre / k_pad
        zc = dz - dz.mean(axis=1, keepdims=True)
        tx = (zc * np.sin(phi)).sum(axis=1) * 2 / (n_pad * rp)
        ty = -(zc * np.cos(phi)).sum(axis=1) * 2 / (n_pad * rp)
        worst_tilt = np.maximum(worst_tilt, np.hypot(tx, ty))
        ab = zc @ plane.T                                                                   # independent: slope of the plane through the three pads
        plane_difference = max(plane_difference, float(np.abs(np.hypot(tx, ty) - np.hypot(ab[:, 0], ab[:, 1])).max()))
        worst_gap = np.maximum(worst_gap, np.abs(dz.mean(axis=1)))
    clamp = least_pad * n_pad                                                               # lower bound of the clamp force on the pads
    out = dict(preload_change_per_screw_N=float(np.median(np.abs(k_eff * (al["alpha"] - s["alpha"]) * CYCLE_K * JIG["screw_grip"]))),
               preload_lost_by_settling_N=float(np.median(k_eff * settle)), preload_lost_without_retightening_N=float(np.median(k_eff * JIG["settling_m"])),
               least_pad_force_N=dict(median=float(np.median(least_pad)), p1=float(np.percentile(least_pad, 1)), min=float(least_pad.min())),
               joint_open_fraction=float(np.mean(least_pad <= 0)),
               tilt_change_rad=dict(median=float(np.median(worst_tilt)), p99=float(np.percentile(worst_tilt, 99)), max=float(worst_tilt.max())),
               gap_change_m=dict(median=float(np.median(worst_gap)), p99=float(np.percentile(worst_gap, 99))),
               tilt_against_plane_fit_largest_difference_rad=plane_difference,
               slip_safety_factor=dict(median=float(np.median(JIG["friction"] * clamp / f_lateral)), p1=float(np.percentile(JIG["friction"] * clamp / f_lateral, 1))),
               screw_stress_safety_factor=float(s["yield_Pa"] * JIG["screw_stress_area"] / (pre.max() + np.abs(k_eff * (al["alpha"] - s["alpha"]) * CYCLE_K * JIG["screw_grip"]).max())))
    return out


joints = {"titanium screws with spring washers, retightened": joint("titanium_gr5", True), "titanium screws without washers, retightened": joint("titanium_gr5", False),
          "titanium screws without washers, not retightened": joint("titanium_gr5", False, retightened=False),
          "brass screws without washers, retightened": joint("brass", False), "brass screws with spring washers, not retightened": joint("brass", True, retightened=False)}
ref = joints["titanium screws with spring washers, retightened"]
offset_change = al["alpha"] * rp * JIG["temperature_lag_between_halves_K"]          # one pad holds, the others slide: upper bound
# checks of the joint model on closed forms
rec.validate("joint model: tilt from the pad heights against the slope of the plane through the three pads, largest difference over all draws (rad)",
             ref["tilt_against_plane_fit_largest_difference_rad"], 0.0, 1e-12, "plane through three points", relative=False)
ti = MAT["titanium_gr5"]
k_s0 = 1.0 / (JIG["screw_grip"] / (ti["E"] * JIG["screw_stress_area"]) + 1.0 / JIG["spring_washer_stiffness_N_per_m"])
k_p0 = 1.0 / (2 * JIG["lug_thickness"] / (al["E"] * JIG["pad_area"]) + 1.0 / (JIG["contact_stiffness_Pa_per_m"] * JIG["pad_area"]))
gap_closed = (1.0 / (1.0 / k_s0 + 1.0 / k_p0)) / k_p0 * ((al["alpha"] - ti["alpha"]) * CYCLE_K * JIG["screw_grip"] + JIG["settling_after_retightening_m"])
rec.validate("joint model: change of the gap through the cycle, median of the draws, against springs in series without scatter (m)", ref["gap_change_m"]["median"], gap_closed, 0.10,
             "k_eff / k_pad x ((alpha_aluminium - alpha_screw) x 10 K x grip + settling): the aluminium grows more than the screw and the pads are pressed harder")
held = rp * np.array([1.0, 0.0])                                                    # the pad that holds; the half-stack grows about it
rec.validate("offset bound: movement of the centre of a half-stack that is warmer by the lag and held at one pad (m)", offset_change,
             float(np.linalg.norm(held + (1.0 + al["alpha"] * JIG["temperature_lag_between_halves_K"]) * (np.zeros(2) - held))), 1e-6, "uniform expansion about the held pad")
offset_assembled = JIG["pin_clearance_max"] + JIG["pin_position_tolerance"]
tilt_assembled = JIG["pad_coplanarity"] / (1.5 * rp)
# what a polymer in the load path would do (the basis chose aluminium also for creep)
pk = MAT["peek"]
stress_pad = (JIG["preload_N"] * n_pad - f_mag) / n_pad / JIG["pad_area"]
peek_creep = (pk["creep_factor"] - 1.0) * stress_pad / pk["E"] * (2 * JIG["lug_thickness"])
peek = dict(pad_stress_Pa=stress_pad, creep_of_a_pad_column_m=peek_creep, tilt_if_the_pads_differ_by_a_fifth_rad=0.2 * peek_creep / (1.5 * rp),
            jig_of_peek_gap_growth_per_K_m=2 * l_bar * (47e-6 - sm["alpha_across"]))
# safety factors of the closing fixture
k_thread = math.pi * JIG["screw_pitch_diameter"] * JIG["thread_engagement"] * 0.5 * al["shear_ultimate_Pa"]
pin_area = JIG["pins"] * math.pi * JIG["pin_diameter"] ** 2 / 4
f_high = f_mag * (BR_HIGH / b["mag_remanence_design_T"]) ** 2          # the force grows with the square of the remanence
closing_force_per_screw = f_high / n_pad * 1.5                        # one screw carrying half as much again as its share
safety = dict(
    screw_tension_while_closing=MAT["titanium_gr5"]["yield_Pa"] * JIG["screw_stress_area"] / closing_force_per_screw,
    screw_tension_clamped=ref["screw_stress_safety_factor"],
    thread_in_aluminium=k_thread / (JIG["preload_N"] * (1 + JIG["preload_scatter"]) + ref["preload_change_per_screw_N"]),
    pad_bearing=al["bearing_yield_Pa"] * JIG["pad_area"] / (JIG["preload_N"] * (1 + JIG["preload_scatter"]) + ref["preload_change_per_screw_N"]),
    joint_stays_closed=(ref["least_pad_force_N"]["p1"] * n_pad + f_mag) / f_mag,
    joint_does_not_slip=ref["slip_safety_factor"]["p1"],
    pins_in_shear_at_the_full_lateral_load=0.58 * MAT["titanium_gr5"]["yield_Pa"] * pin_area / f_lateral,
    bar_bending=sm["flexural_Pa"] / (float(np.linalg.norm(forces[:, :2], axis=1).max()) * l_bar / 8 / (a_bar**3 / 6)),
    web_stress=al["yield_Pa"] / sections["ring with one slit"]["stress_aluminium_p999_Pa"],
)
torque_close = closing_force_per_screw * (0.7e-3 / (2 * math.pi) + 0.58 * JIG["screw_pitch_diameter"] * 0.15 + 3.0e-3 * 0.15)
log("joint", {k: (round(v["tilt_change_rad"]["p99"] * 1e6, 2), round(v["least_pad_force_N"]["p1"], 1)) for k, v in joints.items()})

# ------------------------------------------------------------------ 5 requirements
smallest = min(safety, key=safety.get)
rec.require("REQ-MAG-006", f"smallest safety factor of jig, closing screws, gap stop and pins against the force table (it is: {smallest.replace('_', ' ')})",
            safety[smallest], "-", limit=SAFETY_MIN, comparison=">=", note="loads at the upper end of the remanence band; the limit is this study's choice")
rec.require("REQ-MAG-006", "force between the half-stacks that the fixture must hold", f_mag, "N", limit=b["mag_half_stack_repulsion_N"], comparison="info",
            note=f"closing work {work:.2f} J; about {torque_close * 1e3:.0f} mN m on each of three M4 screws at the final gap")
rec.require("REQ-MAG-006", "largest movement of a bar in its pocket under the force table (ring with one slit)", sections["ring with one slit"]["largest_bar_displacement_m"], "m",
            limit=BAR_POSITION_TOLERANCE, comparison="info", note="against the position tolerance of the bars; it is constant and is removed by the shim")
rec.require("REQ-MAG-006", "share of the builds in which the clamped joint stays closed through the cycle (reference joint)", 1.0 - ref["joint_open_fraction"], "-",
            limit=1.0, comparison=">=", note="a joint that opens leaves the gap to the screws instead of the stop")
rec.require("REQ-MAG-007", "tilt of the half-stacks as assembled, from pads coplanar within the stated tolerance", tilt_assembled, "rad",
            limit=b["mag_registration_tilt_max_rad"], comparison="<=")
rec.require("REQ-MAG-007", "lateral offset as assembled, from pin clearance and pin position", offset_assembled, "m", limit=b["mag_registration_offset_max_m"], comparison="<=")
rec.require("REQ-MAG-007", "change of tilt through the 10 K cycle after shimming, 99th percentile (reference joint)", ref["tilt_change_rad"]["p99"], "rad",
            limit=b["mag_registration_stability_rad"], comparison="<=")
rec.require("REQ-MAG-007", "change of lateral offset through the cycle, upper bound for a temperature lag between the half-stacks", offset_change, "m",
            limit=b["mag_registration_stability_m"], comparison="<=", note="the joint does not slip (see the safety factors); the bound lets two pads slide by the differential expansion")
rec.require("REQ-MAG-007", "spread that the movements of the registration through the cycle add over the diamond",
            math.hypot(ref["tilt_change_rad"]["p99"] * sens["tilt_T_per_rad"], offset_change * sens["offset_T_per_m"]), "T", comparison="info")

# ------------------------------------------------------------------ 6 outputs and figures
rec.output("force_table", dict(half_stack_repulsion_N=f_mag, bar_force_N=forces, bar_torque_about_centre_Nm=torques, bar_centre_m=cen, bar_layer=layer,
                               closing_curve=dict(gap_m=gaps, force_N=closing), closing_work_J=work,
                               lateral_force_per_offset_N_per_m=lateral_stiffness, torque_per_tilt_Nm_per_rad=tilt_stiffness,
                               lateral_load_on_the_joint_N=f_lateral))
rec.output("cross_section", sections)
rec.output("cover_plate", cover)
rec.output("bond", bond)
rec.output("bars_seated_on_the_cover_plate", seat)
rec.output("sensitivity", sens)
rec.output("joint", joints)
rec.output("as_assembled", dict(tilt_rad=tilt_assembled, offset_m=offset_assembled))
rec.output("offset_change_bound_m", offset_change)
rec.output("polymer_in_the_load_path", peek)
rec.output("safety_factors", safety)
rec.output("closing_torque_per_screw_Nm", torque_close)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
mv = last["move"]
axs[0].add_patch(plt.Circle((0, 0), JIG["bore_radius"] * 1e3, fill=False, color="0.5"))
axs[0].add_patch(plt.Circle((0, 0), JIG["outer_radius"] * 1e3, fill=False, color="0.5"))
for i in range(n_top):
    q = np.vstack([corners[i], corners[i][:1]]) * 1e3
    axs[0].plot(q[:, 0], q[:, 1], color="0.6", lw=0.8)
scale = 3e-3 / max(np.linalg.norm(forces[:, :2], axis=1).max(), 1e-9)
axs[0].quiver(cen[:, 0] * 1e3, cen[:, 1] * 1e3, forces[:, 0], forces[:, 1], color="C0", angles="xy", scale_units="xy", scale=1 / (scale * 1e3), width=0.004, label="force on the bar")
ms = 4e-3 / max(np.linalg.norm(mv, axis=1).max(), 1e-15)
axs[0].quiver(cen[:, 0] * 1e3, cen[:, 1] * 1e3, mv[:, 0], mv[:, 1], color="C3", angles="xy", scale_units="xy", scale=1 / (ms * 1e3), width=0.004, label="movement of the bar")
axs[0].set_aspect("equal")
axs[0].set_xlabel("x along B0 (mm)")
axs[0].set_ylabel("y (mm)")
axs[0].set_title(f"One half-stack, slit at +x: largest force {np.linalg.norm(forces[:, :2], axis=1).max():.1f} N, largest movement {np.linalg.norm(mv, axis=1).max() * 1e9:.0f} nm", fontsize=8)
axs[0].legend(fontsize=7, loc="upper right")
axs[1].loglog(np.array(gaps) * 1e3, closing, "o-")
axs[1].set_xlabel("gap between the half-stacks (mm)")
axs[1].set_ylabel("repulsion (N)")
axs[1].set_title(f"Closing: {closing[0]:.0f} N at the final gap, {work:.2f} J", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_jig_loads.png", dpi=110)
rec.figure("fig_jig_loads.png")
plt.close(fig)

fig, a = plt.subplots(figsize=(8, 3.8))
names = list(joints)
a.barh(range(len(names)), [joints[k]["tilt_change_rad"]["p99"] * 1e6 for k in names], color="C0")
a.axvline(b["mag_registration_stability_rad"] * 1e6, color="k", ls="--", lw=0.8)
a.set_yticks(range(len(names)))
a.set_yticklabels([f"{k}\n(joint open in {joints[k]['joint_open_fraction'] * 100:.0f} % of the draws)" for k in names], fontsize=7)
a.set_xscale("log")
a.set_xlabel("change of tilt through the 10 K cycle, 99th percentile (urad); dashed: limit")
fig.tight_layout()
fig.savefig(HERE / "fig_joint.png", dpi=110)
rec.figure("fig_joint.png")
plt.close(fig)

rec.note("Every number is from a model. Nothing has been built or measured. The dimensions of the reference jig are assumptions of this study.")
(HERE / "force_table.json").write_text(json.dumps(dict(
    note="Forces (N) and torques about the bar centre (N m) on the 30 bars of the upper half-stack of the nominal magnet XA, rigid bars, from studies/validation/S21_jig_mechanics/run.py",
    bar_centre_m=cen.tolist(), force_N=forces.tolist(), torque_Nm=torques.tolist(), half_stack_repulsion_N=f_mag), indent=1) + "\n", encoding="utf-8", newline="\n")
rec.write()
