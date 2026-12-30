"""Turns the cached results of run.py into the record, the field file and the figures of S14."""
from __future__ import annotations

import math

import numpy as np
import xflib

# Values that the design basis (first issue) states in a requirement text but not as a key, and the
# estimates of the tolerance and temperature budgets.  Each is recorded as an input with its source.
TEXT_LIMITS = {
    "b1_to_b0_tolerance_deg": (10.0, "REQ-GMD-008 and REQ-RES-001: 90 +- 10 degrees"),
    "other_modes_clear_window_Hz": (1.0e9, "REQ-RES-012: none within 1.0 GHz"),
    "external_q_for_q0_measurement": (140_000.0, "REQ-RES-011: above 140,000 for Q0 measurements"),
    "frequency_pull_max_Hz": (6.0e6, "REQ-RES-011: pull 6 MHz or less"),
    "surface_resistance_factor_max": (1.2, "REQ-RES-007"),
    "support_loss_tangent_max": (1.0e-4, "REQ-RES-008"),
    "insert_tilt_range_deg": (4.0, "resonator memo RES-16: tilt +-4 degrees of the insert in the bore"),
    "lapped_height_expected_mm": ((3.84, 4.17), "basis comment on res_ring_height_nominal_m"),
    "series_gap_fF": (74.0, "REQ-RES-009"),
    "reissue_q0_eta_min": (1640.0, "re-issue DB-2026-12-29-R1, register row VBM C3 (not merged into this worktree)"),
    "reissue_external_q_range": ((650.0, 36000.0), "re-issue DB-2026-12-29-R1, register row VBM C7"),
    "reissue_free_cylinder_m": (0.0234, "re-issue DB-2026-12-29-R1, register row VBM C4"),
}
TOLERANCES = {
    "ring_outer_diameter_mm": (0.02, "REQ-RES-006: OD +-0.02"),
    "ring_bore_oversize_mm": (0.05, "REQ-RES-006: bore +0.05 / -0"),
    "ring_height_as_ordered_mm": (0.05, "L, catalogue tolerance of standard parts (resonator memo 4.3)"),
    "can_mm": (0.02, "REQ-RES-007: +-0.02"),
    "rod_mm": (0.02, "E, resonator memo 4.5"),
    "rod_step_mm": (0.1, "E, resonator memo 4.5"),
    "plate_thickness_mm": (0.1, "REQ-GMD-007: plate thickness +-0.1 as delivered"),
    "permittivity_percent": (100 * 0.5 / 24.0, "REQ-RES-005: 24.0 +- 0.5"),
    "permittivity_residual_percent": (0.1, "E: how well the permittivity of the lot is known when the outer diameter is ground to it"),
    "lapping_step_mm": (0.01, "REQ-RES-006 / resonator memo RES-07: lapped in steps of 10 um or less"),
    "reassembly_MHz": (1.0, "E: repeatability of taking the stack apart and putting it together"),
    "can_temperature_K": (5.0, "resonator memo RES-14: can stable to +-5 K during a measurement"),
}
THERMAL = {
    "ring_expansion_per_K": (11.0e-6, "L, catalogue via resfem.materials"),
    "copper_expansion_per_K": (16.5e-6, "E, handbook, as in the resonator memo 4.5"),
    "sapphire_expansion_per_K": (5.5e-6, "E, handbook, via resfem.materials"),
    "silica_expansion_per_K": (0.5e-6, "E, handbook"),
    "sapphire_permittivity_per_K": (120e-6, "E, resonator memo 4.8 (120 ppm/K); from memory 90 to 130 ppm/K, UNVERIFIED in a primary text"),
    "sapphire_permittivity_per_K_range": ((90e-6, 130e-6), "E, bracket used for the uncertainty"),
    "silica_permittivity_per_K": (10e-6, "E, order of magnitude; its share of the electric energy is 1.1 %"),
}


def temperature_coefficient(sens: dict, f0_hz: float, code: float, tc_sapphire: float, parts: str = "all") -> float:
    """df/dT in Hz/K for a ring of tau_f code `code` (ppm/K).  parts: 'all' or 'ring and can' (the panel's sum)."""
    lg = sens["log"]
    a_ring = THERMAL["ring_expansion_per_K"][0]
    tau_eps = -2 * (code * 1e-6 + a_ring)
    total = lg["ring_permittivity"] * tau_eps + lg["ring_size"] * a_ring + lg["can_size"] * THERMAL["copper_expansion_per_K"][0]
    if parts == "all":
        total += (lg["rod_permittivity"] * tc_sapphire + lg["rod_size"] * THERMAL["sapphire_expansion_per_K"][0]
                  + lg["spacer_permittivity"] * THERMAL["silica_permittivity_per_K"][0])
    return total * f0_hz


def write_report(rec, out: dict, b1: dict, ctx: dict) -> None:
    B, QUICK, HERE, F0 = ctx["B"], ctx["QUICK"], ctx["HERE"], ctx["F0"]
    log = ctx["log"]
    for group in (TEXT_LIMITS, TOLERANCES, THERMAL):
        for name, (value, source) in group.items():
            rec.input(name, value, source)
    rec.input("loop_radius_in_the_model_mm", ctx["RC_MODEL"], "this study: 3.6 mm leaves 5 um between the cable and the spacer tube")
    for k, v in out.items():
        rec.output(k, v)
    drawn = out["as_drawn_no_loop"]
    fl = drawn["filling"]
    tol_deg = TEXT_LIMITS["b1_to_b0_tolerance_deg"][0]
    f_hz = B["res_frequency_Hz"]

    # ── field file ──────────────────────────────────────────────────────────
    pts, bb, plate = np.array(b1["points_mm"]), np.array(b1["b1_T"]), np.array(b1["plate"])
    lines = ["# S14: microwave field B1 of the TE01-delta mode of XF over the two diamond plates of mount C (model, 3D finite elements)",
             "# axes: z resonator axis, x along B0, y the tilt axis of the plates; origin at the centre of the resonator",
             "# B1: rms vacuum field of the mode in tesla (one half photon: sum over all space of B^2 dV = mu0 hbar omega / 2)",
             "# multiply by sqrt(2 x photon number) for the amplitude of a driven field; gain weights with B1x^2 removed (B1 perpendicular to B0)",
             f"# f_GHz = {b1['f_GHz']:.6f}; dV_mm3 = {b1['dv_mm3']:.6e} per point; volume_mm3 = {b1['volume_mm3']:.4f}; eta = {b1['eta']:.6f}",
             f"# quick = {QUICK}; loop not present; plates {B['diamond_ellipse_axes_m'][0] * 1e3:.2f} x {B['diamond_ellipse_axes_m'][1] * 1e3:.2f} x "
             f"{B['diamond_plate_thickness_m'] * 1e3:.2f} mm, tilt {math.degrees(B['diamond_tilt_rad']):.2f} degrees about y",
             "x_mm,y_mm,z_mm,plate,B1x_T,B1y_T,B1z_T"]
    for p, v, k in zip(pts, bb, plate):
        lines.append(f"{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{k:d},{v[0]:.4e},{v[1]:.4e},{v[2]:.4e}")
    (HERE / "b1_diamond.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    rec.output("b1_file", dict(name="b1_diamond.csv", points=len(pts), b1_rms_T=float(np.sqrt((bb**2).sum(axis=1).mean()))))

    if QUICK:
        rec.require("REQ-RES-002", "3D model as drawn, no loop (quick run, first-order elements)", drawn["f_GHz"] * 1e9, "Hz")
        rec.note("quick run: first-order elements on one mesh; the numbers prove nothing")
        rec.write()
        return

    var, sens, coupling = out["variants"], out["sensitivities"], out["coupling"]
    loaded = out["with_loop"]["loop tip 1.0 mm above the ring"]
    loaded_in = out["with_loop"]["loop tip %.1f mm above the ring" % ctx["TIPS"][0]]
    per = sens["per_mm"]

    # ── REQ-RES-001, REQ-GMD-008: mode and field direction ──────────────────
    rec.require("REQ-RES-001", "angle between the mean B1 over the diamond and the resonator axis", fl["mean_b1_to_axis_deg"], "degree", tol_deg, "<=",
                "tilted plates and wedge rod ends in place; the mode is TE01-delta (azimuthal score %.3f, %.1e of the electric energy not azimuthal)"
                % (drawn["te_score"], drawn["electric_energy_not_azimuthal"]))
    rec.require("REQ-RES-001", "same with the loop 0.2 mm above the ring", loaded_in["filling"]["mean_b1_to_axis_deg"], "degree", tol_deg, "<=")
    rec.require("REQ-GMD-008", "smallest angle between B1 and B0 anywhere in the diamond (resonator axis square to B0)", fl["angle_min_deg"], "degree",
                90 - tol_deg, ">=", "1 %% of the volume is below %.1f, 5 %% below %.1f degrees; median %.1f" % (fl["angle_p01_deg"], fl["angle_p05_deg"], fl["angle_median_deg"]))
    rec.require("REQ-GMD-008", "angle between the mean B1 over the diamond and B0", fl["mean_b1_to_b0_deg"], "degree", (90 - tol_deg, 90 + tol_deg), "within")
    rec.require("REQ-GMD-008", "gain factor <sin^2> of the angle, weighted with B1^2", fl["gain_factor_sin2"], "-",
                note="the filling factor already contains it; the magnet may add up to 0.5 degree of tilt (REQ-GMD-004)")
    rec.require("REQ-GMD-008", "same with the loop 0.2 mm above the ring: smallest angle", loaded_in["filling"]["angle_min_deg"], "degree", 90 - tol_deg, ">=")

    # ── REQ-RES-003, -004, -007, -008: Q0 and Q0 x eta ──────────────────────
    q_min, qe_min = B["res_q0_min"], B["res_q0_eta_min"]
    src = var["second-source ceramic"]
    inv_d = sum(drawn["inv_q_dielectric"].values())
    inv_w = 1 / drawn["q0"] - inv_d
    ring_f = drawn["inv_q_dielectric"]["ring"]
    k_src = xflib.MATERIAL_SOURCES["ring_qf_GHz"][0] / xflib.MATERIAL_SOURCES["ring_qf_second_source_GHz"][0]
    loop_extra = {name: max(0.0, 1 / r["q0"] - 1 / drawn["q0"]) for name, r in out["with_loop"].items()}
    rough = ctx["B_ROUGH"]

    def q_combined(second: bool, factor: float, loop: float) -> float:
        return 1 / (inv_d + (k_src - 1) * ring_f * second + factor * (inv_w + loop))

    worst_loop = max(loop_extra.values())
    cases = [("as drawn, catalogue ceramic, bulk copper, no loop", drawn["q0"], drawn["eta"]),
             ("with the loop 1.0 mm above the ring (Q0 = 1 / (1/Q_L - 1/Q_e))", loaded["q0"], loaded["eta"]),
             ("with the loop 0.2 mm above the ring", loaded_in["q0"], loaded_in["eta"]),
             ("second-source ceramic, no loop", src["q0"], src["eta"]),
             ("surface-resistance factor 1.2, no loop", var["surface-resistance factor 1.2"]["q0"], var["surface-resistance factor 1.2"]["eta"]),
             ("second-source ceramic, factor 1.2 and the loop 0.2 mm above the ring (losses added)", q_combined(True, rough, worst_loop), loaded_in["eta"])]
    for label, q, eta in cases:
        rec.require("REQ-RES-003", "Q0: " + label, q, "-", q_min, ">=", key="res_q0_min")
    rec.require("REQ-RES-003", "planning range of the basis for comparison: second-source to guaranteed fixture Q", B["res_q0_planning"], "-")
    r_min = TEXT_LIMITS["reissue_q0_eta_min"][0]
    for label, q, eta in cases:
        rec.require("REQ-RES-004", "Q0 x eta: " + label, q * eta, "-", qe_min, ">=", "eta %.4f; against the re-issue limit %.0f: %s"
                    % (eta, r_min, "met" if q * eta >= r_min else "not met"), key="res_q0_eta_min")
    rec.require("REQ-RES-004", "filling factor of mount C, B1 perpendicular to B0 (3D field, true plate shape)", drawn["eta"], "-",
                note="basis %.4f; axisymmetric field with the same integration %.4f" % (B["res_filling_factor_mount_c"], out["baseline_axisymmetric"][-1]["eta_mount_c"]))
    rec.require("REQ-RES-007", "Q0 with the largest allowed surface-resistance factor 1.2", var["surface-resistance factor 1.2"]["q0"], "-", q_min, ">=", key="res_q0_min")
    rec.require("REQ-RES-007", "Q0 for surface-resistance factors 1.0 / 1.2 / 1.5 (axisymmetric)", [sens["q0_rough"][k] for k in ("1.0", "1.2", "1.5")], "-")
    rec.require("REQ-RES-007", "frequency shift for +0.02 mm of can diameter and of can height", [per["can_diameter"] * 0.02 * 1e6, per["can_height"] * 0.02 * 1e6], "Hz")
    for name, h in out["holes"].items():
        rec.require("REQ-RES-007", f"radiation Q through the two 3 mm holes, lower bound ({name})", 1 / max(h["relative_difference"], 1e-16), "-",
                    100 * drawn["q0"], ">=", "from the frequency difference between closed and open hole ends on one mesh; limit: 100 x Q0 (this study's criterion for 'does not load')")
    rec.require("REQ-RES-007", "1/Q added by the copper of loop and cable (0.2 / 1.0 mm above the ring)",
                [loop_extra["loop tip %.1f mm above the ring" % ctx["TIPS"][0]], loop_extra["loop tip 1.0 mm above the ring"]], "-",
                note="the cable port: its metal is in the field of the mode")
    sh = drawn["electric_share"]
    lim_t = TEXT_LIMITS["support_loss_tangent_max"][0]
    q_sup = 1 / (1 / drawn["q0"] + sh["rod"] * (lim_t - drawn["inv_q_dielectric"]["rod"] / sh["rod"]))
    rec.require("REQ-RES-008", "Q0 with rods and spacer tubes both at the largest allowed loss tangent 1e-4", q_sup, "-", q_min, ">=", key="res_q0_min")
    rec.require("REQ-RES-008", "electric energy in the spacer tubes / rods / diamond", [sh["spacer"], sh["rod"], sh["diamond"]], "-",
                note="1/Q of a part = loss tangent x share; silica at 4e-4 costs %.1f %% of Q0, diamond at 1e-3 %.1f %%, sapphire at 3e-5 %.1f %%"
                % tuple(100 * (1 - 1 / (1 + drawn["q0"] * s * d)) for s, d in ((sh["spacer"], 3e-4), (sh["diamond"], 1e-3 - 2e-5), (sh["rod"], 3e-5 - 8.5e-6))))
    rec.require("REQ-RES-008", "frequency shift by uniaxial instead of isotropic rods", (drawn["f_GHz"] - var["rods isotropic 9.394"]["f_GHz"]) * 1e9, "Hz")

    # ── REQ-GMD-007: mounts ─────────────────────────────────────────────────
    ma = var["mount A (strip stack, flat rod ends)"]
    rec.require("REQ-GMD-007", "volume of the two plates of mount C", fl["volume_mm3"] * 1e-9, "m3", (B["diamond_volume_m3"] * 0.99, B["diamond_volume_m3"] * 1.01), "within",
                "closed form pi x 1.25 x 1.53 x 0.5 x 2 = 6.008 mm3; the basis rounds to 6.05")
    rec.require("REQ-GMD-007", "Q0 x eta of mount C (tilted plates, wedge rods)", drawn["q0_eta"], "-", qe_min, ">=", key="res_q0_eta_min")
    rec.require("REQ-GMD-007", "Q0 x eta of mount A (strip stack 1.5 x 2.1 x 2.1 mm, flat rods)", ma["q0_eta"], "-", qe_min, ">=", key="res_q0_eta_min")
    rec.require("REQ-GMD-007", "mount C against mount A: frequency difference", (drawn["f_GHz"] - ma["f_GHz"]) * 1e9, "Hz",
                note="Q0 %.0f against %.0f, eta %.4f against %.4f; one ring cannot be lapped for both mounts without a re-trim" % (drawn["q0"], ma["q0"], drawn["eta"], ma["eta"]))
    th = B["diamond_tilt_rad"]
    reach = B["diamond_ellipse_axes_m"][1] / 2 * math.cos(th) + B["diamond_plate_thickness_m"] / 2 * math.sin(th)
    rec.require("REQ-GMD-007", "radial clearance between the corner of a plate cut square to its faces and the rim of the rod face",
                B["res_rod_diameters_m"][0] / 2 - reach, "m", note="%.3f mm to the bore wall; geometry, not a field result" % ((B["res_ring_bore_m"] / 2 - reach) * 1e3))
    rec.require("REQ-GMD-007", "B1^2 over the diamond of mount C: smallest over largest, rms spread", [fl["b1sq_min_over_max"], fl["b1sq_rms_spread"]], "-")
    for label in ("plates 0.4 mm thick", "plates 0.6 mm thick"):
        rec.require("REQ-GMD-007", f"{label} (tolerance of delivery): frequency shift, Q0 x eta", [(var[label]["f_GHz"] - drawn["f_GHz"]) * 1e9, var[label]["q0_eta"]], "Hz, -")

    # ── REQ-RES-012: modes ──────────────────────────────────────────────────
    window = TEXT_LIMITS["other_modes_clear_window_Hz"][0]
    for label, key, fwork in (("no loop", "modes_no_loop", drawn["f_GHz"]), ("loop 1.0 mm above the ring, open-ended cable", "modes_with_loop", None)):
        rows = out[key]
        work = max(rows, key=lambda r: r["te_score"])
        others = [r for r in rows if r is not work]
        near = min(others, key=lambda r: abs(r["f_GHz"] - work["f_GHz"]))
        below = [r["f_GHz"] for r in others if r["f_GHz"] < work["f_GHz"]]
        above = [r["f_GHz"] for r in others if r["f_GHz"] > work["f_GHz"]]
        rec.require("REQ-RES-012", f"distance of the nearest other mode from the working mode ({label})", abs(near["f_GHz"] - work["f_GHz"]) * 1e9, "Hz", window, ">=",
                    "nearest: %.3f GHz, azimuthal order %d; nearest below %s, above %.3f GHz; %d modes found between %.2f and %.2f GHz"
                    % (near["f_GHz"], near["azimuthal_order"], ("%.3f GHz" % max(below)) if below else "none in the search range", min(above), len(rows),
                       min(r["f_GHz"] for r in rows), max(r["f_GHz"] for r in rows)))
        rec.output(f"modes_within_1p5_GHz_{key}", [dict(f_GHz=r["f_GHz"], azimuthal_order=r["azimuthal_order"], te_score=round(r["te_score"], 4),
                                                         share=r["share"]) for r in rows if abs(r["f_GHz"] - work["f_GHz"]) <= 1.5])
    rec.require("REQ-RES-012", "neighbour modes of the basis for comparison (axisymmetric hybrid solver of the verification)", B["res_neighbour_modes_Hz"], "Hz")
    rec.require("REQ-RES-012", "electric energy of the working mode that is not azimuthal: as drawn / ring 0.05 mm off axis",
                [drawn["electric_energy_not_azimuthal"], out["variants"]["ring 0.05 mm off axis"].get("electric_energy_not_azimuthal")], "-",
                note="what the asymmetries mix into the TE01-delta mode from the hybrid modes")

    # ── REQ-RES-009, -011: coupling ─────────────────────────────────────────
    plain = [c for c in coupling if c["gap_eps"] is None and c["turn_deg"] == 0 and c["rc"] == ctx["RC_MODEL"]]
    gapc = [c for c in coupling if c["gap_eps"] == ctx["GAP_EPS"]]
    turned = [c for c in coupling if c["turn_deg"] > 0]
    lo, hi = B["res_external_q_range"]
    q_plain = [c["q_e"] for c in plain]
    q_gap = [c["q_e"] for c in gapc]
    q_top = max(c["q_e"] for c in turned + plain)
    pulls = [c["pull_MHz"] for c in plain + gapc]
    a_gap = math.pi * (xflib.MATERIAL_SOURCES["cable_diameters_mm"][0][0] / 2 * 1e-3) ** 2
    c_gap = 8.8541878128e-12 * ctx["GAP_EPS"] * a_gap / (ctx["GAP_MM"] * 1e-3)
    rec.require("REQ-RES-009", "external Q of the plain cable over its travel (loop 0.2 to 1.9 mm above the ring)", [min(q_plain), max(q_plain)], "-",
                note="2 x 2 mm loop on 0.047-inch cable at 3.7 mm radius; the resonator memo's flux formula gave 3,700 to 7,980 at 3.6 mm")
    rec.require("REQ-RES-009", "external Q of the cable with the series gap over the same travel", [min(q_gap), max(q_gap)], "-",
                note="gap 0.1 mm filled with permittivity %.0f in the 0.287 mm wire: %.0f fF as a plate capacitor (fringe field not counted)" % (ctx["GAP_EPS"], c_gap * 1e15))
    rec.require("REQ-RES-009", "clearance between a cable at 3.6 mm radius and the spacer tube", (3.6 - xflib.MATERIAL_SOURCES["cable_diameters_mm"][0][2] / 2) * 1e-3 - B["res_spacer_tube_m"][0] / 2, "m",
                note="geometry: the inserted cable runs beside the tube; the model uses 3.7 mm")
    rec.require("REQ-RES-011", "lowest external Q (cable with the series gap, loop 0.2 mm above the ring)", min(q_gap), "-", lo, "<=", key="res_external_q_range")
    rec.require("REQ-RES-011", "highest external Q of the plain cable by withdrawing and turning it", q_top, "-", hi, ">=", key="res_external_q_range")
    rec.require("REQ-RES-011", "gap between the two cables: lowest Q_e of the plain cable over the highest of the gap cable", min(q_plain) / max(q_gap), "-", 1.0, "<=",
                "1 or less means that the two ranges join")
    rec.require("REQ-RES-011", "external Q for Q0 measurements (plain cable withdrawn and turned by 85 degrees)", q_top, "-", TEXT_LIMITS["external_q_for_q0_measurement"][0], ">=")
    rec.require("REQ-RES-011", "largest frequency pull by loop and cable over both travels", max(abs(p) for p in pulls) * 1e6, "Hz", TEXT_LIMITS["frequency_pull_max_Hz"][0], "<=",
                "against the same model without loop; plain cable %.1f to %.1f MHz, gap cable %.1f to %.1f MHz"
                % (min(c["pull_MHz"] for c in plain), max(c["pull_MHz"] for c in plain), min(c["pull_MHz"] for c in gapc), max(c["pull_MHz"] for c in gapc)))
    r_lo, r_hi = TEXT_LIMITS["reissue_external_q_range"][0]
    rec.require("REQ-RES-011", "against the range of the re-issue (650 to 36,000): lowest and highest external Q", [min(q_gap), q_top], "-",
                note="lower end %s, upper end %s" % ("met" if min(q_gap) <= r_lo else "not met", "met" if q_top >= r_hi else "not met"))

    # ── REQ-RES-006, -002, -010: dimensions, lapping, temperature ───────────
    slope = per["ring_height"] * 1e9            # Hz per m... MHz per mm x 1e9 = Hz per m
    key_s = B["res_ring_lapping_sensitivity_Hz_per_m"]
    rec.require("REQ-RES-006", "lapping sensitivity (frequency rise per height removed)", -slope, "Hz/m", (0.95 * key_s, 1.05 * key_s), "within")
    rec.require("REQ-RES-006", "sensitivity to the outer diameter / bore / permittivity", [per["ring_outer_diameter"] * 1e9, per["ring_bore"] * 1e9, sens["MHz_per_percent_permittivity"] * 1e6],
                "Hz/m, Hz/m, Hz per per cent", note="outer diameter that offsets one per cent of permittivity: %.1f um (basis: 33 um)"
                % (1e3 * sens["MHz_per_percent_permittivity"] / -per["ring_outer_diameter"]))
    f_3d = loaded["f_GHz"]
    off = (f_3d - F0) * 1e3                     # MHz, as drawn with the loop at 1.0 mm
    h_lap = B["res_ring_height_nominal_m"] * 1e3 + off / -per["ring_height"]
    rec.require("REQ-RES-006", "3D model as drawn (outer diameter 6.290, height 4.00 mm) with the loop 1.0 mm above the ring: offset from 9.800 GHz", off * 1e6, "Hz",
                note="without loop %.1f MHz; the tilted plates, wedge rods and the loop are what the axisymmetric tuning of the outer diameter did not contain"
                % ((drawn["f_GHz"] - F0) * 1e3))
    hx = TEXT_LIMITS["lapped_height_expected_mm"][0]
    rec.require("REQ-RES-006", "ring height that puts this model at 9.800 GHz", h_lap * 1e-3, "m", (hx[0] * 1e-3, hx[1] * 1e-3), "within",
                "window: the lapped height the basis expects; outer diameter that would do it at 4.00 mm: %.4f mm" % (B["res_ring_outer_diameter_m"] * 1e3 + off / -per["ring_outer_diameter"]))
    tc_s = THERMAL["sapphire_permittivity_per_K"][0]
    tcs = {code: temperature_coefficient(sens, f_hz, code, tc_s) for code in (0, 1, 2, 3, 4)}
    worst_tc = max(abs(tcs[c]) for c in (0, 1, 2))
    pull_plain = [c["pull_MHz"] for c in plain]
    pull_half = (max(pull_plain) - min(pull_plain)) / 2
    tol = {k: v[0] for k, v in TOLERANCES.items()}
    tol["MHz_per_mm_plate_thickness"] = (var["plates 0.6 mm thick"]["f_GHz"] - var["plates 0.4 mm thick"]["f_GHz"]) * 1e3 / 0.2
    quant = tol["lapping_step_mm"] / 2 * -per["ring_height"]
    therm = tol["can_temperature_K"] * worst_tc / 1e6
    resid_fixed = quant + tol["reassembly_MHz"] + therm
    lim = B["res_frequency_tolerance_Hz"]
    rec.require("REQ-RES-002", "worst case after lapping at one fixed coupling: half a lapping step, reassembly, +-5 K", resid_fixed * 1e6, "Hz", lim, "<=",
                "%.2f + %.2f + %.2f MHz" % (quant, tol["reassembly_MHz"], therm), key="res_frequency_tolerance_Hz")
    rec.require("REQ-RES-002", "the same plus the change of the pull when the plain cable is moved over its whole travel", (resid_fixed + 2 * pull_half) * 1e6, "Hz", lim, "<=",
                "pull %.1f to %.1f MHz over the travel; the ring is lapped with the loop at one setting" % (min(pull_plain), max(pull_plain)), key="res_frequency_tolerance_Hz")
    rec.require("REQ-RES-002", "the same when the cable with the series gap replaces the plain one", (resid_fixed + max(pulls) - min(pulls)) * 1e6, "Hz", lim, "<=",
                "pull between %.1f and %.1f MHz over both cables" % (min(pulls), max(pulls)), key="res_frequency_tolerance_Hz")
    mc = {"model centred on 9.800 GHz at 4.00 mm": ctx["yield_monte_carlo"](sens, 200_000, 14, tol, 0.0),
          "3D offset of the as-drawn part left in": ctx["yield_monte_carlo"](sens, 200_000, 14, tol, off)}
    y0, y1 = mc.values()
    rec.require("REQ-RES-002", "yield of 9.800 GHz +- 10 MHz after lapping, model centred on 9.800 GHz at 4.00 mm (Monte Carlo, 200,000 rings)", y0["yield_fraction"], "-",
                note="uniform tolerances; %.2f %% of the rings start above the window and cannot be lapped; final height %.2f to %.2f mm"
                % (100 * y0["too_high_before_lapping"], y0["final_height_mm"][0], y0["final_height_mm"][2]))
    rec.require("REQ-RES-002", "the same yield with the 3D offset of the as-drawn part (%.1f MHz) not corrected in the outer diameter" % off, y1["yield_fraction"], "-",
                note="%.2f %% start too high; final height %.2f to %.2f mm" % (100 * y1["too_high_before_lapping"], y1["final_height_mm"][0], y1["final_height_mm"][2]))
    rec.output("yield", mc)
    table = [("ring outer diameter", per["ring_outer_diameter"] * tol["ring_outer_diameter_mm"], "+-0.02 mm"),
             ("ring bore", per["ring_bore"] * tol["ring_bore_oversize_mm"], "+0.05 / -0 mm"),
             ("ring height as ordered", per["ring_height"] * tol["ring_height_as_ordered_mm"], "+-0.05 mm"),
             ("ring permittivity of the lot", sens["MHz_per_percent_permittivity"] * tol["permittivity_percent"], "+-0.5 in 24"),
             ("permittivity left after the outer diameter is set", sens["MHz_per_percent_permittivity"] * tol["permittivity_residual_percent"], "+-0.1 %"),
             ("can diameter", per["can_diameter"] * tol["can_mm"], "+-0.02 mm"), ("can height", per["can_height"] * tol["can_mm"], "+-0.02 mm"),
             ("rod diameter in the bore", per["rod_diameter_in_bore"] * tol["rod_mm"], "+-0.02 mm"),
             ("rod diameter outside", per["rod_diameter_outside"] * tol["rod_mm"], "+-0.02 mm"),
             ("rod step position", per["rod_step_position"] * tol["rod_step_mm"], "+-0.1 mm"),
             ("diamond plate thickness (3D)", tol["MHz_per_mm_plate_thickness"] * tol["plate_thickness_mm"], "+-0.1 mm"),
             ("ring 0.05 mm off axis (3D)", (var["ring 0.05 mm off axis"]["f_GHz"] - drawn["f_GHz"]) * 1e3, "one-sided"),
             ("ring 0.1 mm off centre along the axis", sens["ring_0p1_mm_off_centre_axially_MHz"], "one-sided"),
             ("mount A instead of mount C (3D)", (ma["f_GHz"] - drawn["f_GHz"]) * 1e3, "choice"),
             ("loop over its travel, plain cable (3D)", max(pull_plain) - min(pull_plain), "setting")]
    rec.output("tolerance_table_MHz", [dict(parameter=a, shift_MHz=float(v), tolerance=t) for a, v, t in table])
    rec.require("REQ-RES-010", "temperature coefficient, largest magnitude for tau_f codes 0 to +2, rods included", worst_tc, "Hz/K",
                B["res_temperature_coefficient_max_Hz_per_K"], "<=", "codes 0 / 1 / 2 / 3 / 4: %s kHz/K; sapphire permittivity 120 ppm/K (estimate)"
                % " / ".join("%.1f" % (tcs[c] / 1e3) for c in (0, 1, 2, 3, 4)), key="res_temperature_coefficient_max_Hz_per_K")
    rec.require("REQ-RES-010", "ring and can only, code 0 (the sum of the resonator memo; basis: -1.0e4)", temperature_coefficient(sens, f_hz, 0, tc_s, "ring and can"), "Hz/K")
    lo_s, hi_s = THERMAL["sapphire_permittivity_per_K_range"][0]
    rec.require("REQ-RES-010", "code 0 with the sapphire coefficient at 90 and at 130 ppm/K", [temperature_coefficient(sens, f_hz, 0, lo_s), temperature_coefficient(sens, f_hz, 0, hi_s)], "Hz/K")
    best_code = min((0, 1, 2, 3, 4), key=lambda c: abs(tcs[c]))
    rec.require("REQ-RES-010", "tau_f code with the smallest coefficient, and that coefficient", [best_code, tcs[best_code]], "ppm/K, Hz/K")
    rec.output("temperature_coefficient_Hz_per_K_by_code", {str(k): v for k, v in tcs.items()})
    rec.output("log_sensitivities", sens["log"])

    # ── REQ-RES-013: envelope ───────────────────────────────────────────────
    dia = round(B["res_can_inner_diameter_m"] + 2 * B["res_can_wall_m"], 9)
    length = round(B["res_can_inner_height_m"] + 2 * B["res_can_end_plate_m"], 9)
    tilt = math.radians(TEXT_LIMITS["insert_tilt_range_deg"][0])
    swept = dia * math.cos(tilt) + length * math.sin(tilt)
    rec.require("REQ-RES-013", "outside diameter of the module (can plus wall)", dia, "m", B["res_module_envelope_m"][0], "<=", key="res_module_envelope_m")
    rec.require("REQ-RES-013", "length of the module (can plus end plates)", length, "m", B["res_module_envelope_m"][1], "<=", key="res_module_envelope_m")
    rec.require("REQ-RES-013", "diameter swept by the module at +-4 degrees of tilt", swept, "m", B["res_free_cylinder_in_magnet_min_m"], "<=",
                "the re-issue asks %.1f mm free (1.0 mm of air at the tilt); the cable leaves through the end plate inside this cylinder"
                % (TEXT_LIMITS["reissue_free_cylinder_m"][0] * 1e3), key="res_free_cylinder_in_magnet_min_m")

    # ── predictions, risks ──────────────────────────────────────────────────
    rec.predict("T-M3", "resonance of XF as drawn, ring 6.290 x 3.00 x 4.00 mm of permittivity 24.0, loop 1.0 mm above the ring", f_3d * 1e9, "Hz", 0.011,
                "tolerance: the permittivity of the lot (+-0.5) alone is +-92 MHz")
    rec.predict("T-M3", "Q0 with the catalogue ceramic / the second source (loop 1.0 mm above the ring)", [loaded["q0"], q_combined(True, 1.0, loop_extra["loop tip 1.0 mm above the ring"])], "-", 0.15)
    rec.predict("T-M3", "external Q of the plain cable, loop 0.2 / 1.9 mm above the ring", [min(q_plain), max(q_plain)], "-", 0.3)
    rec.predict("T-M3", "external Q of the gap cable, loop 0.2 / 1.9 mm above the ring", [min(q_gap), max(q_gap)], "-", 0.5, "depends on the capacitance actually built")
    rec.predict("T-M3", "nearest other mode", out["modes_no_loop"] and min((r["f_GHz"] for r in out["modes_no_loop"] if r["te_score"] < 0.5 and r["f_GHz"] > drawn["f_GHz"]), default=None), "GHz", 0.02)
    rec.risk("R11", "open", "the model cannot settle the realised Q of the ceramic; with the second source, the loop in place and a surface factor of 1.2 it gives "
             "Q0 %.0f and Q0 x eta %.0f" % (cases[-1][1], cases[-1][1] * cases[-1][2]))
    rec.risk("R16", "reduced", "tilted plates, wedge rods and holes change Q0 x eta by %.1f %% against the axisymmetric estimate; the loop metal costs up to %.1f %% of Q0 "
             "and pulls the frequency by up to %.1f MHz; mount C itself stays undemonstrated"
             % (100 * (drawn["q0_eta"] / (out["baseline_axisymmetric"][-1]["q0"] * out["baseline_axisymmetric"][-1]["eta_mount_c"]) - 1),
                100 * worst_loop * drawn["q0"], max(abs(p) for p in pulls)))
    figures(rec, out, b1, ctx, tcs, table, mc)
    secs = ctx["stage_seconds"]()
    rec.output("stage_seconds", {k: v[0] for k, v in secs.items()})
    rec.output("stage_total_s", float(sum(v[0] for v in secs.values())))
    rec.output("stage_machines", sorted({f"{v[1]}, {v[2]} threads" for v in secs.values()}))
    rec.write()
    log("status:", rec.status())


def figures(rec, out, b1, ctx, tcs, table, mc) -> None:
    plt, HERE, B = ctx["plt"], ctx["HERE"], ctx["B"]
    # convergence
    conv, base = out["convergence_3d"], out["baseline_axisymmetric"]
    ref = base[-1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for c in conv:
        ax[0].loglog(c["ndof"], abs(c["f_GHz"] / ref["f_GHz"] - 1) * 100, "o", label=c["label"])
        ax[1].semilogx(c["ndof"], (c["q0"] / ref["q0"] - 1) * 100, "o", label=c["label"])
        ax[1].semilogx(c["ndof"], (c["q0_energy"] / ref["q0"] - 1) * 100, "x", color="grey")
    ax[0].axhline(0.2, color="k", ls="--", lw=0.8)
    ax[0].set(xlabel="degrees of freedom", ylabel="frequency error against axisymmetric (%)", title="body-of-revolution XF, 3D against 2D")
    ax[1].axhline(3, color="k", ls="--", lw=0.8)
    ax[1].axhline(-3, color="k", ls="--", lw=0.8)
    ax[1].set(xlabel="degrees of freedom", ylabel="Q0 error (%)", title="circles: impedance eigenvalue; crosses: field integral")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    _save(rec, fig, HERE / "fig_convergence.png")
    # field map
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    x, z = np.array(b1["map_x_mm"]), np.array(b1["map_z_mm"])
    im = ax[0].pcolormesh(x, z, np.array(b1["map_b_T"]) * 1e12, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax[0], label="|B1| vacuum field (pT)")
    im = ax[1].pcolormesh(x, z, np.array(b1["map_e"]), shading="auto", cmap="magma")
    fig.colorbar(im, ax=ax[1], label="|E| (relative)")
    pts = np.array(b1["points_mm"])
    sel = np.abs(pts[:, 1]) < 0.08
    for a in ax:
        a.plot(pts[sel, 0], pts[sel, 2], ",", color="w")
        ro, ri, L = B["res_ring_outer_diameter_m"] * 500, B["res_ring_bore_m"] * 500, B["res_ring_height_nominal_m"] * 1e3
        for sgn in (1, -1):
            a.plot([sgn * ri, sgn * ro, sgn * ro, sgn * ri, sgn * ri], [-L / 2, -L / 2, L / 2, L / 2, -L / 2], color="w", lw=0.7)
        a.set(xlabel="x (mm), along B0", ylabel="z (mm), resonator axis", aspect="equal")
    ax[0].set_title("working mode, plane y = 0, as drawn without loop")
    ax[1].set_title("electric field; white dots: diamond plates")
    _save(rec, fig, HERE / "fig_field.png")
    # build-up
    bu = out["build_up"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    labels = [b["label"].replace("+ ", "+") for b in bu]
    ax[0].barh(range(len(bu)), [b["f_GHz"] for b in bu], color="C0")
    ax[0].set(yticks=range(len(bu)), xlim=(9.75, 10.05), xlabel="frequency (GHz)")
    ax[0].set_yticklabels(labels, fontsize=7)
    ax[0].axvline(ctx["F0"], color="k", ls="--", lw=0.8)
    ax[1].barh(range(len(bu)), [b["q0"] for b in bu], color="C1")
    ax[1].set(yticks=[], xlim=(26000, 30500), xlabel="Q0 (catalogue ceramic, bulk copper)")
    ax[0].invert_yaxis()
    ax[1].invert_yaxis()
    _save(rec, fig, HERE / "fig_buildup.png")
    # coupling
    cp = out["coupling"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    plain = sorted([c for c in cp if c["gap_eps"] is None and c["turn_deg"] == 0 and c["rc"] == ctx["RC_MODEL"]], key=lambda c: c["tip"])
    gapc = sorted([c for c in cp if c["gap_eps"] == ctx["GAP_EPS"]], key=lambda c: c["tip"])
    far = sorted([c for c in cp if c["rc"] != ctx["RC_MODEL"]], key=lambda c: c["tip"])
    ax[0].semilogy([c["tip"] for c in plain], [c["q_e"] for c in plain], "o-", label="plain cable, 3.7 mm radius")
    ax[0].semilogy([c["tip"] for c in gapc], [c["q_e"] for c in gapc], "s-", label="cable with series gap")
    ax[0].semilogy([c["tip"] for c in far], [c["q_e"] for c in far], "^--", label="plain cable, 4.5 mm radius")
    for v in B["res_external_q_range"]:
        ax[0].axhline(v, color="k", ls="--", lw=0.8)
    ax[0].set(xlabel="loop wire above the ring face (mm)", ylabel="external Q", title="insertion")
    ax[0].legend(fontsize=7)
    tr = sorted([c for c in cp if c["tip"] == ctx["TIPS"][0] and c["gap_eps"] is None and c["rc"] == ctx["RC_MODEL"]], key=lambda c: c["turn_deg"])
    ang = np.array([c["turn_deg"] for c in tr])
    ax[1].semilogy(ang, [c["q_e"] for c in tr], "o-", label="3D")
    a2 = np.linspace(0, 88, 100)
    ax[1].semilogy(a2, tr[0]["q_e"] / np.cos(np.radians(a2)) ** 2, "k:", label="1 / cos$^2$")
    ax[1].set(xlabel="cable turned about its axis (degrees)", ylabel="external Q", title="rotation, loop 0.2 mm above the ring")
    ax[1].legend(fontsize=7)
    ax[2].plot([c["tip"] for c in plain], [c["pull_MHz"] for c in plain], "o-", label="plain cable")
    ax[2].plot([c["tip"] for c in gapc], [c["pull_MHz"] for c in gapc], "s-", label="cable with series gap")
    ax[2].axhline(-6, color="k", ls="--", lw=0.8)
    ax[2].axhline(6, color="k", ls="--", lw=0.8)
    ax[2].set(xlabel="loop wire above the ring face (mm)", ylabel="frequency pull (MHz)", title="pull against the model without loop")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    _save(rec, fig, HERE / "fig_coupling.png")
    # modes
    fig, ax = plt.subplots(figsize=(9, 3.0))
    for key, y, col in (("modes_no_loop", 1.0, "C0"), ("modes_with_loop", 0.0, "C3")):
        for r in out[key]:
            ax.plot([r["f_GHz"]] * 2, [y, y + 0.8], color="k" if r["te_score"] > 0.5 else col, lw=2.2 if r["te_score"] > 0.5 else 1.0)
            ax.text(r["f_GHz"], y + 0.82, str(r["azimuthal_order"]), ha="center", fontsize=6)
    ax.axvspan(ctx["F0"] - 1.0, ctx["F0"] + 1.0, color="g", alpha=0.08)
    ax.set(yticks=[0.4, 1.4], xlabel="frequency (GHz); numbers: azimuthal order; black: working mode; band: +-1.0 GHz", title="modes of XF as drawn")
    ax.set_yticklabels(["with loop", "no loop"])
    _save(rec, fig, HERE / "fig_modes.png")
    # tolerances and yield
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    ax[0].barh(range(len(table)), [abs(v) for _, v, _ in table], color="C2")
    ax[0].set(yticks=range(len(table)), xscale="log", xlabel="|frequency shift| (MHz)")
    ax[0].set_yticklabels([f"{a} ({t})" for a, _, t in table], fontsize=6)
    ax[0].invert_yaxis()
    edges = np.linspace(-20, 20, 41)
    for (label, r), col in zip(mc.items(), ("C0", "C3")):
        ax[1].step(edges[:-1], np.array(r["hist"]) / r["n"], where="post", color=col, label="%s: %.1f %%" % (label, 100 * r["yield_fraction"]))
    ax[1].axvline(-10, color="k", ls="--", lw=0.8)
    ax[1].axvline(10, color="k", ls="--", lw=0.8)
    ax[1].set(xlabel="frequency after lapping minus 9.800 GHz (MHz)", ylabel="fraction of rings", title="yield after lapping")
    ax[1].legend(fontsize=6)
    codes = sorted(tcs)
    ax[2].plot(codes, [tcs[c] / 1e3 for c in codes], "o-")
    lim = B["res_temperature_coefficient_max_Hz_per_K"] / 1e3
    ax[2].axhspan(-lim, lim, color="g", alpha=0.1)
    ax[2].set(xlabel="tau_f code of the ring (ppm/K)", ylabel="df/dT of the assembly (kHz/K)", title="temperature coefficient, rods included")
    ax[2].grid(alpha=0.3)
    _save(rec, fig, HERE / "fig_tolerance.png")


def _save(rec, fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    import matplotlib.pyplot as plt

    plt.close(fig)
    rec.figure(path.name)
