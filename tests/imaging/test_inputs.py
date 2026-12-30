"""Where the numbers of the calculator come from: the design basis, and nothing typed twice.

A design number is read from the basis by its key. An input of the model
that the basis does not hold as a key is typed once, in
``nv_maser/imaging/_inputs.py``, and a change request asks for its key: one
test here holds the module and the request to the same names. Where a record
states such an input (the conventions and inputs of the chief check c1, the
names of its rows, the library of the imaging panel) a test ties the value to
it; the others (capacitor Q, lead resistance, slice pitch, loss to the
coil) are held by tests of what they do.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import nv_maser.imaging
from nv_maser import basis
from nv_maser.imaging import _inputs, coil_network, head, tissue
from nv_maser.imaging.calculator import Limits, make_grid, noise_density
from nv_maser.imaging.coil import Coil, spiral_coil
from nv_maser.imaging.head import match_capacitors
from nv_maser.imaging.protocol import sequence_optimum

from . import _reference as ref

PACKAGE = Path(nv_maser.imaging.__file__).parent
CHANGE_REQUEST = ref.REPO / "docs/design-basis/change-requests/CR-twin-imaging-core-01.yaml"


# ── limits of the protocol search ─────────────────────────────────────────────


def test_the_limits_of_the_head_are_the_keys_of_the_basis() -> None:
    limits = Limits()

    assert limits.p_peak == basis.requirement("REQ-RFC-008").limit("rf_peak_power_min_W")
    # a protocol plans the share of the limit that the basis allows it (all of it in the first issue)
    share = _inputs.number_or("rf_average_power_protocol_max_fraction", 1.0)
    assert 0.9 <= share <= 1.0
    assert limits.p_avg == basis.requirement("REQ-RFC-011").limit("rf_average_power_limit_W") * share
    assert limits.p_avg == _inputs.average_power_for_protocols_W()
    assert limits.t_pre == basis.value("rx_preamp_noise_temperature_budget_K")
    assert limits.n_tau == basis.value("rf_ringdown_time_constants_count")
    assert limits.t_fix == basis.value("rf_dead_time_fixed_s")
    assert limits.q_periods_min == _inputs.number_or("rf_pulse_q_periods_min_count", 3.0)
    assert limits.k_damp == 1.0, "the first build rings down passively"
    assert limits.n_slices_max == 1, "one frequency per depth station"
    assert Limits(p_avg=0.5).p_avg == 0.5 and Limits(p_avg=0.5).p_peak == limits.p_peak


def test_the_inputs_without_a_key_are_those_of_the_chief_check() -> None:
    """Typed once; the conventions block of c1 and the requirements say the same."""
    conventions = ref.c1()["conventions"]
    limits = Limits()

    assert conventions["derate"] == _inputs.PANEL_DERATING
    assert conventions["derate_after_tank_shape"] == pytest.approx(basis.value("perf_derating_fraction"))
    assert conventions["window"] == "disc 15 mm x 2 mm of muscle on the axis"
    assert head.Head.from_basis().window == (
        basis.value("perf_window_thickness_m") / 2,
        basis.value("perf_window_diameter_m") / 2,
    )
    assert limits.eta_diff == _inputs.DIFFUSION_FACTOR_SNR
    # the first issue states the factor in the text of section 8.1; a later issue records the
    # inputs of its chief check in the results
    recorded = ref.c1().get("inputs", {}).get("DIFFUSION_FACTOR_SNR")
    stated = "diffusion factor 1.3" in (ref.REPO / "docs/design-basis/DESIGN_BASIS.md").read_text(encoding="utf-8")
    assert recorded == _inputs.DIFFUSION_FACTOR_SNR or (recorded is None and stated and limits.eta_diff == 1.3)
    assert limits.ratio90 == 0.5
    assert "half the length" in basis.requirement("REQ-RFC-010").parameter
    assert (limits.t_coil, limits.t_body, limits.te_min) == (300.0, 310.0, 60e-6)


def test_every_input_without_a_key_is_named_in_the_change_request() -> None:
    """The literals of _inputs.py and the change request that asks for their keys list the same names."""
    tree = ast.parse((PACKAGE / "_inputs.py").read_text(encoding="utf-8"))
    typed = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id.isupper()
    }
    request = yaml.safe_load(CHANGE_REQUEST.read_text(encoding="utf-8"))
    asked = {
        name
        for change in request["changes"]
        for name in re.findall(r"`([A-Z][A-Z0-9_]+)`", change["reason"])
    }

    assert typed, "premise: the module types some inputs"
    assert typed == asked, f"only in the code: {typed - asked}; only in the request: {asked - typed}"
    assert request["basis_id"] and request["status"] == "proposed"


def test_the_coil_circuit_and_the_tissue_take_their_inputs_from_the_one_module() -> None:
    """Capacitor Q, lead resistance, tissue conductivity and temperature are typed once, in _inputs.py.

    They are not small: capacitors and leads are 13 to 14 % of the resistance of the coil circuit.
    """
    for coil_class in (Coil, coil_network.CalibratedCoil):
        defaults = {
            name: parameter.default
            for name, parameter in inspect.signature(coil_class.resistances).parameters.items()
        }
        assert defaults["q_cap"] is _inputs.CAPACITOR_Q
        assert defaults["r_lead"] is _inputs.LEAD_RESISTANCE_OHM
        assert defaults["sigma_body"] is _inputs.TISSUE_CONDUCTIVITY_S_PER_M
    search = inspect.signature(sequence_optimum).parameters
    assert search["body_sigma"].default is _inputs.TISSUE_CONDUCTIVITY_S_PER_M
    assert search["temp_k"].default is _inputs.MAGNETISATION_TEMPERATURE_K
    assert inspect.signature(tissue.m0_per_tesla).parameters["temp_k"].default is _inputs.MAGNETISATION_TEMPERATURE_K
    assert tissue.TISSUES["muscle"]["sigma"] is _inputs.TISSUE_CONDUCTIVITY_S_PER_M
    assert search["window"].default == "basis", "the window of the search is read from the basis, not typed"
    assert _inputs.window() == (
        basis.value("perf_window_thickness_m") / 2,
        basis.value("perf_window_diameter_m") / 2,
    )
    # no module of the package types them a second time
    typed = ("2000.0", "0.55", "310.15")  # 0.010 is also a length here; the signatures above hold it
    found = []
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name in ("_inputs.py", "published.py"):
            continue  # the one place; instruments of other people with their own assumptions
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if any(re.search(rf"(?<![\w.]){re.escape(literal)}(?![\w.])", code) for literal in typed):
                found.append(f"{path.name}:{number}: {line.strip()}")
    assert not found, "\n".join(found)
    # what they amount to at the 10 mm station of the first-order coil
    coil = head.rf_coil(head.FIRST_ISSUE)
    f = basis.value("plate_larmor_Hz")[1]
    with_them, without = coil.resistances(f), coil.resistances(f, q_cap=math.inf, r_lead=0.0)
    share = (with_them["R_total"] - without["R_total"]) / with_them["R_total"]
    assert share == pytest.approx(0.135, abs=0.005)
    assert without["Q"] / with_them["Q"] == pytest.approx(1 / (1 - share), rel=1e-9, abs=0)


def test_the_rows_of_section_8_1_are_named_after_the_numbers_they_use() -> None:
    """22 K and 60 W are typed once; the names of the rows and of the c1 results carry the same numbers."""
    variants = head.Head.from_basis().variants()

    assert variants[f"receiver_{_inputs.TABLE_RECEIVER_K:.0f}K"] == dict(t_pre=_inputs.TABLE_RECEIVER_K)
    assert variants[f"peak_power_{_inputs.TABLE_PEAK_POWER_W:.0f}W"] == dict(p_peak=_inputs.TABLE_PEAK_POWER_W)
    assert (_inputs.TABLE_RECEIVER_K, _inputs.TABLE_PEAK_POWER_W) == (22.0, 60.0)
    stored = ref.c1_cassette(ref.first_build())
    assert f"B_one_frequency_passive_jfet_{_inputs.TABLE_RECEIVER_K:.0f}K_snr_rt_s" in stored
    text = (ref.REPO / "docs/design-basis/DESIGN_BASIS.md").read_text(encoding="utf-8")
    assert "22 K" in text and "60 W" in text
    bring_up = basis.value("rf_peak_power_bring_up_W") * 10 ** (-_inputs.BRING_UP_LOSS_TO_COIL_DB / 10)
    assert variants["bring_up_amplifier"] == dict(p_peak=pytest.approx(bring_up, rel=1e-12, abs=0))
    assert 0.97 * basis.value("rf_peak_power_bring_up_W") < bring_up < basis.value("rf_peak_power_bring_up_W")


def test_the_tissue_table_is_the_one_the_panel_computed_with() -> None:
    """No key of the basis holds the tissues; the table is tied to the calculator of the imaging panel.

    Proton density, T1 law, T2, diffusion coefficient and conductivity of every
    tissue are compared with the table in the panel's library, read as text.
    """
    source = (ref.REPO / ref.PANEL / "sslib.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    table = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TISSUES" for t in node.targets)
    )
    assert isinstance(table, ast.Dict)
    panel = {
        ast.literal_eval(name): {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        for name, call in zip(table.keys, table.values)
        if name is not None and isinstance(call, ast.Call)
    }

    assert len(panel) == 6 and panel == tissue.TISSUES
    assert tissue.TISSUES["skin"]["pd"] == 0.65 and tissue.TISSUES["muscle"]["pd"] == 0.80
    assert tissue.FREE_FLUID == dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)
    assert "FREE_FLUID = dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)" in " ".join(
        (ref.REPO / "studies/design_basis/_chief/c1_baseline_head/run.py").read_text(encoding="utf-8").split()
    ) or "free_fluid" in (ref.REPO / ref.PANEL / "s05_capability/run.py").read_text(encoding="utf-8")


def test_no_other_module_of_the_package_types_a_design_number_of_the_head() -> None:
    """The dimensions of plate, coil and stack appear in the code only through their keys."""
    design_numbers = {
        "plate_cube_edge_m", "plate_pitch_m", "plate_face_to_skin_m", "coil_radius_inner_m",
        "coil_radius_outer_m", "coil_wire_centre_to_skin_m", "rf_shield_behind_coil_m",
        "grad_board_behind_skin_m",
    }
    literals = {repr(float(basis.value(key))) for key in design_numbers}
    literals |= {f"{1e3 * float(basis.value(key)):g} * MM" for key in design_numbers}
    found = []
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name in ("published.py", "coil_network.py"):
            continue  # instruments of other people; the stack the network was solved for
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if any(re.search(rf"(?<![\w.]){re.escape(literal)}(?![\w.])", code) for literal in literals):
                found.append(f"{path.name}:{number}: {line.strip()}")
    assert not found, "\n".join(found)


def test_a_key_of_a_later_issue_is_followed_when_it_exists() -> None:
    present = "plate_cube_edge_m"
    absent = "no_such_key_in_any_issue_m"

    assert _inputs.has(present) and not _inputs.has(absent)
    assert _inputs.number_or(present, 99.0) == basis.value(present)
    assert _inputs.number_or(absent, 99.0) == 99.0
    assert _inputs.numbers("plate_depth_m") == basis.value("plate_depth_m")
    with pytest.raises(basis.BasisError, match="must be one number"):
        _inputs.number("plate_depth_m")
    with pytest.raises(basis.BasisError, match="must be a list of numbers"):
        _inputs.numbers(present)


# ── the coil of the head and the method of the chief check ────────────────────


def test_the_method_is_the_one_the_chief_check_in_force_used() -> None:
    """The first issue computed the coil with the panel's first-order formulas; the re-issue
    calibrates it on the eddy-current network and says so in its results."""
    method = head.method_in_force()
    calibrated_in_c1 = "coil_calibration" in ref.c1()

    assert method in (head.FIRST_ISSUE, head.REISSUE)
    assert (method.coil == "network") == calibrated_in_c1
    assert (basis.basis_id() in head.FIRST_ORDER_COIL_ISSUES) == (not calibrated_in_c1)
    assert isinstance(head.rf_coil(), coil_network.CalibratedCoil) == calibrated_in_c1
    with pytest.raises(ValueError, match="unknown coil model"):
        head.rf_coil(dataclasses.replace(method, coil="guess"))


def test_the_coil_is_the_spiral_of_the_basis_in_its_stack() -> None:
    for method in (head.FIRST_ISSUE, head.REISSUE):
        coil = head.rf_coil(method)
        radii = [turn[3] for turn in coil.turns]

        assert len(coil.turns) == basis.value("coil_turns_count")
        assert radii[0] == pytest.approx(basis.value("coil_radius_inner_m"))
        assert radii[-1] == pytest.approx(basis.value("coil_radius_outer_m"))
        assert np.diff(radii) == pytest.approx((radii[-1] - radii[0]) / (len(radii) - 1))
        assert {turn[2] for turn in coil.turns} == {-basis.value("coil_wire_centre_to_skin_m")}
        assert coil.shield_z == pytest.approx(
            -basis.value("coil_wire_centre_to_skin_m") - basis.value("rf_shield_behind_coil_m")
        )
        assert coil.wire == ("solid", basis.value("coil_wire_diameter_m"))


def test_the_package_data_of_the_network_is_the_record_of_the_verification() -> None:
    """Generated, not typed: `python -m nv_maser.imaging.coil_network --write` renews it."""
    assert coil_network.expected_text() == coil_network.DATA.read_text(encoding="utf-8")
    assert coil_network.main(["--check"]) == 0
    stored = coil_network.data()
    assert stored["source"] == coil_network.SOURCE and len(stored["source_sha256"]) == 64
    assert len(stored["stations"]) == 12, "four stations of three cassettes"


def test_the_reference_stack_of_the_network_is_the_one_its_record_was_solved_for() -> None:
    """The filament model at the reference stack reproduces the 'perfect image' B1 of the record."""
    stored = coil_network.data()
    depths = np.array(stored["b1_axis"]["depth_m"])
    filament = coil_network.reference_coil().b1(np.stack([0 * depths, 0 * depths, depths], 1))[:, 2]

    assert filament == pytest.approx(stored["b1_axis"]["perfect_image_T_per_A"], rel=1e-6)


def test_the_calibrated_coil_returns_the_totals_of_the_network_at_its_own_stack() -> None:
    """At the stack the network was solved for, the calibrated coil gives back its R, Q and B1.

    Total resistance and Q at the twelve station frequencies within 1e-3 (the
    tissue and circuit terms are the calculator's own); B1 on the axis within
    1e-6 at the four depths.
    """
    stored = coil_network.data()
    reference = stored["reference"]
    radii = np.linspace(reference["radius_inner_m"], reference["radius_outer_m"], reference["turns"])
    coil = coil_network.CalibratedCoil(
        [(0.0, 0.0, -reference["wire_centre_behind_skin_m"], float(r), 1.0) for r in radii],
        ("solid", reference["wire_diameter_m"]), -reference["foil_front_behind_skin_m"],
    )
    for station in stored["stations"]:
        found = coil.resistances(station["f_Hz"])
        assert found["R_total"] == pytest.approx(station["R_total_ohm"], rel=1e-3)
        assert found["Q"] == pytest.approx(station["Q"], rel=1e-3)
        assert found["L"] == pytest.approx(station["L_H"], rel=1e-9, abs=0)
    depths = np.array(stored["b1_axis"]["depth_m"])
    axis = np.stack([0 * depths, 0 * depths, depths], 1)
    assert coil.b1(axis)[:, 2] == pytest.approx(stored["b1_axis"]["T_per_A"], rel=1e-6)
    assert coil.filament_b1(axis)[:, 2] == pytest.approx(stored["b1_axis"]["perfect_image_T_per_A"], rel=1e-6)
    assert coil.inductance() == pytest.approx(np.mean([s["L_H"] for s in stored["stations"]]), rel=1e-9, abs=0)


def test_the_network_corrects_the_first_order_coil_in_the_direction_the_verification_found() -> None:
    """Resistance 6 to 9 % higher, B1 0.4 to 2.2 % lower, inductance 1 % lower; the skin term unchanged."""
    calibration = coil_network.calibration()
    reference = coil_network.reference_coil()
    stored = coil_network.data()

    # proximity with curvature: 15.0 against 11.2 mohm at 10 mm, as the verification states
    assert calibration.proximity == pytest.approx(1.344, abs=0.003)
    # a foil thinner than a skin depth loses more than thick copper, the more the lower the frequency
    assert np.all(np.diff(calibration.foil) < 0) and np.all(calibration.foil > 1.0)
    first_build = calibration.f_hz <= max(basis.value("plate_larmor_Hz")) * 1.001
    assert np.all((calibration.foil[first_build] > 1.14) & (calibration.foil[first_build] < 1.31))
    assert calibration.skin == pytest.approx(1.0, abs=2e-3), "the exact Bessel solution agrees with the network"
    assert calibration.inductance == pytest.approx(0.989, abs=0.003)
    assert np.all((calibration.b1 < 0.997) & (calibration.b1 > 0.975))
    for station in stored["stations"][::4]:
        first_order = reference.resistances(station["f_Hz"])["R_total"]
        assert 1.05 < station["R_total_ohm"] / first_order < 1.10
    assert coil_network.applies_to(5, 0.009, 0.018, 0.001, 0.0045)
    assert not coil_network.applies_to(10, 0.009, 0.018, 0.001, 0.0045)
    assert not coil_network.applies_to(5, 0.009, 0.018, 0.001, 0.0040)


def test_the_generator_of_the_network_data_reports_a_stale_file(tmp_path, monkeypatch, capsys) -> None:
    stale = tmp_path / "coil_network.yaml"
    stale.write_text("source: something else\n", encoding="utf-8")
    monkeypatch.setattr(coil_network, "DATA", stale)

    assert coil_network.main(["--check"]) == 1
    assert "run with --write" in capsys.readouterr().err
    assert coil_network.main(["--write"]) == 0
    assert stale.read_text(encoding="utf-8") == coil_network.expected_text()
    assert coil_network.main(["--check"]) == 0
    monkeypatch.setattr(coil_network, "_repository", lambda: None)
    assert coil_network.main(["--check"]) == 2


# ── small pieces of the calculator ────────────────────────────────────────────


def test_the_match_presents_fifty_ohm_and_says_when_it_cannot() -> None:
    r, inductance, w0 = 0.105, 0.4965e-6, 2 * np.pi * 2.6965e6
    c_parallel, c_series = match_capacitors(r, w0, inductance)
    tank = 1 / (1j * w0 * c_parallel + 1 / (r + 1j * w0 * inductance))
    seen = tank + 1 / (1j * w0 * c_series)

    assert seen.real == pytest.approx(50.0, rel=1e-9)
    assert abs(seen.imag) < 1e-6
    assert np.isnan(match_capacitors(1.0, 2 * np.pi * 1e5, inductance)).all(), (
        "a coil whose parallel resistance is below 50 ohm cannot be matched with two capacitors"
    )


def test_the_noise_density_is_the_sum_of_three_johnson_sources() -> None:
    resistances = dict(R_total=0.105, R_body=0.001)
    limits = Limits(t_pre=75.0)
    k = 1.380649e-23

    expected = 4 * k * (300.0 * 0.104 + 310.0 * 0.001 + 75.0 * 0.105)
    assert 2.1e-21 < expected < 2.3e-21, "premise: far below the default absolute tolerance of approx"
    assert noise_density(resistances, limits) == pytest.approx(expected, rel=1e-12, abs=0)
    # each source counts with its own temperature
    assert noise_density(dict(R_total=0.105, R_body=0.0), limits) == pytest.approx(
        4 * k * (300.0 + 75.0) * 0.105, rel=1e-12, abs=0
    )
    assert noise_density(resistances, Limits(t_pre=0.0)) == pytest.approx(
        4 * k * (300.0 * 0.104 + 310.0 * 0.001), rel=1e-12, abs=0
    )


def test_the_grid_is_cell_centred_and_a_quadrant_counts_four_times() -> None:
    quarter = make_grid(0.010, half_xy=8e-3, dxy=1e-3, zspan=1e-3, dz=0.25e-3)
    full = make_grid(0.010, half_xy=8e-3, dxy=1e-3, zspan=1e-3, dz=0.25e-3, quadrant=False)

    assert len(full["cols"]) == 4 * len(quarter["cols"])
    assert quarter["area"] == 4 * full["area"] == pytest.approx(4e-6)
    assert quarter["cols"].min() == pytest.approx(0.5e-3) and full["cols"].min() == pytest.approx(-7.5e-3)
    assert quarter["z"][0] == pytest.approx(0.009) and quarter["z"][-1] == pytest.approx(0.011)
    assert make_grid(0.0005)["z"][0] == pytest.approx(0.1e-3), "the grid never reaches into the probe"


def test_the_first_order_coil_of_the_basis_has_the_inductance_the_first_issue_printed() -> None:
    """0.4965 uH: the filament formula with numerically integrated mutuals and the image in the foil."""
    coil = spiral_coil(0.009, 0.018, 5, -0.0012, ("solid", 1e-3), shield_z=-0.0057)

    assert coil.inductance() == pytest.approx(0.4965e-6, rel=1e-3)
