"""Validation of the solvers of the imaging calculator against closed forms and independent methods.

This is the validation table of the imaging panel (its study s01, memo
section 4.2) as tests: every solver that carries a number of the head is held
against something that does not share its code. The error found is stated in
each test; the thresholds are those of the acceptance of the package.
"""
from __future__ import annotations

import math

import magpylib as magpy
import numpy as np
import pytest
from scipy import special

from nv_maser import constants
from nv_maser.imaging import cpmg, tank_shape, tissue
from nv_maser.imaging._const import GAMMA, GAMMA_BAR, MU0, RHO_CU
from nv_maser.imaging.coil import Coil, figure8_coil, loop_fields, spiral_coil, wire_skin_prox

from . import _reference as ref

MM = 1e-3


# ── constants and magnetisation ───────────────────────────────────────────────


def test_the_constants_are_those_of_the_package_and_of_the_basis() -> None:
    assert GAMMA_BAR == constants.PROTON_GAMMA_HZ_PER_T
    assert GAMMA == pytest.approx(2.6752218708e8, rel=2e-8), "CODATA 2022, as the panel ran"
    assert MU0 == constants.VACUUM_PERMEABILITY_H_PER_M


def test_the_equilibrium_magnetisation_is_the_curie_law() -> None:
    """Water at 37 C: 6.64e28 protons per m3, 3.086e-3 A/m per tesla (panel record: V1)."""
    stored = ref.panel("s01_validate")["V1_m0"]

    assert tissue.proton_density_water(37.0) == pytest.approx(stored["n_h_per_m3"], rel=1e-12, abs=0)
    assert tissue.m0_per_tesla(310.15) == pytest.approx(stored["m0_per_tesla_water_310K"], rel=1e-7)
    # independent arithmetic: n mu^2 / (k T) with mu = gamma hbar / 2
    mu = GAMMA * constants.HBAR_J_S / 2
    expected = tissue.proton_density_water(37.0) * mu**2 / (constants.BOLTZMANN_J_PER_K * 310.15)
    assert tissue.m0_per_tesla(310.15) == pytest.approx(expected, rel=1e-12, abs=0)
    assert tissue.m0_per_tesla(300.0, n_h=1e28) == pytest.approx(1e28 * mu**2 / (constants.BOLTZMANN_J_PER_K * 300.0))


def test_tissue_t1_follows_the_power_law_and_water_is_constant() -> None:
    a, b = tissue.TISSUES["muscle"]["t1_ab"]

    assert tissue.tissue_t1("muscle", 0.0633) == pytest.approx(a * (GAMMA_BAR * 0.0633) ** b)
    assert tissue.tissue_t1("water", 0.05) == tissue.tissue_t1("water", 1.5) == 3.0
    assert tissue.tissue_t1("muscle", 0.07) > tissue.tissue_t1("muscle", 0.05)


def test_the_train_decay_combines_relaxation_and_diffusion() -> None:
    muscle = tissue.TISSUES["muscle"]
    grad, te, b0 = 1.18, 434e-6, 0.0633
    diffusion = (GAMMA * grad * te) ** 2 * muscle["d"] / 12

    no_mixing = tissue.train_decay_s("muscle", grad, te, b0, 0.0, eta=1.0)
    assert 1 / no_mixing == pytest.approx(1 / muscle["t2"] + diffusion)
    assert tissue.train_decay_s("muscle", 0.0, te, b0, 1.0) == pytest.approx(tissue.tissue_t1("muscle", b0))
    fluid = tissue.train_decay_s("free_fluid", grad, te, b0, 0.0, eta=1.0)
    assert 1 / fluid == pytest.approx(1 / 0.5 + (GAMMA * grad * te) ** 2 * 2.7e-9 / 12)
    assert fluid > no_mixing


# ── loop field ────────────────────────────────────────────────────────────────


def test_the_loop_field_is_the_closed_form_on_the_axis() -> None:
    """Acceptance: against the closed form to 1e-8. Found: 4e-16."""
    a = 0.015
    z = np.linspace(1e-3, 0.05, 9)
    on_axis = loop_fields(np.stack([0 * z, 0 * z, z], 1), a, (0, 0, 0))[:, 2]

    assert on_axis == pytest.approx(MU0 * a * a / (2 * (a * a + z * z) ** 1.5), rel=1e-12, abs=0)


def test_the_loop_field_off_the_axis_agrees_with_an_independent_code_and_with_its_potential() -> None:
    """Against magpylib (6.6e-14) and against the curl of the vector potential (3.3e-9)."""
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.03, 0.03, (4000, 3))
    pts[:, 2] += 0.04
    a, centre = 0.015, (0.002, -0.001, 0.0)
    b, _ = loop_fields(pts, a, centre, want_a=True)
    other = magpy.current.Circle(current=1.0, diameter=2 * a, position=centre).getB(pts)

    assert np.max(np.linalg.norm(b - other, axis=1) / np.linalg.norm(other, axis=1)) < 1e-12

    h = 1e-6
    p0 = pts[:400]

    def potential(p):
        return loop_fields(p, a, centre, want_a=True)[1]

    curl = np.stack(
        [
            -(potential(p0 + [0, 0, h])[:, 1] - potential(p0 - [0, 0, h])[:, 1]) / (2 * h),
            (potential(p0 + [0, 0, h])[:, 0] - potential(p0 - [0, 0, h])[:, 0]) / (2 * h),
            (potential(p0 + [h, 0, 0])[:, 1] - potential(p0 - [h, 0, 0])[:, 1]) / (2 * h)
            - (potential(p0 + [0, h, 0])[:, 0] - potential(p0 - [0, h, 0])[:, 0]) / (2 * h),
        ],
        1,
    )
    assert np.max(np.linalg.norm(curl - b[:400], axis=1) / np.linalg.norm(b[:400], axis=1)) < 1e-8


def test_a_current_scales_the_loop_field() -> None:
    point = np.array([[0.004, 0.002, 0.01]])

    assert loop_fields(point, 0.01, (0, 0, 0), current=2.5) == pytest.approx(
        2.5 * loop_fields(point, 0.01, (0, 0, 0))
    )


# ── block field ───────────────────────────────────────────────────────────────


def test_the_block_field_on_the_axis_is_the_closed_form() -> None:
    """A block polarised along its axis: magpylib against the arctangent formula. Found: 4e-16."""
    br, la, lb, lc = 1.45, 0.05, 0.05, 0.05333
    z = np.array([5, 10, 15, 20]) * MM + 4.5 * MM
    block = magpy.magnet.Cuboid(polarization=(0, 0, br), dimension=(la, lb, lc), position=(0, 0, -lc / 2))
    field = block.getB(np.stack([0 * z, 0 * z, z], 1))[:, 2]

    def on_axis(d: float) -> float:
        def f(t: float) -> float:
            return math.atan(la * lb / (2 * t * math.sqrt(4 * t * t + la * la + lb * lb)))

        return br / math.pi * (f(d) - f(d + lc))

    assert field == pytest.approx([on_axis(d) for d in z], rel=1e-12, abs=0)


# ── conductor losses ──────────────────────────────────────────────────────────


def test_the_round_wire_has_its_low_and_high_frequency_limits() -> None:
    """DC resistance and the quartic proximity law at 100 Hz; skin-depth laws at 50 MHz (within 1 %)."""
    d = 1e-3
    r_low, d_low, delta_low = wire_skin_prox(d, 100.0)
    r_high, d_high, delta_high = wire_skin_prox(d, 50e6)

    assert r_low == pytest.approx(RHO_CU / (np.pi * 0.25e-6), rel=1e-5)
    assert d_low == pytest.approx((0.5e-3 / delta_low) ** 4 / 4, rel=1e-5)
    assert r_high == pytest.approx(RHO_CU / (np.pi * d * delta_high), rel=0.01)
    assert d_high == pytest.approx(0.5e-3 / delta_high, rel=0.01)
    assert delta_high == pytest.approx(math.sqrt(RHO_CU / (math.pi * 50e6 * MU0)))


@pytest.mark.parametrize(("spacing", "tolerance"), [(3.0, 0.01), (5.0, 0.002)])
def test_the_proximity_of_two_wires_is_the_exact_result(spacing: float, tolerance: float) -> None:
    """Two parallel wires with opposite currents, strong skin effect.

    Exact: ``R / R_isolated = 1 / sqrt(1 - (d / s)^2)``. Acceptance: within
    1 % at a spacing of 3 diameters. Found: 0.63 % at 3, 0.12 % at 5.
    """
    d = 1e-3
    pair = Coil([(0, 0, 0, 0.5, 1.0), (0, 0, spacing * d, 0.5, -1.0)], ("solid", d))
    r_skin, r_prox = pair.r_conductor(20e6)

    assert 1 + r_prox / r_skin == pytest.approx(1 / math.sqrt(1 - 1 / spacing**2), rel=tolerance)


def test_the_first_order_proximity_model_is_low_for_close_wires() -> None:
    """The limit of the model, stated: at 1.5 diameters it gives 1.22 where the exact result is 1.34.

    The turns of the head are 2.25 diameters apart; the second verification
    found its proximity loss 34 % low, which is why the re-issued chief check
    calibrates the coil on a solved network.
    """
    d = 1e-3
    pair = Coil([(0, 0, 0, 0.5, 1.0), (0, 0, 1.5 * d, 0.5, -1.0)], ("solid", d))
    r_skin, r_prox = pair.r_conductor(20e6)
    exact = 1 / math.sqrt(1 - 1 / 1.5**2)

    assert 0.88 < (1 + r_prox / r_skin) / exact < 0.93


# ── tissue loss ───────────────────────────────────────────────────────────────


def test_the_tissue_loss_of_a_small_loop_is_the_dipole_result() -> None:
    """Integral of |A|^2 over a half space against ``(mu0 m / 4)^2 pi / (2 h)`` per unit moment. Found: 0.8 %."""
    a, h = 0.002, 0.02
    numeric = Coil([(0, 0, -h, a, 1.0)], ("solid", 0.2e-3)).body_integral(0.0)

    assert numeric == pytest.approx((MU0 * a * a / 4) ** 2 * np.pi / (2 * h), rel=0.015, abs=0)


def test_the_tissue_loss_of_a_loop_on_the_surface_tends_to_the_literature_value() -> None:
    """``R_body = c sigma mu0^2 w^2 a^3`` with c -> 1/3 as the lift-off goes to zero. Found: 0.324 at 0.2 mm."""
    def coefficient(lift: float) -> float:
        loop = Coil([(0, 0, -lift, 0.015, 1.0)], ("solid", 1e-3))
        return loop.body_integral(0.0) / (MU0**2 * 0.015**3)

    values = [coefficient(lift) for lift in (0.2e-3, 1e-3, 3e-3)]

    assert values[0] == pytest.approx(1 / 3, rel=0.04)
    assert values[0] > values[1] > values[2] > 0.2


# ── inductance ────────────────────────────────────────────────────────────────


def test_the_mutual_inductance_is_the_neumann_integral() -> None:
    """A pair of loops that are not coaxial, against a brute-force Neumann double sum. Found: 2e-16."""
    rw = 0.5e-3
    pair = Coil([(0, 0, 0, 0.015, 1.0), (0.004, 0, 0.004, 0.012, 1.0)], ("solid", 1e-3))
    n = 2000
    ph = (np.arange(n) + 0.5) * 2 * np.pi / n
    p1 = np.stack([0.015 * np.cos(ph), 0.015 * np.sin(ph), 0 * ph], 1)
    t1 = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], 1) * (2 * np.pi * 0.015 / n)
    p2 = np.stack([0.004 + 0.012 * np.cos(ph), 0.012 * np.sin(ph), 0 * ph + 0.004], 1)
    t2 = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], 1) * (2 * np.pi * 0.012 / n)
    dist = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2)
    mutual = MU0 / (4 * np.pi) * float(np.sum((t1 @ t2.T) / dist))
    expected = (
        MU0 * 0.015 * (math.log(8 * 0.015 / rw) - 2)
        + MU0 * 0.012 * (math.log(8 * 0.012 / rw) - 2)
        + 2 * mutual
    )

    assert pair.inductance() == pytest.approx(expected, rel=1e-9, abs=0)
    assert pair.inductance() == pair.inductance(), "the cached value is returned"


def test_the_mutual_inductance_of_coaxial_loops_is_maxwells_formula() -> None:
    a1, a2, d = 0.015, 0.012, 0.004
    k2 = 4 * a1 * a2 / ((a1 + a2) ** 2 + d * d)
    k = math.sqrt(k2)
    maxwell = MU0 * math.sqrt(a1 * a2) * ((2 / k - k) * special.ellipk(k2) - (2 / k) * special.ellipe(k2))
    one = Coil([(0, 0, 0, a1, 1.0)], ("solid", 1e-3)).inductance()
    two = Coil([(0, 0, d, a2, 1.0)], ("solid", 1e-3)).inductance()
    both = Coil([(0, 0, 0, a1, 1.0), (0, 0, d, a2, 1.0)], ("solid", 1e-3)).inductance()

    assert (both - one - two) / 2 == pytest.approx(maxwell, rel=1e-6, abs=0)


def test_a_shield_plane_is_an_image_coil() -> None:
    """The field of a coil over a perfect conductor is that of the coil and its mirror image."""
    coil = spiral_coil(0.009, 0.018, 5, -0.0012, ("solid", 1e-3), shield_z=-0.0057)
    free = spiral_coil(0.009, 0.018, 5, -0.0012, ("solid", 1e-3))
    image = spiral_coil(0.009, 0.018, 5, 2 * -0.0057 + 0.0012, ("solid", 1e-3), sign=-1.0)
    points = np.array([[0.0, 0.0, 0.01], [0.004, -0.003, 0.02]])

    assert coil.b1(points) == pytest.approx(free.b1(points) + image.b1(points), rel=1e-12, abs=0)
    assert len(coil.loops()) == 10 and len(coil.loops(images=False)) == 5
    assert coil.inductance() < free.inductance(), "the image lowers the inductance"
    assert free.r_shield(2.7e6) == 0.0 and coil.r_shield(2.7e6) > 0.0
    # the normal field vanishes on the plane
    on_plane = np.array([[0.003, 0.002, -0.0057], [0.012, 0.0, -0.0057]])
    assert np.abs(coil.b1(on_plane)[:, 2]).max() < 1e-12 * np.abs(free.b1(on_plane)[:, 2]).max() + 1e-18


def test_a_figure_of_eight_has_its_field_along_the_line_of_its_lobes() -> None:
    coil = figure8_coil(0.004, 0.010, 5, -0.0012)
    field = coil.b1(np.array([[0.0, 0.0, 0.01]]))[0]

    assert abs(field[0]) > 1e-6
    assert abs(field[2]) < 1e-12 * abs(field[0]) and abs(field[1]) < 1e-12 * abs(field[0])
    assert len(coil.turns) == 10


def test_a_single_turn_spiral_sits_at_the_mean_radius() -> None:
    assert spiral_coil(0.01, 0.02, 1, 0.0).turns == [(0.0, 0.0, 0.0, 0.015, 1.0)]


def test_litz_wire_has_strand_and_bundle_terms() -> None:
    """A bundle of 195 strands of 63 um: the strand part is 1 / 195 of one strand's resistance."""
    radii = (0.047, 0.049, 0.051, 0.053)
    litz = Coil([(0, 0, 0, r, 1.0) for r in radii], ("litz", 195, 63.3e-6, 1.0e-3))
    r_strand, r_prox = litz.r_conductor(2.67e6)
    length = sum(2 * np.pi * r for r in radii)

    assert r_strand == pytest.approx(length * wire_skin_prox(63.3e-6, 2.67e6)[0] / 195, rel=1e-12, abs=0)
    assert r_prox > r_strand, "at 2.67 MHz the proximity loss inside the bundle dominates"
    assert litz._wire_radius() == 0.5e-3


def test_the_sar_factor_is_bounded_by_the_point_maximum() -> None:
    coil = spiral_coil(0.009, 0.018, 5, -0.0012, ("solid", 1e-3), shield_z=-0.0057)
    averaged, peak = coil.sar_10g_factor(step=1e-3)

    assert 0 < averaged < peak
    assert coil.sar_10g_factor(step=1e-3) == (averaged, peak), "the cached value is returned"


def test_the_sar_factor_averages_over_a_cube_of_ten_grams() -> None:
    """10 g of tissue at 1050 kg/m3 is a cube of 21.2 mm; a cube of 1 g (9.8 mm) averages far less away.

    The largest mean of |A|^2 over such a cube is found here by moving a cube
    of 21 cells of 1 mm through the same points; with 10 cells (1 g) the
    result is more than twice as large.
    """
    coil = spiral_coil(0.009, 0.018, 5, -0.0012, ("solid", 1e-3), shield_z=-0.0057)
    step = 1e-3
    averaged, peak = coil.sar_10g_factor(step=step)
    side = (0.010 / 1050.0) ** (1 / 3)
    assert side == pytest.approx(21.2e-3, abs=0.05e-3)
    across = np.arange(-(0.018 + 0.012) + step / 2, 0.018 + 0.012, step)
    deep = (np.arange(30) + 0.5) * step
    gx, gy, gz = np.meshgrid(across, across, deep, indexing="ij")
    a2 = np.sum(coil.a_vec(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)) ** 2, axis=1).reshape(gx.shape)
    assert a2.max() == pytest.approx(peak, rel=1e-12, abs=0)

    def largest_mean(cells: int) -> float:
        padded = np.pad(a2, cells)  # nothing outside the points: the tissue ends there, as in the model
        total = np.cumsum(np.cumsum(np.cumsum(padded, 0), 1), 2)
        total = np.pad(total, ((1, 0), (1, 0), (1, 0)))
        n = cells
        box = (
            total[n:, n:, n:] - total[:-n, n:, n:] - total[n:, :-n, n:] - total[n:, n:, :-n]
            + total[:-n, :-n, n:] + total[:-n, n:, :-n] + total[n:, :-n, :-n] - total[:-n, :-n, :-n]
        )
        return float(box.max()) / n**3

    assert averaged == pytest.approx(largest_mean(round(side / step)), rel=1e-9, abs=0)
    assert largest_mean(10) > 2 * averaged


# ── CPMG response ─────────────────────────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize("b1_scale", [0.7, 1.0, 1.3])
def test_the_explicit_bloch_train_agrees_with_the_cpmg_table(b1_scale: float) -> None:
    """Echoes 11 to 40 of an explicit train of 200,001 isochromats against the asymptotic table.

    Acceptance: within 0.5 %. Found: -0.46 % at nominal B1, +0.19 % and
    +0.28 % at 0.7 and 1.3 of it.
    """
    offsets = np.linspace(-10, 10, 200001)
    d, s, table, _ = cpmg.cpmg_table()
    column = int(round(b1_scale / (s[1] - s[0])))
    asymptote = float(np.trapezoid(-table[:, column].imag, d))
    echoes = cpmg.bloch_cpmg(offsets, np.full_like(offsets, b1_scale), 40, te_t180=8.0)
    in_phase = np.trapezoid(-echoes.imag, offsets, axis=1)

    assert s[column] == pytest.approx(b1_scale)
    assert in_phase[10:].mean() == pytest.approx(asymptote, rel=0.005)
    if b1_scale == 1.0:
        assert asymptote / 2.0 == pytest.approx(1.1965, rel=1e-4), "effective bandwidth x t180"
        quadrature = np.trapezoid(echoes.real, offsets, axis=1)
        assert np.max(np.abs(quadrature)) < 0.06 * asymptote


def test_relaxation_in_the_explicit_train_decays_the_echoes() -> None:
    offsets = np.linspace(-3, 3, 2001)
    plain = cpmg.bloch_cpmg(offsets, np.ones_like(offsets), 12, te_t180=8.0)
    relaxing = cpmg.bloch_cpmg(offsets, np.ones_like(offsets), 12, te_t180=8.0, r1=0.002, r2=0.01)
    ratio = np.trapezoid(-relaxing.imag, offsets, axis=1) / np.trapezoid(-plain.imag, offsets, axis=1)

    assert np.all(np.diff(ratio) < 0)
    assert 0.3 < ratio[-1] < math.exp(-0.002 * 8 * 12)


def test_the_table_lookup_is_the_asymptote_and_zero_outside() -> None:
    delta = np.array([0.0, 0.37, -2.1, 25.0])
    s = np.array([1.0, 0.83, 1.4, 1.0])
    direct, direct_nz2 = cpmg.cpmg_asymptote(delta, s)
    looked_up, nz2 = cpmg.table_lookup(delta, s)

    assert looked_up[:3] == pytest.approx(direct[:3], abs=5e-3)
    assert nz2[:3] == pytest.approx(direct_nz2[:3], abs=5e-3)
    assert looked_up[3] == 0 and nz2[3] == 0, "outside the table: no signal"
    assert abs(direct[0] - (-1j)) < 1e-9, "on resonance at nominal B1 the echo is -y, full"
    assert cpmg.cpmg_table() is cpmg.cpmg_table(), "computed once"


@pytest.mark.slow
def test_diffusion_in_a_gradient_decays_as_the_closed_form() -> None:
    """Ideal pulses: every isochromat decays as ``exp(-n TE (gamma G TE)^2 D / 12)``.

    Acceptance: within 1 %. Found: -0.69 % (Strang splitting with 6 steps per
    interval).
    """
    t180, te, grad, diffusivity = 20e-6, 240e-6, 6.0, 2.2e-9
    amplitudes, _ = cpmg.cpmg_diffusion(grad, diffusivity, t180, te, 60, hard=True)
    fitted = -np.polyfit(np.arange(1, 61) * te, np.log(amplitudes), 1)[0]

    assert fitted == pytest.approx((GAMMA * grad * te) ** 2 * diffusivity / 12, rel=0.01)


@pytest.mark.slow
def test_without_diffusion_the_slice_integral_is_the_table_value() -> None:
    """Finite pulses in a uniform gradient, no diffusion: the slice-integrated echo is 1.197 / t180 wide. Found: +0.47 %."""
    t180, te, grad = 20e-6, 240e-6, 6.0
    amplitudes, half_width = cpmg.cpmg_diffusion(grad, 0.0, t180, te, 40)
    d, _, table, _ = cpmg.cpmg_table()
    integral = float(np.trapezoid(-table[:, 40].imag, d))

    assert amplitudes[10:].mean() == pytest.approx(integral / (2 * t180) / (GAMMA_BAR * grad), rel=0.006)
    assert half_width == pytest.approx(9.0 / (2 * t180) / (GAMMA_BAR * grad))


@pytest.mark.slow
def test_finite_pulses_lose_more_to_diffusion_than_the_on_resonance_law() -> None:
    """Early in the train the off-resonance paths decay faster: the factor on the rate is above 1.

    The protocol search uses 1.3 (imaging memo); found here 1.39 for the first
    part of a train at TE = 6 t180 with weak B1 at 0.8 of nominal giving more.
    """
    t180, te, grad, diffusivity = 20e-6, 120e-6, 6.0, 2.2e-9
    rate = (GAMMA * grad * te) ** 2 * diffusivity / 12
    echoes = 400
    with_d, _ = cpmg.cpmg_diffusion(grad, diffusivity, t180, te, echoes, n_z=2048)
    without, _ = cpmg.cpmg_diffusion(grad, 0.0, t180, te, echoes, n_z=2048)
    weak, _ = cpmg.cpmg_diffusion(grad, diffusivity, t180, te, echoes, b1_scale=0.8, n_z=2048)
    weak_0, _ = cpmg.cpmg_diffusion(grad, 0.0, t180, te, echoes, b1_scale=0.8, n_z=2048)
    n = np.arange(1, echoes + 1)

    def factor(ratio):
        chosen = (n >= 4) & (ratio > 0.7)
        return -np.polyfit(n[chosen] * te, np.log(ratio[chosen]), 1)[0] / rate

    assert 1.2 < factor(with_d / without) < 1.6
    assert factor(weak / weak_0) > factor(with_d / without)


# ── tank-shaped pulses ────────────────────────────────────────────────────────


def test_the_stepped_pulse_integration_reproduces_rectangular_pulses() -> None:
    """With no time constant the stepped model is the closed propagator: echo energy within 4e-5."""
    stepped, library = tank_shape.rectangular_response(), tank_shape.library_response()

    assert np.sum(np.abs(stepped) ** 2) == pytest.approx(np.sum(np.abs(library) ** 2), rel=1e-4)
    assert np.sum(-stepped.imag) == pytest.approx(np.sum(-library.imag), rel=1e-4)
    assert tank_shape.fwhm(stepped) == pytest.approx(tank_shape.fwhm(library), rel=0.02)


def test_the_envelope_of_a_tank_shaped_pulse_keeps_its_area() -> None:
    t = (np.arange(4000) + 0.5) * 0.001
    rounded = tank_shape.envelope(t, 1.0, 0.2)

    assert tank_shape.envelope(t, 1.0, 0.0).sum() * 0.001 == pytest.approx(1.0)
    assert rounded.sum() * 0.001 == pytest.approx(1.0, rel=1e-3), "a first-order tank keeps the pulse area"
    assert rounded.max() == pytest.approx(1 - math.exp(-5.0), rel=1e-2)


def test_the_tank_shape_factor_is_that_of_the_panel_study() -> None:
    """The four operating points of the panel's study s10 (6-along plate, matched transmitter)."""
    stored = ref.panel("s10_tank_transient")["designs"]["T_plate_6x8x1_half_inch_N52_x"]
    for row in stored.values():
        case = row["cases"]["matched_source_tx_QL=Q/2"]
        factor, width = tank_shape.tank_factor(
            row["f0_MHz"] * 1e6, row["Q"], row["t180_us"] * 1e-6, 75.0, q_tx_over_q=0.5
        )
        assert factor == pytest.approx(case["snr_relative"], rel=1e-4)
        assert width == pytest.approx(case["slice_fwhm_relative"], rel=1e-4)
        assert 0.7 < factor < 1.0 and width < 1.0


def test_an_unloaded_tank_on_transmit_costs_more_than_a_matched_one() -> None:
    """The reason for the loaded Q of the basis: Q on transmit rounds the pulses twice as long."""
    f0, q, t180 = 2.6965e6, 80.06, 14.55e-6
    matched, _ = tank_shape.tank_factor(f0, q, t180, 75.0)
    unloaded, _ = tank_shape.tank_factor(f0, q, t180, 75.0, q_tx_over_q=1.0)
    white = tank_shape.relative_to_rectangular(0.0, t180, f0, 0.0, 75.0)

    assert unloaded < matched < 1.0
    assert 0.10 < 1 - unloaded / matched < 0.20
    # rectangular pulses and white noise are the reference: the re-calibrated delay can only
    # equal or beat the nominal one (found: 0.3 % better), and the slice keeps its width
    assert 1.0 <= white[0] < 1.005 and white[1] == pytest.approx(1.0, abs=0.02)
