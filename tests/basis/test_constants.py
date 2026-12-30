"""nv_maser.constants: CODATA values checked against scipy, device constants against the basis."""
from __future__ import annotations

import math

import pytest
import scipy.constants as codata

from nv_maser import basis, constants

# Exact since the 2019 definition of the SI: every CODATA set after it agrees.
EXACT = {
    "PLANCK_J_S": "Planck constant",
    "BOLTZMANN_J_PER_K": "Boltzmann constant",
    "ELEMENTARY_CHARGE_C": "elementary charge",
    "SPEED_OF_LIGHT_M_PER_S": "speed of light in vacuum",
    "AVOGADRO_PER_MOL": "Avogadro constant",
}
# Measured. scipy 1.15 and later carry CODATA 2022, older ones CODATA 2018;
# the two sets differ by less than 1e-9 of each of these values.
MEASURED = {
    "VACUUM_PERMEABILITY_H_PER_M": "vacuum mag. permeability",
    "VACUUM_PERMITTIVITY_F_PER_M": "vacuum electric permittivity",
    "BOHR_MAGNETON_J_PER_T": "Bohr magneton",
    "NUCLEAR_MAGNETON_J_PER_T": "nuclear magneton",
}


@pytest.mark.parametrize("name", sorted(EXACT))
def test_exact_constants_are_the_defined_values(name):
    assert getattr(constants, name) == codata.physical_constants[EXACT[name]][0]


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_measured_constants_agree_with_codata(name):
    reference = codata.physical_constants[MEASURED[name]][0]
    assert getattr(constants, name) == pytest.approx(reference, rel=2e-9, abs=0)


def test_derived_constants():
    assert constants.HBAR_J_S == pytest.approx(codata.hbar, rel=1e-15, abs=0)
    assert constants.ELECTRON_G_FACTOR == pytest.approx(
        -codata.physical_constants["electron g factor"][0], rel=1e-12, abs=0
    )
    reference = codata.physical_constants["electron gyromag. ratio in MHz/T"][0] * 1e6
    assert constants.ELECTRON_GAMMA_HZ_PER_T == pytest.approx(reference, rel=2e-9, abs=0)


def test_the_permeability_is_no_longer_four_pi_e_minus_seven():
    """The value of the older constants module is off by 1.6e-10; this one is not."""
    old = 4.0 * math.pi * 1e-7
    assert constants.VACUUM_PERMEABILITY_H_PER_M != old
    assert constants.VACUUM_PERMEABILITY_H_PER_M == pytest.approx(old, rel=1e-9, abs=0)


class TestDeviceConstantsComeFromTheBasis:
    def test_every_name_reads_its_key(self):
        assert constants.BASIS_KEYS, "the table of names is not empty"
        for name, key in constants.BASIS_KEYS.items():
            assert getattr(constants, name) == basis.value(key), (name, key)
            assert key.startswith("const_")

    def test_every_numeric_const_key_is_reachable(self):
        """A key the basis gains later is available by its key before it has a name."""
        table = constants.basis_constants()
        loaded = basis.load()
        expected = {
            key for key, value in loaded.items()
            if key.startswith("const_") and isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        assert set(table) == expected >= set(constants.BASIS_KEYS.values())
        assert all(table[key] == loaded[key] for key in table)

    def test_a_key_that_is_not_one_number_is_refused(self):
        key = next(k for k, v in basis.load().items() if isinstance(v, tuple))
        with pytest.raises(basis.BasisError, match="must be one number"):
            constants._number(key)
        flag = next(k for k, v in basis.load().items() if isinstance(v, bool))
        with pytest.raises(basis.BasisError, match="must be one number"):
            constants._number(flag)


class TestTheBasisConstantsArePhysical:
    """Sanity of the values the basis carries, against CODATA."""

    def test_the_proton_ratio_is_the_codata_value(self):
        reference = codata.physical_constants["proton gyromag. ratio in MHz/T"][0] * 1e6
        assert constants.PROTON_GAMMA_HZ_PER_T == pytest.approx(reference, rel=1e-7, abs=0)

    def test_the_nv_ratio_is_close_to_the_free_electron(self):
        # The NV- g factor is 2.0028 against 2.0023 of the free electron.
        assert constants.NV_GAMMA_HZ_PER_T == pytest.approx(
            constants.ELECTRON_GAMMA_HZ_PER_T, rel=1e-3, abs=0
        )

    def test_the_temperature_coefficient_is_negative(self):
        assert constants.NV_DD_DT_HZ_PER_K < 0
