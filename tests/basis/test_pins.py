"""The pin harness (tests/_pins.py) and its power over the whole registry.

REQ-TWN-008 asks for regression power: a pinned number that changes by 5 %
must turn a test red. The meta-test at the end checks that for every pin
that any test folder declares.
"""
from __future__ import annotations

import numpy as np
import pytest

from nv_maser import basis

from .. import _pins
from .._pins import Pin, PinError, pin


def _pin(**overrides) -> Pin:
    arguments = dict(name="demo.quantity", requirement=("REQ-TWN-008",), compute=lambda: 1.0,
                     rel=0.01, expected=100.0, source="made up for the test")
    arguments.update(overrides)
    return Pin(**arguments)


class TestAPinHoldsOrNot:
    def test_inside_and_outside_a_relative_tolerance(self):
        made = _pin()
        assert made.holds(100.9) and made.holds(99.1) and made.holds(100)
        assert made.failures(101.5) == ["101.5 is not 100.0 within 1"]
        assert not made.holds(98.9)

    def test_absolute_tolerance_and_the_wider_of_the_two(self):
        assert _pin(rel=None, abs=0.5).holds(100.4)
        assert not _pin(rel=None, abs=0.5).holds(100.6)
        both = _pin(rel=0.001, abs=0.5)
        assert both.holds(100.4) and not both.holds(100.6)

    def test_lists_are_compared_entry_by_entry(self):
        made = _pin(expected=(1.0, 2.0, 4.0))
        assert made.holds([1.0, 2.01, 4.0]) and made.holds(np.array([1.0, 2.0, 4.0]))
        assert made.failures((1.0, 2.5, 4.0)) == ["[1] 2.5 is not 2.0 within 0.02"]
        assert made.failures((1.0, 2.0)) == ["2 values against 3 in the reference"]

    def test_nan_and_text_never_hold(self):
        made = _pin()
        assert not made.holds(float("nan")) and not made.holds(float("inf"))
        assert made.failures("100") == ["the quantity '100' is not numeric"]
        assert made.failures(True) == ["the quantity True is not numeric"]
        assert _pin(expected="a").failures(1.0) == ["the reference 'a' is not numeric"]

    def test_the_reference_of_a_basis_key_is_read_when_it_is_needed(self):
        loaded = basis.load()
        number = next(k for k, v in loaded.items() if isinstance(v, float) and v != 0)
        stations = next(k for k, v in loaded.items() if isinstance(v, tuple) and isinstance(v[0], float))
        assert _pin(expected=None, basis_key=number).reference() == loaded[number]
        assert _pin(expected=None, basis_key=stations, index=1).reference() == loaded[stations][1]
        assert _pin(expected=None, basis_key=stations).holds(list(loaded[stations]))


class TestPinPower:
    def test_a_tight_pin_notices_five_per_cent(self):
        assert _pin().surviving_mutants(100.0) == []
        assert _pin(expected=(1.0, 2.0)).surviving_mutants((1.0, 2.0)) == []

    def test_a_loose_pin_does_not(self):
        assert _pin(rel=0.05).surviving_mutants(100.0) == ["all"]
        assert _pin(rel=None, abs=6.0).surviving_mutants(100.0) == ["all"]

    def test_a_pin_on_zero_has_no_power(self):
        assert _pin(expected=0.0, rel=None, abs=1e-9).surviving_mutants(0.0) == ["all"]

    def test_each_entry_of_a_list_is_changed_alone_as_well(self):
        """One entry at zero hides behind the others when only the whole list is scaled."""
        made = _pin(expected=(5.0, 0.0), rel=0.01, abs=1e-9)
        assert made.surviving_mutants((5.0, 0.0)) == ["[1]"]

    def test_a_quantity_that_is_not_a_number_counts_as_a_survivor(self):
        assert _pin().surviving_mutants("text") == ["the quantity is not numeric"]


class TestDeclaringAPin:
    def test_the_decorated_function_is_a_test_that_checks_the_pin(self):
        registry: dict[str, Pin] = {}

        @pin("demo.right", requirement="REQ-TWN-008", expected=2.0, rel=1e-6, source="closed form",
             registry=registry)
        def right():
            return 2.0

        @pin("demo.wrong", requirement=["REQ-TWN-008", "REQ-TWN-003"], expected=2.0, rel=1e-6,
             source="closed form", registry=registry)
        def wrong():
            return 2.2

        assert right() is None
        with pytest.raises(AssertionError) as failure:
            wrong()
        message = str(failure.value)
        assert "pin demo.wrong (REQ-TWN-008, REQ-TWN-003; reference from closed form)" in message
        assert "2.2 is not 2.0" in message
        assert list(registry) == ["demo.right", "demo.wrong"]
        assert right.pin is registry["demo.right"] and right.__name__ == "right"
        assert registry["demo.wrong"].requirement == ("REQ-TWN-008", "REQ-TWN-003")
        assert "demo.right" not in _pins.REGISTRY, "a private registry stays private"

    def test_a_pin_on_a_basis_key_follows_the_basis(self):
        registry: dict[str, Pin] = {}
        loaded = basis.load()
        key = next(k for k, v in loaded.items() if isinstance(v, float) and v != 0)

        @pin("demo.from_basis", requirement="REQ-TWN-001", basis_key=key, rel=1e-9, registry=registry)
        def from_basis():
            return loaded[key]

        from_basis()
        assert registry["demo.from_basis"].reference() == loaded[key]

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            (dict(name="nodots"), "use dotted words"),
            (dict(requirement=()), "name the requirement"),
            (dict(requirement=("TWN-008",)), "name the requirement"),
            (dict(expected=None), "give basis_key or expected"),
            (dict(basis_key="plate_cube_edge_m"), "give basis_key or expected"),
            (dict(source=" "), "needs source="),
            (dict(index=1), "index= picks an entry of a basis key"),
            (dict(rel=None), "give a tolerance"),
            (dict(rel=-0.1), "a tolerance is a finite number"),
            (dict(rel=None, abs=float("inf")), "a tolerance is a finite number"),
            (dict(reads=("C:/somewhere/results.json",)), "reads= takes paths relative to the repository"),
            (dict(reads=("../other/results.json",)), "reads= takes paths relative to the repository"),
            (dict(reads="studies/x/results.json"), "reads= takes a list of paths"),
        ],
    )
    def test_a_pin_that_could_hold_nothing_is_refused(self, arguments, message):
        made = _pin(**arguments)
        with pytest.raises(PinError, match=message):
            _pins._declare({}, made, "f")

    def test_one_name_is_one_pin(self):
        registry: dict[str, Pin] = {}

        def declare():
            @pin("demo.same", requirement="REQ-TWN-008", expected=1.0, rel=1e-3, source="x", registry=registry)
            def quantity():
                return 1.0

            return quantity

        declare()
        declare()  # the same function again: a module imported twice
        with pytest.raises(PinError, match="declared twice"):
            @pin("demo.same", requirement="REQ-TWN-008", expected=1.0, rel=1e-3, source="x", registry=registry)
            def another():
                return 1.0


    def test_a_pinned_function_takes_no_fixture(self):
        """It is also called outside pytest (the meta-test, the S23 record); with a
        fixture it failed there with a TypeError about an unexpected argument."""
        with pytest.raises(PinError, match="demo.fixture: a pinned function takes no arguments"):
            @pin("demo.fixture", requirement="REQ-TWN-008", expected=1.0, rel=1e-3, source="x", registry={})
            def quantity(tmp_path):
                return 1.0

    def test_the_files_a_quantity_is_read_from_are_declared(self):
        registry: dict[str, Pin] = {}

        @pin("demo.from_file", requirement="REQ-TWN-008", expected=1.0, rel=1e-3, source="x",
             reads=["studies/a/results.json"], registry=registry)
        def quantity():
            return 1.0

        assert registry["demo.from_file"].reads == ("studies/a/results.json",)
        assert _pin().reads == ()


class TestFindingThePins:
    """The registry was found by the text "@pin(" at the start of a line, so a pin
    declared as "@_pins.pin(" was missed by load_all, by S23 and by the meta-test."""

    def test_every_test_module_that_uses_the_harness_is_found(self, tmp_path):
        files = {
            "tests/test_plain.py": "from tests._pins import pin\n\n@pin('a.b', requirement='REQ-TWN-008')\ndef test_x(): ...\n",
            "tests/sub/test_qualified.py": "from .. import _pins\n\n@_pins.pin('a.c', requirement='REQ-TWN-008')\ndef test_y(): ...\n",
            "tests/sub/test_alias.py": "from tests import _pins as harness\n\nheld = harness.pin('a.d')\n",
            "tests/test_other.py": "def test_z():\n    assert 'pinned' and 'pin(' != 'spins'\n",
            "tests/helper_pins.py": "from tests import _pins\n",
            "src/test_not_a_test.py": "from tests import _pins\n",
        }
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        assert list(_pins._pin_modules(tmp_path)) == [
            "tests.sub.test_alias", "tests.sub.test_qualified", "tests.test_plain",
        ]

    def test_the_modules_of_this_repository(self):
        found = list(_pins._pin_modules(_pins.REPO))
        assert "tests.basis.test_basis_pins" in found and found == sorted(found)


# ── the registry of the whole test suite ─────────────────────────────────────


@pytest.fixture(scope="module")
def registry() -> dict[str, Pin]:
    return _pins.load_all()


@pytest.fixture(scope="module")
def evaluated(registry):
    return _pins.evaluate(registry)


def test_pins_are_declared_and_found(registry):
    assert registry, "no test module declares a pin"
    modules = {made.module for made in registry.values()}
    assert all(module.startswith("tests.") for module in modules), modules
    assert list(registry) == sorted(registry)


def test_every_pin_names_requirements_and_keys_that_the_basis_has(registry):
    loaded = basis.load()
    for name, made in registry.items():
        unknown = [r for r in made.requirement if r not in loaded.requirements]
        assert not unknown, f"pin {name} names {unknown}, which the basis does not have"
        if made.basis_key is not None:
            assert made.basis_key in loaded, f"pin {name} names the key {made.basis_key}"


def test_every_file_a_pin_reads_is_a_file_of_the_repository(registry):
    for name, made in registry.items():
        missing = [path for path in made.reads if not (_pins.REPO / path).is_file()]
        assert not missing, f"pin {name} reads {missing}"
    assert any(made.reads for made in registry.values()), "the pins on c1 read its results.json"


def test_the_pin_on_the_snr_table_is_tighter_than_the_requirement_it_names(registry):
    """REQ-TWN-005 asks for the c1 table within 1 %; the pin on that table allowed 1.5 %,
    so a drift of 1.3 % would have passed."""
    import re

    stated = re.search(r"within (\d+(?:\.\d+)?) %", basis.requirement("REQ-TWN-005").value)
    asked = float(stated.group(1)) / 100 if stated else 0.01  # the basis has no key for it yet
    made = registry["c1.snr_per_root_second_model"]
    assert "REQ-TWN-005" in made.requirement
    assert made.rel is not None and made.rel < asked and made.abs is None


def test_every_pin_holds(evaluated):
    failing = {row["name"]: row["failures"] for row in evaluated if row["failures"]}
    assert not failing


def test_no_five_per_cent_mutant_survives_any_pin(evaluated):
    """The pin-power meta-test (REQ-TWN-008)."""
    survivors = {row["name"]: row["surviving_mutants"] for row in evaluated if row["surviving_mutants"]}
    assert not survivors, (
        "these pins do not notice a +5 % change of their quantity (tolerance too wide, or a "
        f"reference at zero): {survivors}"
    )
    assert len(evaluated) > 0
