"""The pin harness: headline numbers held by tests, each traceable to a requirement.

A number that matters is pinned. The test returns the quantity as the code
computes it; the decorator says what it must equal and how closely::

    from tests._pins import pin        # in a test folder: from .._pins import pin

    @pin("constants.nv_crossing_field_T", requirement="REQ-TWN-003",
         basis_key="const_nv_ground_state_crossing_T", rel=1e-4)
    def test_the_crossing_field_is_d_over_gamma():
        return constants.NV_ZERO_FIELD_SPLITTING_HZ / constants.NV_GAMMA_HZ_PER_T

* The reference is a key of the design basis wherever one exists (``index=``
  picks one entry of a list), so a re-issued basis moves the pin with it.
  Only where the basis has no key may the reference be typed in, with
  ``expected=`` and ``source=`` saying where the number comes from.
* ``rel`` and ``abs`` are the tolerance; a value passes if it is within
  either. Every pin names the requirement it serves.
* The function takes no arguments, so no fixtures: the meta-test and the
  regression record (S23) call it outside pytest. A quantity that is read
  from a file names that file with ``reads=`` (paths relative to the
  repository); S23 hashes them, so its record is stale when one changes.
* A pin must have power: the meta-test in ``tests/basis/test_pins.py`` scales
  every pinned quantity by +5 % and demands that its pin fails. A pin on a
  zero, or with a tolerance of 5 % or more, does not survive that.

Each work package declares its pins in its own test folder; this module
holds the mechanism and nothing else.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from nv_maser import basis

from ._repo_files import repo_files

REPO = Path(__file__).resolve().parent.parent

#: The change of a pinned quantity that every pin must notice.
MUTATION = 1.05
_REQUIREMENT = re.compile(r"REQ-[A-Z]{3}-\d{3}")
_NAME = re.compile(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)+")
#: A test module uses the harness when it imports it, under whatever name.
_USES_THE_HARNESS = re.compile(r"^\s*(?:from|import)\s[^#\n]*\b_pins\b", flags=re.M)


class PinError(ValueError):
    """A pin is declared in a way that could not hold anything."""


def _numbers(value: Any) -> list[float] | None:
    """*value* as a flat list of numbers; None when it is not numeric."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        flat: list[float] = []
        for item in value:
            part = _numbers(item)
            if part is None:
                return None
            flat.extend(part)
        return flat
    return None


@dataclass(frozen=True)
class Pin:
    name: str
    requirement: tuple[str, ...]
    compute: Callable[[], Any]
    rel: float | None = None
    abs: float | None = None
    basis_key: str | None = None
    index: int | None = None
    expected: Any = None
    source: str = ""
    module: str = ""
    reads: tuple[str, ...] = ()
    """Files the quantity is read from, relative to the repository."""

    def reference(self) -> Any:
        """What the quantity must equal: the value of the basis key, or the typed reference."""
        if self.basis_key is None:
            return self.expected
        value = basis.value(self.basis_key)
        return value[self.index] if self.index is not None else value  # type: ignore[index]

    def failures(self, value: Any) -> list[str]:
        """Why *value* does not meet the pin; empty when it does."""
        got, wanted = _numbers(value), _numbers(self.reference())
        if wanted is None:
            return [f"the reference {self.reference()!r} is not numeric"]
        if got is None:
            return [f"the quantity {value!r} is not numeric"]
        if len(got) != len(wanted):
            return [f"{len(got)} values against {len(wanted)} in the reference"]
        problems = []
        for position, (a, b) in enumerate(zip(got, wanted)):
            allowed = max((self.rel or 0.0) * abs(b), self.abs or 0.0)
            if not abs(a - b) <= allowed:  # also false for nan and inf
                where = f"[{position}] " if len(wanted) > 1 else ""
                problems.append(f"{where}{a!r} is not {b!r} within {allowed:.3g}")
        return problems

    def holds(self, value: Any) -> bool:
        return not self.failures(value)

    def surviving_mutants(self, value: Any) -> list[str]:
        """The +5 % changes of *value* that the pin does not notice.

        The whole quantity is scaled, and for a list also each entry alone.
        """
        numbers = _numbers(value)
        if numbers is None:
            return ["the quantity is not numeric"]
        mutants = {"all": [x * MUTATION for x in numbers]}
        if len(numbers) > 1:
            for position in range(len(numbers)):
                changed = list(numbers)
                changed[position] *= MUTATION
                mutants[f"[{position}]"] = changed
        return [label for label, mutant in mutants.items() if self.holds(mutant)]


REGISTRY: dict[str, Pin] = {}


def _declare(registry: dict[str, Pin], made: Pin, qualname: str) -> None:
    if not _NAME.fullmatch(made.name):
        raise PinError(f"pin name {made.name!r}: use dotted words, such as 'plate.b0_on_axis_T'")
    if not made.requirement or not all(_REQUIREMENT.fullmatch(r) for r in made.requirement):
        raise PinError(f"pin {made.name}: name the requirement it serves (REQ-XXX-nnn)")
    if (made.basis_key is None) == (made.expected is None):
        raise PinError(f"pin {made.name}: give basis_key or expected, one of the two")
    if made.basis_key is None and not made.source.strip():
        raise PinError(f"pin {made.name}: a typed reference needs source= saying where it is from")
    if made.index is not None and made.basis_key is None:
        raise PinError(f"pin {made.name}: index= picks an entry of a basis key")
    if made.rel is None and made.abs is None:
        raise PinError(f"pin {made.name}: give a tolerance, rel= or abs=")
    if any(t is not None and not (t >= 0 and math.isfinite(t)) for t in (made.rel, made.abs)):
        raise PinError(f"pin {made.name}: a tolerance is a finite number, zero or more")
    if not isinstance(made.reads, tuple) or not all(isinstance(path, str) for path in made.reads):
        raise PinError(f"pin {made.name}: reads= takes a list of paths")
    for path in made.reads:
        if "\\" in path or ":" in path or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise PinError(f"pin {made.name}: reads= takes paths relative to the repository, not {path!r}")
    known = registry.get(made.name)
    if known is not None and (known.module, getattr(known.compute, "__qualname__", "")) != (made.module, qualname):
        raise PinError(f"pin {made.name} is declared twice: in {known.module} and in {made.module}")
    registry[made.name] = made


def pin(
    name: str,
    *,
    requirement: str | Sequence[str],
    rel: float | None = None,
    abs: float | None = None,  # noqa: A002  (the word pytest.approx uses)
    basis_key: str | None = None,
    index: int | None = None,
    expected: Any = None,
    source: str = "",
    reads: Sequence[str] = (),
    registry: dict[str, Pin] | None = None,
) -> Callable[[Callable[[], Any]], Callable[[], None]]:
    """Turn a function that returns a quantity into a test that pins it."""
    requirements = (requirement,) if isinstance(requirement, str) else tuple(requirement)

    def decorate(function: Callable[[], Any]) -> Callable[[], None]:
        if inspect.signature(function).parameters:
            raise PinError(
                f"pin {name}: a pinned function takes no arguments, so no fixtures: "
                "it is also called outside pytest"
            )
        made = Pin(
            name=name, requirement=requirements, compute=function, rel=rel, abs=abs,
            basis_key=basis_key, index=index, expected=expected, source=source,
            module=function.__module__,
            reads=reads if isinstance(reads, str) else tuple(reads),  # type: ignore[arg-type]
        )
        _declare(REGISTRY if registry is None else registry, made, function.__qualname__)

        @functools.wraps(function)
        def test() -> None:
            failures = made.failures(function())
            where = f"basis key {basis_key}" if basis_key else f"reference from {source}"
            assert not failures, f"pin {name} ({', '.join(requirements)}; {where}): " + "; ".join(failures)

        test.pin = made  # type: ignore[attr-defined]
        return test

    return decorate


def _pin_modules(root: Path) -> Iterator[str]:
    """Dotted names of the test modules that use the harness.

    Found by their import of this module, so that a pin declared as
    ``@_pins.pin(...)`` or under another name is not missed.
    """
    for name in repo_files(root, ".py"):
        path = Path(name)
        if path.parts[0] != "tests" or not path.name.startswith("test_"):
            continue
        if _USES_THE_HARNESS.search((root / name).read_text(encoding="utf-8")):
            yield ".".join(path.with_suffix("").parts)


def load_all(root: Path | None = None) -> dict[str, Pin]:
    """Import every test module that declares a pin and return the registry.

    pytest imports only the modules it was asked to run; the meta-test and
    the regression record (S23) need all of them.
    """
    root = root if root is not None else REPO
    for module in _pin_modules(root):
        importlib.import_module(module)
    return dict(sorted(REGISTRY.items()))


def evaluate(registry: dict[str, Pin]) -> list[dict[str, Any]]:
    """Compute every pinned quantity once: does the pin hold, and which mutants survive."""
    rows = []
    for name, made in registry.items():
        value = made.compute()
        rows.append(
            dict(
                name=name, requirement=list(made.requirement), basis_key=made.basis_key,
                index=made.index, source=made.source, module=made.module, reads=list(made.reads),
                rel=made.rel, abs=made.abs, value=_numbers(value), reference=_numbers(made.reference()),
                failures=made.failures(value), surviving_mutants=made.surviving_mutants(value),
            )
        )
    return rows
