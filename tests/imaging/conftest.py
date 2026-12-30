"""A comparison of this folder means the tolerance it states.

``pytest.approx`` keeps an absolute tolerance of 1e-12 beside the relative
one unless ``abs=`` is given. The quantities here are in SI units: a noise
density of 2e-21 V2/Hz or a tissue-loss integral of 1e-22 equals zero within
it, and a field of 40 uT "to 1e-12" is only held to 2e-8. Here such a
comparison is an error; it states ``abs=0``, or an absolute tolerance that
fits. (The rule is in CONTRIBUTING.md.)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

DEFAULT_REL, DEFAULT_ABS = 1e-6, 1e-12
_approx = pytest.approx


def numbers(expected: Any) -> list[float]:
    """Every number in what ``pytest.approx`` was given: a scalar, a sequence, an array or a mapping."""
    if isinstance(expected, dict):
        expected = list(expected.values())
    if isinstance(expected, (list, tuple)):
        return [number for item in expected for number in numbers(item)]
    if expected is None or isinstance(expected, (str, bool)):
        return []
    return [float(abs(value)) for value in np.asarray(expected).ravel()]


def strict_approx(expected: Any, rel: Any = None, abs: Any = None, nan_ok: bool = False) -> Any:
    """``pytest.approx`` that refuses to let its default absolute tolerance decide."""
    __tracebackhide__ = True
    if abs is None:
        stated = DEFAULT_REL if rel is None else rel
        small = [value for value in numbers(expected) if value > 0 and stated * value < DEFAULT_ABS]
        if small:
            pytest.fail(
                f"pytest.approx({min(small):.3g}, rel={stated:g}) accepts an error of 1e-12, "
                f"{DEFAULT_ABS / min(small):.3g} of the value: pass abs=0 (and rel=...)"
            )
    return _approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)


@pytest.fixture(autouse=True)
def _stated_tolerances_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pytest, "approx", strict_approx)
