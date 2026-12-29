"""Every test asserts something, and none is switched off (REQ-TWN-008).

The audit of 2026-12-28 found tests that could not fail: six without any
assertion, four whose assertions sat under an ``if`` that was never true, and
two that called ``pytest.skip`` on every run. This file reads the whole suite
with ``ast`` and holds three rules:

1. Every test function contains an assertion: an ``assert`` statement,
   ``pytest.raises``, ``pytest.warns``, ``pytest.deprecated_call``,
   ``pytest.fail``, or a call of something named ``assert...`` (a helper
   ``assert_close(...)``, ``mock.assert_called_once()``,
   ``np.testing.assert_allclose``). ``pytest.approx`` alone does not count:
   a comparison that is not asserted checks nothing.
2. No test is skipped unconditionally: no ``skip`` mark on a test, a class
   or a module, and no ``pytest.skip(...)`` as a plain statement of a test.
   ``skipif`` marks and ``pytest.importorskip`` (a missing optional
   dependency) are not skips in this sense.
3. A test does not decide at run time to skip itself. A ``pytest.skip``
   call under a condition is how the two always-skipping tests were written:
   the condition was a property of the model, and it was always true. A test
   asserts its premise instead. The exceptions, which depend on the machine
   and not on the code, are listed in ``ALLOWED_RUNTIME_SKIPS``.

What ``ast`` cannot see is an assertion under a condition that never holds.
The tests the audit named were repaired by hand; rule 3 removes the most
common way to write a new one.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# pytest functions that fail the test when their expectation is not met.
_PYTEST_ASSERTIONS = {"raises", "warns", "deprecated_call", "fail"}

# test id -> why a skip decided at run time is right there. Strict: an entry
# whose test no longer skips at run time fails.
ALLOWED_RUNTIME_SKIPS = {
    "tests/test_repo_files.py::TestInAGitCheckout::test_the_walk_would_find_every_tracked_file_here": (
        "compares with git's own list; an unpacked source archive has none"
    ),
}


@dataclasses.dataclass(frozen=True)
class Scan:
    tests: list[str]
    without_assertion: list[str]
    skipped_unconditionally: list[str]
    runtime_skips: list[str]


def _called_name(node: ast.Call) -> tuple[str, str]:
    """(owner, name) of the called function: ``pytest.raises`` -> ("pytest", "raises")."""
    func = node.func
    if isinstance(func, ast.Attribute):
        owner = func.value.id if isinstance(func.value, ast.Name) else ""
        return owner, func.attr
    if isinstance(func, ast.Name):
        return "", func.id
    return "", ""


def _is_assertion(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Call):
        owner, name = _called_name(node)
        if name.lstrip("_").startswith("assert"):
            return True
        return owner == "pytest" and name in _PYTEST_ASSERTIONS
    return False


def _is_skip_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _called_name(node) == ("pytest", "skip")


def _is_skip_mark(node: ast.AST) -> bool:
    """``pytest.mark.skip``, ``pytest.mark.skip(...)`` or ``unittest.skip(...)``."""
    target = node.func if isinstance(node, ast.Call) else node
    return isinstance(target, ast.Attribute) and target.attr == "skip"


def _module_is_skipped(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            marks = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            if any(_is_skip_mark(mark) for mark in marks):
                return True
        if isinstance(node, ast.Expr) and _is_skip_call(node.value):
            return True
    return False


def scan_source(text: str, name: str) -> Scan:
    """The test functions of one file and what is wrong with them."""
    tree = ast.parse(text)
    scan = Scan([], [], [], [])
    module_skipped = _module_is_skipped(tree)

    def visit(body: list[ast.stmt], prefix: str, skipped: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(
                    node.body,
                    f"{prefix}::{node.name}",
                    skipped or any(_is_skip_mark(d) for d in node.decorator_list),
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name.startswith("test")
            ):
                test_id = f"{prefix}::{node.name}"
                scan.tests.append(test_id)
                inside = [inner for stmt in node.body for inner in ast.walk(stmt)]
                if not any(_is_assertion(inner) for inner in inside):
                    scan.without_assertion.append(test_id)
                plain_skip = any(
                    isinstance(stmt, ast.Expr) and _is_skip_call(stmt.value) for stmt in node.body
                )
                if skipped or plain_skip or any(_is_skip_mark(d) for d in node.decorator_list):
                    scan.skipped_unconditionally.append(test_id)
                elif any(_is_skip_call(inner) for inner in inside):
                    scan.runtime_skips.append(test_id)

    visit(tree.body, name, module_skipped)
    return scan


def scan_suite(repo: Path = REPO) -> Scan:
    total = Scan([], [], [], [])
    for path in sorted((repo / "tests").rglob("test_*.py")):
        if "__pycache__" in path.parts:
            continue
        one = scan_source(path.read_text(encoding="utf-8"), path.relative_to(repo).as_posix())
        for field in dataclasses.fields(Scan):
            getattr(total, field.name).extend(getattr(one, field.name))
    return total


# ── The suite ─────────────────────────────────────────────────────────────────


def test_the_whole_suite_is_scanned() -> None:
    scan = scan_suite()
    assert len(scan.tests) > 2500, "expected to find the test functions of tests/"
    assert f"tests/{Path(__file__).name}::test_the_whole_suite_is_scanned" in scan.tests
    assert any(test.startswith("tests/known_legacy/") for test in scan.tests)


def test_every_test_function_asserts() -> None:
    without = scan_suite().without_assertion
    assert not without, "tests that cannot fail:\n" + "\n".join(without)


def test_no_test_is_skipped_unconditionally() -> None:
    skipped = scan_suite().skipped_unconditionally
    assert not skipped, "tests that never run:\n" + "\n".join(skipped)


def test_a_test_skips_itself_only_for_a_listed_reason() -> None:
    found = set(scan_suite().runtime_skips)
    unlisted = sorted(found - set(ALLOWED_RUNTIME_SKIPS))
    assert not unlisted, (
        "assert the premise instead of skipping when it does not hold:\n" + "\n".join(unlisted)
    )
    stale = sorted(set(ALLOWED_RUNTIME_SKIPS) - found)
    assert not stale, f"no longer skip at run time; remove from ALLOWED_RUNTIME_SKIPS: {stale}"
    assert all(reason.strip() for reason in ALLOWED_RUNTIME_SKIPS.values())


# ── The scanner ───────────────────────────────────────────────────────────────

SAMPLE = '''
import numpy as np
import pytest
import unittest

pytest.importorskip("numpy")


def helper_without_assertion():
    return 1


def test_assert_statement():
    assert helper_without_assertion() == 1


def test_no_assertion():
    helper_without_assertion()


def test_approx_alone_checks_nothing():
    helper_without_assertion() == pytest.approx(1)


def test_raises():
    with pytest.raises(ValueError):
        int("x")


def test_warns_and_fail():
    with pytest.warns(UserWarning):
        pass
    pytest.fail("never")


def test_numpy_helper():
    np.testing.assert_allclose(1.0, 1.0)


def test_mock_method(mock):
    mock.assert_called_once()


def test_own_helper():
    _assert_shape(3)


def test_assertion_in_a_loop_and_a_nested_function():
    def check(value):
        assert value
    for value in (1, 2):
        check(value)


def test_dependency_skip_is_allowed():
    pytest.importorskip("scipy")
    assert True


@pytest.mark.skipif(True, reason="platform")
def test_conditional_mark_is_allowed():
    assert True


@pytest.mark.skip(reason="later")
def test_skip_mark():
    assert True


@pytest.mark.skip
def test_bare_skip_mark():
    assert True


@unittest.skip("later")
def test_unittest_skip():
    assert True


def test_plain_skip_statement():
    pytest.skip("always")
    assert True


def test_skip_under_a_condition(value):
    if value > 1:
        pytest.skip("premise does not hold")
    assert value


class TestGroup:
    def test_method_without_assertion(self):
        helper_without_assertion()

    def test_method(self):
        assert True


@pytest.mark.skip(reason="whole class")
class TestSkippedGroup:
    def test_inside(self):
        assert True


class Helper:
    def test_not_collected(self):
        pass
'''


def test_scanner_finds_tests_without_assertion() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.without_assertion == [
        "tests/test_sample.py::test_no_assertion",
        "tests/test_sample.py::test_approx_alone_checks_nothing",
        "tests/test_sample.py::TestGroup::test_method_without_assertion",
    ]


def test_scanner_finds_unconditional_skips() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.skipped_unconditionally == [
        "tests/test_sample.py::test_skip_mark",
        "tests/test_sample.py::test_bare_skip_mark",
        "tests/test_sample.py::test_unittest_skip",
        "tests/test_sample.py::test_plain_skip_statement",
        "tests/test_sample.py::TestSkippedGroup::test_inside",
    ]


def test_scanner_finds_skips_decided_at_run_time() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.runtime_skips == ["tests/test_sample.py::test_skip_under_a_condition"]


def test_scanner_collects_what_pytest_collects() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert len(scan.tests) == 19
    assert "tests/test_sample.py::Helper::test_not_collected" not in scan.tests


def test_scanner_sees_a_module_that_is_skipped_as_a_whole() -> None:
    for line in (
        'pytestmark = pytest.mark.skip(reason="x")',
        'pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="x")]',
        'pytest.skip("x", allow_module_level=True)',
    ):
        scan = scan_source(f"import pytest\n{line}\n\ndef test_a():\n    assert True\n", "t.py")
        assert scan.skipped_unconditionally == ["t.py::test_a"], line
    kept = scan_source(
        "import pytest\npytestmark = pytest.mark.skipif(False, reason='x')\n\n"
        "def test_a():\n    assert True\n",
        "t.py",
    )
    assert kept.skipped_unconditionally == []
