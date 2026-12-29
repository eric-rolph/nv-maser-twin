"""Every test asserts something, and none is switched off (REQ-TWN-008).

The audit of 2026-12-28 found tests that could not fail: six without any
assertion, four whose assertions sat under an ``if`` that was never true, and
two that called ``pytest.skip`` on every run. This file reads the whole suite
with ``ast`` and holds three rules:

1. Every test function contains an assertion that can run: an ``assert``
   statement, ``pytest.raises``, ``pytest.warns``, ``pytest.deprecated_call``,
   ``pytest.fail``, or a call of something named ``assert...`` (a helper
   ``assert_close(...)``, ``mock.assert_called_once()``,
   ``np.testing.assert_allclose``). ``pytest.approx`` alone does not count:
   a comparison that is not asserted checks nothing. Nor does an assertion
   that cannot run: after ``return`` or ``raise`` in its block, under
   ``if False``, or in a nested function that nothing calls. A test under a
   decorator of ``ASSERTING_DECORATORS`` asserts through the decorator.
2. No test is skipped unconditionally: no ``skip`` mark on a test, a class,
   a module or a parameter, no ``skipif`` whose condition is a constant, no
   ``pytest.skip(...)`` or ``raise SkipTest`` as a plain statement of a test.
   ``skipif`` with a computed condition and ``pytest.importorskip`` (a missing
   optional dependency) are not skips in this sense. A condition written as a
   string cannot be read here and is refused like a constant.
3. A test does not decide at run time to skip itself. A ``pytest.skip``
   call under a condition is how the two always-skipping tests were written:
   the condition was a property of the model, and it was always true. A test
   asserts its premise instead. The exceptions depend on the machine or on a
   data file that is generated elsewhere, not on the code under test, and
   are listed in ``ALLOWED_RUNTIME_SKIPS``.

Names are resolved through the imports of the file (``from pytest import
skip``, ``import pytest as pt``), and tests defined under a module-level
``if``, ``try`` or ``with`` are read like pytest collects them.

What ``ast`` cannot see is an assertion under a condition that never holds,
or a skip mark that reaches a test through a variable. The tests the audit
named were repaired by hand; rule 3 removes the most common way to write a
new one.
"""
from __future__ import annotations

import ast
import dataclasses
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# pytest functions that fail the test when their expectation is not met.
_PYTEST_ASSERTIONS = {"raises", "warns", "deprecated_call", "fail"}

# Decorators that turn a function returning a value into a test that asserts
# on it -> the file that defines them. ``pin`` compares the returned value
# with a key of the design basis within a declared tolerance.
ASSERTING_DECORATORS = {"pin": "tests/_pins.py"}

# test id -> why a skip decided at run time is right there. Strict: an entry
# whose test no longer skips at run time fails. An entry whose file is not in
# the tree is not checked (packages of one wave add files in any order).
ALLOWED_RUNTIME_SKIPS = {
    "tests/test_repo_files.py::TestInAGitCheckout::test_the_walk_would_find_every_tracked_file_here": (
        "compares with git's own list; an unpacked source archive has none"
    ),
    "tests/basis/test_loader.py::TestRequirementLimits::test_a_requirement_without_keys_says_so_instead_of_guessing": (
        "needs a requirement without keys in the generated design basis; a later basis may have none"
    ),
    "tests/results/test_committed_records.py::TestTheRunnerOfS22::test_the_rows_of_the_record_follow_from_the_chief_results_and_the_basis": (
        "judges the committed S22 record; a record for an earlier issue of the design basis is re-run, not judged"
    ),
    "tests/imaging/test_export.py::test_the_exports_are_what_the_model_gives_for_the_basis_in_force": (
        "judges the committed exports of the imaging head; exports for an earlier issue of the design basis "
        "are written again by the step that re-issues it, not judged"
    ),
}


@dataclasses.dataclass(frozen=True)
class Scan:
    tests: list[str]
    without_assertion: list[str]
    skipped_unconditionally: list[str]
    runtime_skips: list[str]


@dataclasses.dataclass(frozen=True)
class _Names:
    """How one file calls pytest: aliases of the module and names imported from it."""

    modules: frozenset[str]
    functions: dict[str, str]  # local name -> name in pytest or unittest

    @classmethod
    def of(cls, tree: ast.Module) -> _Names:
        modules = {"pytest"}
        functions: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(a.asname or a.name for a in node.names if a.name == "pytest")
            elif isinstance(node, ast.ImportFrom) and node.module in ("pytest", "unittest"):
                functions.update({a.asname or a.name: a.name for a in node.names})
        return cls(frozenset(modules), functions)

    def called(self, node: ast.Call) -> tuple[str, str]:
        """(owner, name) of the called function: ``pytest.raises`` -> ("pytest", "raises")."""
        func = node.func
        if isinstance(func, ast.Attribute):
            owner = func.value.id if isinstance(func.value, ast.Name) else ""
            return ("pytest" if owner in self.modules else owner), func.attr
        if isinstance(func, ast.Name):
            if func.id in self.functions:
                return "pytest", self.functions[func.id]
            return "", func.id
        return "", ""

    def is_assertion(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            owner, name = self.called(node)
            if name.lstrip("_").startswith("assert"):
                return True
            return owner == "pytest" and name in _PYTEST_ASSERTIONS
        return False

    def is_skip(self, node: ast.AST) -> bool:
        """``pytest.skip(...)`` or ``raise SkipTest`` (also ``pytest.skip.Exception``)."""
        if isinstance(node, ast.Call):
            return self.called(node) == ("pytest", "skip")
        if isinstance(node, ast.Raise) and node.exc is not None:
            raised = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(raised, ast.Name):
                return self.functions.get(raised.id, raised.id) == "SkipTest"
            if isinstance(raised, ast.Attribute):
                return raised.attr == "SkipTest" or (
                    raised.attr == "Exception"
                    and isinstance(raised.value, ast.Attribute)
                    and raised.value.attr == "skip"
                )
        return False

    def skips_always(self, mark: ast.AST) -> bool:
        """A ``skip`` mark, or ``skipif`` with a constant or string condition."""
        target = mark.func if isinstance(mark, ast.Call) else mark
        if isinstance(target, ast.Attribute):
            name = target.attr
        elif isinstance(target, ast.Name):
            name = self.functions.get(target.id, "")
        else:
            return False
        if name == "skip":
            return True
        if name == "skipif" and isinstance(mark, ast.Call):
            conditions = list(mark.args[:1]) + [
                k.value for k in mark.keywords if k.arg == "condition"
            ]
            return any(
                isinstance(c, ast.Constant) and (isinstance(c.value, str) or bool(c.value))
                for c in conditions
            )
        return False

    def marks_skip_always(self, decorators: list[ast.expr]) -> bool:
        """Also inside the decorator: ``pytest.param(..., marks=pytest.mark.skip)``."""
        return any(self.skips_always(node) for d in decorators for node in ast.walk(d))

    def asserts_by_decorator(self, decorators: list[ast.expr]) -> bool:
        for decorator in decorators:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
            if name in ASSERTING_DECORATORS:
                return True
        return False


def _blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """The statement lists directly inside a compound statement."""
    for _, value in ast.iter_fields(node):
        if not isinstance(value, list):
            continue
        if value and isinstance(value[0], ast.stmt):
            yield value
        for item in value:
            if isinstance(item, (ast.ExceptHandler, ast.match_case)):
                yield item.body


def _live(stmts: list[ast.stmt], test: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *stmts* that can run when the test function *test* runs.

    Left out: what follows ``return``, ``raise``, ``continue`` or ``break``
    in its block, the dead branch of a constant condition, and a nested
    function whose name is used nowhere outside itself.
    """
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            own = {id(node) for node in ast.walk(stmt)}
            used = any(
                isinstance(node, ast.Name) and node.id == stmt.name and id(node) not in own
                for node in ast.walk(test)
            )
            if used:
                yield from _live(stmt.body, test)
            continue
        if isinstance(stmt, (ast.If, ast.While)) and isinstance(stmt.test, ast.Constant):
            yield from _live(stmt.body if stmt.test.value else stmt.orelse, test)
            continue
        yield stmt
        for _, value in ast.iter_fields(stmt):
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, ast.AST) and not isinstance(
                    item, (ast.stmt, ast.ExceptHandler, ast.match_case)
                ):
                    yield from ast.walk(item)  # expressions, with-items, patterns
        for block in _blocks(stmt):
            yield from _live(block, test)
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            return


def _module_is_skipped(tree: ast.Module, names: _Names) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            marks = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            if any(names.skips_always(mark) for mark in marks):
                return True
        if isinstance(node, ast.Expr) and names.is_skip(node.value):
            return True
    return False


def scan_source(text: str, name: str) -> Scan:
    """The test functions of one file and what is wrong with them."""
    tree = ast.parse(text)
    names = _Names.of(tree)
    scan = Scan([], [], [], [])

    def visit(body: list[ast.stmt], prefix: str, skipped: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(
                    node.body,
                    f"{prefix}::{node.name}",
                    skipped or names.marks_skip_always(node.decorator_list),
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("test"):
                    continue
                test_id = f"{prefix}::{node.name}"
                scan.tests.append(test_id)
                asserts = names.asserts_by_decorator(node.decorator_list) or any(
                    names.is_assertion(inner) for inner in _live(node.body, node)
                )
                if not asserts:
                    scan.without_assertion.append(test_id)
                plain_skip = any(
                    names.is_skip(stmt.value if isinstance(stmt, ast.Expr) else stmt)
                    for stmt in node.body
                )
                if skipped or plain_skip or names.marks_skip_always(node.decorator_list):
                    scan.skipped_unconditionally.append(test_id)
                elif any(names.is_skip(inner) for stmt in node.body for inner in ast.walk(stmt)):
                    scan.runtime_skips.append(test_id)
            elif not isinstance(node, ast.ClassDef):
                # pytest collects what a module-level if, try or with defines.
                for block in _blocks(node):
                    visit(block, prefix, skipped)

    visit(tree.body, name, _module_is_skipped(tree, names))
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
    # A floor, not a count: the suite shrinks while the legacy stacks are deleted (2,318 test
    # functions after the old imaging stack left in wave 2) and grows with the new namespaces.
    assert len(scan.tests) > 2000, "expected to find the test functions of tests/"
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
    stale = stale_runtime_skips(ALLOWED_RUNTIME_SKIPS, found, REPO)
    assert not stale, f"no longer skip at run time; remove from ALLOWED_RUNTIME_SKIPS: {stale}"
    assert all(reason.strip() for reason in ALLOWED_RUNTIME_SKIPS.values())
    assert "tests/test_repo_files.py" in {test.split("::")[0] for test in found}


def stale_runtime_skips(allowed: dict[str, str], found: set[str], repo: Path) -> list[str]:
    """Listed tests whose file is in the tree and which do not skip at run time."""
    return sorted(
        test for test in set(allowed) - found if (repo / test.split("::")[0]).is_file()
    )


def test_a_listed_skip_is_stale_when_its_file_is_there_and_the_test_does_not_skip(
    tmp_path: Path,
) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_here.py").write_text("", encoding="utf-8")
    allowed = {
        "tests/test_here.py::test_skips": "x",
        "tests/test_here.py::test_no_longer_skips": "x",
        "tests/test_of_another_package.py::test_skips": "x",
    }
    found = {"tests/test_here.py::test_skips"}
    assert stale_runtime_skips(allowed, found, tmp_path) == [
        "tests/test_here.py::test_no_longer_skips"
    ]


def test_an_asserting_decorator_asserts() -> None:
    """A decorator is trusted to assert only if its definition does.

    The file of a decorator may not be in the tree yet (it arrives with the
    package that owns it); then there is nothing to read and no test uses it.
    """
    assert ASSERTING_DECORATORS == {"pin": "tests/_pins.py"}
    hollow = []
    for decorator, home in ASSERTING_DECORATORS.items():
        path = REPO / home
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == decorator
        ]
        if not any(isinstance(n, ast.Assert) for d in definitions for n in ast.walk(d)):
            hollow.append(f"{home}: {decorator} holds no assert statement")
    assert not hollow, hollow
    users = [
        path.relative_to(REPO).as_posix()
        for path in sorted((REPO / "tests").rglob("test_*.py"))
        for decorator, home in ASSERTING_DECORATORS.items()
        if path != Path(__file__).resolve()  # the sample below is text, not a test
        and f"@{decorator}(" in path.read_text(encoding="utf-8")
        and not (REPO / home).is_file()
    ]
    assert not users, f"use a decorator whose definition is not in the tree: {users}"


# ── The scanner ───────────────────────────────────────────────────────────────

SAMPLE = '''
import sys
import unittest

import numpy as np
import pytest
from pytest import raises, skip as leave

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


def test_imported_raises():
    with raises(ValueError):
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


def test_assertion_in_a_nested_function_that_nothing_calls():
    def check(value):
        assert value
        check(value)


def test_assertion_under_a_false_constant():
    if False:
        assert helper_without_assertion() == 2
    while 0:
        assert False


def test_assertion_after_return():
    return
    assert helper_without_assertion() == 2


def test_assertion_in_the_live_branch_of_a_constant():
    if True:
        assert helper_without_assertion() == 1


def test_assertion_in_a_handler():
    try:
        int("x")
    except ValueError as error:
        assert "x" in str(error)


@pin("sample.value", requirement="REQ-TWN-008", basis_key="some_key", rel=1e-3)
def test_pinned_by_its_decorator():
    return helper_without_assertion()


def test_dependency_skip_is_allowed():
    pytest.importorskip("scipy")
    assert True


def test_dependency_skip_is_no_assertion():
    pytest.importorskip("scipy")


@pytest.mark.skipif(sys.platform == "win32", reason="platform")
def test_conditional_mark_is_allowed():
    assert True


@pytest.mark.skipif(False, reason="never skips")
def test_false_constant_condition_never_skips():
    assert True


@pytest.mark.skipif(True, reason="always")
def test_constant_condition():
    assert True


@pytest.mark.skipif("sys.platform == 'win32'", reason="cannot be read")
def test_string_condition():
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


@pytest.mark.parametrize("value", [1, pytest.param(2, marks=pytest.mark.skip(reason="later"))])
def test_skipped_parameter(value):
    assert value


def test_plain_skip_statement():
    pytest.skip("always")
    assert True


def test_imported_skip_statement():
    leave("always")
    assert True


def test_raised_skip():
    raise unittest.SkipTest("always")
    assert True


def test_skip_under_a_condition(value):
    if value > 1:
        pytest.skip("premise does not hold")
    assert value


def test_skip_under_a_condition_and_nothing_else(value):
    if value > 1:
        leave("premise does not hold")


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


if sys.version_info >= (3, 10):
    def test_under_a_module_level_if():
        helper_without_assertion()
else:
    def test_in_the_other_branch():
        assert True

try:
    import scipy
except ImportError:
    def test_in_a_module_level_handler():
        pytest.skip("always")
'''


def test_scanner_finds_tests_without_assertion() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.without_assertion == [
        "tests/test_sample.py::test_no_assertion",
        "tests/test_sample.py::test_approx_alone_checks_nothing",
        "tests/test_sample.py::test_assertion_in_a_nested_function_that_nothing_calls",
        "tests/test_sample.py::test_assertion_under_a_false_constant",
        "tests/test_sample.py::test_assertion_after_return",
        "tests/test_sample.py::test_dependency_skip_is_no_assertion",
        "tests/test_sample.py::test_raised_skip",
        "tests/test_sample.py::test_skip_under_a_condition_and_nothing_else",
        "tests/test_sample.py::TestGroup::test_method_without_assertion",
        "tests/test_sample.py::test_under_a_module_level_if",
        "tests/test_sample.py::test_in_a_module_level_handler",
    ]


def test_scanner_finds_unconditional_skips() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.skipped_unconditionally == [
        "tests/test_sample.py::test_constant_condition",
        "tests/test_sample.py::test_string_condition",
        "tests/test_sample.py::test_skip_mark",
        "tests/test_sample.py::test_bare_skip_mark",
        "tests/test_sample.py::test_unittest_skip",
        "tests/test_sample.py::test_skipped_parameter",
        "tests/test_sample.py::test_plain_skip_statement",
        "tests/test_sample.py::test_imported_skip_statement",
        "tests/test_sample.py::test_raised_skip",
        "tests/test_sample.py::TestSkippedGroup::test_inside",
        "tests/test_sample.py::test_in_a_module_level_handler",
    ]


def test_scanner_finds_skips_decided_at_run_time() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert scan.runtime_skips == [
        "tests/test_sample.py::test_skip_under_a_condition",
        "tests/test_sample.py::test_skip_under_a_condition_and_nothing_else",
    ]


def test_scanner_collects_what_pytest_collects() -> None:
    scan = scan_source(SAMPLE, "tests/test_sample.py")
    assert len(scan.tests) == 37
    assert len(set(scan.tests)) == 37
    assert "tests/test_sample.py::Helper::test_not_collected" not in scan.tests
    assert "tests/test_sample.py::test_in_the_other_branch" in scan.tests


def test_scanner_resolves_the_names_a_file_gives_pytest() -> None:
    source = (
        "import pytest as pt\nfrom unittest import SkipTest, skip\n\n"
        "def test_a():\n    pt.skip('always')\n\n"
        "def test_b():\n    with pt.raises(ValueError):\n        int('x')\n\n"
        "def test_c():\n    raise SkipTest('always')\n\n"
        "@skip('later')\ndef test_d():\n    assert True\n\n"
        "def test_e(flag):\n    if flag:\n        raise pt.skip.Exception('x')\n    assert flag is not None\n"
    )
    scan = scan_source(source, "t.py")
    assert scan.skipped_unconditionally == ["t.py::test_a", "t.py::test_c", "t.py::test_d"]
    assert scan.without_assertion == ["t.py::test_a", "t.py::test_c"]
    assert scan.runtime_skips == ["t.py::test_e"]


def test_scanner_sees_a_module_that_is_skipped_as_a_whole() -> None:
    for line in (
        'pytestmark = pytest.mark.skip(reason="x")',
        'pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="x")]',
        'pytestmark = pytest.mark.skipif(True, reason="x")',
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
