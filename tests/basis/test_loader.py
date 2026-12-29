"""nv_maser.basis: the loader returns what the file holds, and the file is sound.

No count and no value of the design basis is typed in here: the expected
numbers are read from the file, so a re-issued basis needs no change.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import tomllib
from pathlib import Path

import pytest
import yaml

from nv_maser import basis
from nv_maser.basis import _loader

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / _loader.SOURCE_RELATIVE_PATH


@pytest.fixture(scope="module")
def raw() -> dict:
    """The package copy as plain YAML, read without the loader."""
    return yaml.safe_load(basis.PACKAGE_COPY.read_text(encoding="utf-8"))


def _write(path: Path, data: dict, newline: str = "\n") -> Path:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8", newline=newline)
    return path


class TestTheLoaderReturnsWhatTheFileHolds:
    def test_every_top_level_key_but_the_two_tables_is_a_parameter(self, raw):
        loaded = basis.load()
        expected = {key for key in raw if key not in ("requirements", "validation")}
        assert set(loaded) == expected
        assert len(loaded) == len(expected) > 0
        assert list(loaded) == [key for key in raw if key in expected], "file order is kept"

    def test_values_are_the_values_of_the_file(self, raw):
        loaded = basis.load()
        for key in loaded:
            value = raw[key]
            assert loaded[key] == (tuple(value) if isinstance(value, list) else value), key
            assert basis.value(key) == loaded[key]

    def test_requirements_and_validation_items_are_those_of_the_file(self, raw):
        loaded = basis.load()
        assert list(loaded.requirements) == list(raw["requirements"])
        assert list(loaded.validation) == list(raw["validation"])
        for identifier, row in raw["requirements"].items():
            requirement = basis.requirement(identifier)
            assert requirement.id == identifier
            assert requirement.parameter == row["parameter"]
            assert requirement.value == str(row["value"])
            assert requirement.tolerance == str(row["tolerance"])
            assert requirement.verified_by == tuple(row["verified_by"])
            assert requirement.keys == tuple(row["keys"])
        for identifier, row in raw["validation"].items():
            item = basis.validation(identifier)
            assert (item.what, item.method, item.compute) == (
                row["what"], row["method"], row["compute"],
            )
            assert item.proves == tuple(row["proves"])
            assert item.kind == ("simulation" if identifier.startswith("S") else "bench")

    def test_the_identity_is_the_sha256_of_the_file_with_lf_endings(self):
        data = basis.PACKAGE_COPY.read_bytes().replace(b"\r\n", b"\n")
        assert basis.sha256() == hashlib.sha256(data).hexdigest()
        assert basis.basis_id() == basis.value("basis_id") != ""

    def test_a_crlf_checkout_has_the_same_identity_and_content(self, tmp_path):
        data = basis.PACKAGE_COPY.read_bytes().replace(b"\r\n", b"\n")
        crlf = tmp_path / "design_basis.yaml"
        crlf.write_bytes(data.replace(b"\n", b"\r\n"))
        other = basis.load(crlf)
        assert other.sha256 == basis.sha256()
        assert dict(other) == dict(basis.load())

    def test_the_c_reader_and_the_python_reader_agree(self, raw):
        """The loader uses libyaml when it is there; ``raw`` was read without it."""
        assert basis.load().as_dict() == raw

    def test_repr_names_the_basis_and_its_size(self):
        loaded = basis.load()
        text = repr(loaded)
        assert loaded.basis_id in text and f"{len(loaded)} parameters" in text
        assert loaded.sha256[:12] in text

    def test_as_dict_is_a_plain_copy(self, raw):
        plain = basis.load().as_dict()
        assert plain == raw
        plain["requirements"].clear()
        assert basis.load().as_dict() == raw

    def test_the_load_is_cached_until_the_file_changes(self, tmp_path, raw):
        path = _write(tmp_path / "b.yaml", raw)
        first = basis.load(path)
        assert basis.load(path) is first
        changed = copy.deepcopy(raw)
        changed["basis_id"] = "another"
        _write(path, changed)
        assert basis.load(path).basis_id == "another"


class TestNothingCanBeChanged:
    def test_parameters_and_tables_are_read_only(self):
        loaded = basis.load()
        key = next(iter(loaded))
        with pytest.raises(TypeError):
            loaded[key] = 0  # type: ignore[index]
        with pytest.raises(TypeError):
            loaded.parameters[key] = 0  # type: ignore[index]
        with pytest.raises(TypeError):
            loaded.requirements["REQ-NEW-001"] = None  # type: ignore[index]
        with pytest.raises(TypeError):
            loaded.validation["S99"] = None  # type: ignore[index]

    def test_lists_are_tuples_and_rows_are_frozen(self, raw):
        loaded = basis.load()
        lists = [key for key, value in raw.items() if isinstance(value, list)]
        assert lists, "the basis has depth-station lists"
        assert all(isinstance(loaded[key], tuple) for key in lists)
        requirement = next(iter(loaded.requirements.values()))
        with pytest.raises(dataclasses.FrozenInstanceError):
            requirement.value = "changed"  # type: ignore[misc]
        with pytest.raises(TypeError):
            next(r for r in loaded.requirements.values() if r.limits).limits["x"] = 1  # type: ignore[index]

    def test_default_hands_out_a_fresh_list(self, raw):
        key = next(key for key, value in raw.items() if isinstance(value, list))
        first = basis.default(key)
        assert first == raw[key] and isinstance(first, list)
        first.append("changed")
        assert basis.default(key) == raw[key]
        scalar = next(key for key, value in raw.items() if isinstance(value, float))
        assert basis.default(scalar) == raw[scalar]


class TestRequirementLimits:
    def test_a_requirement_gives_the_typed_value_of_every_key_it_names(self, raw):
        loaded = basis.load()
        with_keys = [r for r in loaded.requirements.values() if r.keys]
        assert with_keys
        for requirement in with_keys:
            assert requirement.has_typed_limits
            assert dict(requirement.limits) == {key: loaded[key] for key in requirement.keys}
            for key in requirement.keys:
                assert requirement.limit(key) == loaded[key]
                assert requirement.id in loaded.requirements_naming(key)

    def test_one_key_needs_no_name_and_several_need_one(self):
        loaded = basis.load()
        single = next(r for r in loaded.requirements.values() if len(r.keys) == 1)
        assert single.limit() == loaded[single.keys[0]]
        several = next(r for r in loaded.requirements.values() if len(r.keys) > 1)
        with pytest.raises(basis.BasisError, match="say which"):
            several.limit()
        with pytest.raises(basis.BasisError, match="does not name the key"):
            several.limit("no_such_key")

    def test_a_requirement_without_keys_says_so_instead_of_guessing(self):
        """Its limit is a sentence; no number is parsed out of it."""
        loaded = basis.load()
        without = [r for r in loaded.requirements.values() if not r.keys]
        if not without:
            pytest.skip("every requirement of this basis names a key")
        for requirement in without:
            assert not requirement.has_typed_limits and dict(requirement.limits) == {}
            with pytest.raises(basis.BasisError) as error:
                requirement.limit()
            message = str(error.value)
            assert requirement.id in message and "names no parameter key" in message
            assert "change request" in message


class TestUnknownNames:
    def test_an_unknown_key_names_the_close_ones(self):
        key = next(iter(basis.load()))
        with pytest.raises(basis.BasisError) as error:
            basis.value(key + "x")
        assert key in str(error.value) and "did you mean" in str(error.value)
        assert isinstance(error.value, KeyError)

    def test_the_tables_are_not_parameters(self):
        with pytest.raises(basis.BasisError, match="attribute .requirements"):
            basis.value("requirements")

    def test_unknown_requirement_and_item(self):
        with pytest.raises(basis.BasisError, match="no requirement 'REQ-XXX-999'"):
            basis.requirement("REQ-XXX-999")
        with pytest.raises(basis.BasisError, match="no validation item 'S99'"):
            basis.validation("S99")

    def test_a_missing_or_broken_file_is_a_basis_error(self, tmp_path):
        with pytest.raises(basis.BasisError, match="cannot read"):
            basis.load(tmp_path / "absent.yaml")
        broken = tmp_path / "broken.yaml"
        broken.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(basis.BasisError, match="not valid UTF-8 YAML"):
            _loader.read(broken)
        empty = tmp_path / "empty.yaml"
        empty.write_text("- 1\n", encoding="utf-8")
        with pytest.raises(basis.BasisError, match="non-empty mapping"):
            _loader.read(empty)
        tables = tmp_path / "tables.yaml"
        tables.write_text("a: 1\nrequirements: {}\n", encoding="utf-8")
        with pytest.raises(basis.BasisError, match="'validation' is missing"):
            _loader.read(tables)


class TestTheFileIsConsistentWithItself:
    def test_the_package_copy_is_sound(self):
        assert basis.check() == []

    def test_the_generated_file_is_sound_too(self):
        assert basis.check(SOURCE, source=SOURCE) == []

    @staticmethod
    def _problems(tmp_path: Path, raw: dict, change, newline: str = "\n") -> list[str]:
        data = copy.deepcopy(raw)
        change(data)
        path = _write(tmp_path / "design_basis.yaml", data, newline=newline)
        return basis.check(path, source=path)

    def test_an_unchanged_copy_passes(self, tmp_path, raw):
        assert self._problems(tmp_path, raw, lambda data: None) == []

    def test_every_broken_rule_is_reported(self, tmp_path, raw):
        requirement = next(iter(raw["requirements"]))
        with_key = next(i for i, r in raw["requirements"].items() if r["keys"])
        item = next(iter(raw["validation"]))
        simulation = next(i for i in raw["validation"] if i.startswith("S"))
        other_requirement = next(
            i for i in raw["requirements"] if i not in raw["validation"][item]["proves"]
        )

        def placeholder(data):
            data["placeholder"] = True

        def nested(data):
            data["plate_nested"] = {"a": 1}

        def nested_list(data):
            data["plate_nested_list"] = [[1, 2], [3, 4]]

        def schema(data):
            data["schema_version"] = 99

        def no_id(data):
            del data["basis_id"]

        def unknown_item(data):
            data["requirements"][requirement]["verified_by"].append("S99")

        def no_item(data):
            data["requirements"][requirement]["verified_by"] = []

        def unknown_key(data):
            data["requirements"][with_key]["keys"].append("no_such_key")

        def missing_field(data):
            del data["requirements"][requirement]["tolerance"]

        def empty_value(data):
            data["requirements"][requirement]["value"] = ""

        def bad_requirement_id(data):
            data["requirements"]["REQ-1"] = data["requirements"].pop(requirement)

        def one_sided(data):
            data["validation"][item]["proves"].append(other_requirement)

        def one_sided_requirement(data):
            data["requirements"][other_requirement]["verified_by"].append(item)

        def proves_unknown(data):
            data["validation"][item]["proves"].append("REQ-XXX-999")

        def proves_nothing(data):
            data["validation"][item]["proves"] = []

        def bad_compute(data):
            data["validation"][item]["compute"] = "laptop"

        def bench_simulation(data):
            data["validation"][simulation]["compute"] = "bench"

        def bad_item_id(data):
            data["validation"]["X1"] = data["validation"].pop(item)

        def item_field(data):
            del data["validation"][item]["method"]

        expected = {
            placeholder: "'placeholder' marks a stand-in file",
            nested: "scalars or flat lists: ['plate_nested']",
            nested_list: "scalars or flat lists: ['plate_nested_list']",
            schema: "schema_version 99",
            no_id: "basis_id is missing",
            unknown_item: "verified by S99, which is not a validation item",
            no_item: f"{requirement}: names no validation item",
            unknown_key: "names the key 'no_such_key', which is not a parameter",
            missing_field: f"{requirement}: expected the fields",
            empty_value: f"{requirement}: parameter, value and basis must not be empty",
            bad_requirement_id: "REQ-1: not a requirement identifier",
            one_sided: f"{item}: proves {other_requirement}, which does not name {item}",
            one_sided_requirement: f"{other_requirement}: verified by {item}, but {item} does not prove it",
            proves_unknown: f"{item}: proves REQ-XXX-999, which is not a requirement",
            proves_nothing: f"{item}: proves no requirement",
            bad_compute: f"{item}: compute class 'laptop' is not one of the four",
            bench_simulation: f"{simulation}: compute class 'bench' does not fit its kind",
            bad_item_id: "X1: not a validation identifier",
            item_field: f"{item}: expected the fields",
        }
        for change, message in expected.items():
            problems = self._problems(tmp_path, raw, change)
            assert any(message in problem for problem in problems), (change.__name__, problems)

    def test_crlf_line_endings_are_reported(self, tmp_path, raw):
        problems = self._problems(tmp_path, raw, lambda data: None, newline="\r\n")
        assert problems == ["design_basis.yaml: CRLF line endings (the file is stored with LF)"]

    def test_a_file_that_is_no_basis_is_one_problem(self, tmp_path):
        path = tmp_path / "x.yaml"
        path.write_text("- 1\n", encoding="utf-8")
        (problem,) = basis.check(path)
        assert "non-empty mapping" in problem

    def test_a_package_copy_that_differs_from_the_generated_file_is_reported(self, tmp_path, raw, monkeypatch):
        source = _write(tmp_path / "source.yaml", raw)
        changed = copy.deepcopy(raw)
        number = next(k for k, v in raw.items() if isinstance(v, float))
        changed[number] = raw[number] * 2
        copy_path = _write(tmp_path / "copy.yaml", changed)
        monkeypatch.setattr(_loader, "PACKAGE_COPY", copy_path)
        monkeypatch.setattr(_loader, "source_copy", lambda: source)
        (problem,) = basis.check()
        assert "copy.yaml in the package differs from docs/design-basis/design_basis.yaml" in problem
        assert "python -m nv_maser.basis sync" in problem
        (unreadable,) = basis.check(source=tmp_path / "absent.yaml")
        assert "cannot read" in unreadable

    def test_another_file_is_compared_with_the_generated_file_only_on_request(self, tmp_path, raw, monkeypatch):
        """`check --file X` called every sound candidate file a stale package copy and
        advised `sync`, which would not touch X."""
        source = _write(tmp_path / "source.yaml", raw)
        changed = copy.deepcopy(raw)
        number = next(k for k, v in raw.items() if isinstance(v, float))
        changed[number] = raw[number] * 2
        candidate = _write(tmp_path / "candidate.yaml", changed)
        monkeypatch.setattr(_loader, "source_copy", lambda: source)
        assert basis.check(candidate) == []
        (problem,) = basis.check(candidate, source=source)
        assert problem == "candidate.yaml differs from source.yaml"
        assert basis.check(source, source=candidate) == ["source.yaml differs from candidate.yaml"]


class TestTheTwoCopies:
    """REQ-SYS-009, REQ-TWN-001, IF-12: one design basis, not two."""

    def test_the_package_copy_is_the_generated_file(self):
        assert SOURCE.is_file(), "the tests run from a source tree"
        assert _loader.source_copy() == SOURCE
        package = basis.PACKAGE_COPY.read_bytes().replace(b"\r\n", b"\n")
        generated = SOURCE.read_bytes().replace(b"\r\n", b"\n")
        assert package == generated, "run `python -m nv_maser.basis sync`"
        assert basis.load(SOURCE).sha256 == basis.sha256()

    def test_the_package_copy_has_lf_line_endings(self):
        assert b"\r" not in basis.PACKAGE_COPY.read_bytes()

    def test_the_copy_is_shipped_with_the_package(self):
        """A wheel built from src/ must carry the file (the container image is one)."""
        pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        data = pyproject["tool"]["setuptools"]["package-data"]["nv_maser"]
        assert basis.PACKAGE_COPY.relative_to(REPO / "src" / "nv_maser").as_posix() in data

    def test_sync_copies_with_lf_and_says_whether_anything_changed(self, tmp_path):
        source = tmp_path / "generated.yaml"
        source.write_bytes(b"a: 1\r\nrequirements: {}\r\nvalidation: {}\r\n")
        destination = tmp_path / "copy.yaml"
        assert basis.sync(source, destination) is True
        assert destination.read_bytes() == b"a: 1\nrequirements: {}\nvalidation: {}\n"
        assert basis.sync(source, destination) is False
        source.write_bytes(b"a: 2\nrequirements: {}\nvalidation: {}\n")
        assert basis.sync(source, destination) is True
        assert basis.load(destination)["a"] == 2

    def test_sync_without_a_source_tree_says_what_to_do(self, monkeypatch, tmp_path):
        monkeypatch.setattr(_loader, "source_copy", lambda: None)
        with pytest.raises(basis.BasisError, match="no source tree found"):
            basis.sync(destination=tmp_path / "copy.yaml")
