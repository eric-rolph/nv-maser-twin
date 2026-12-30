"""Shared helpers of the simulations of design-basis update 2, part "head electrical".

What the simulations of this folder need and must not copy:

  * the design numbers of the re-issue DB-2026-12-29-R1 (`reissue_basis`);
  * the validated solvers of the validation studies S03, S04, S07 and S09 (`study_dir`), which
    are imported from where they lie;
  * the definitions of the chief check c1 (`load_c1`), for the head table;
  * one record per simulation (`Record`), written as results.json next to its run.py.

Where a tree is looked for.  Update 2 was written while the re-issue and three of the studies
were still on their own branches, each in a worktree beside this one.  A tree is therefore
looked for (1) where an environment variable names it, (2) in this repository, (3) in the
sibling worktree of the package that owns it.  After the branches are merged, (2) answers.

    NV_REISSUE_ROOT   root of the tree that holds the re-issue of the design basis
    NV_STUDY_PATH     folders that hold validation studies (S03_..., S09_...), separated by
                      the path separator of the operating system
    NV_ENVELOPE_PATH  folder of the other part of update 2 (studies/design_basis/update_2/envelope)

No path of a machine is written into a record: a source is named by the tree it came from,
its commit, and the SHA-256 of every file that was read.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REISSUE_ID = "DB-2026-12-29-R1"
# worktree folder of the package that owns a tree, beside this repository
SIBLING = {"reissue": "nv-maser-twin-pkg-basis-reissue", "vp-coil": "nv-maser-twin-pkg-vp-coil", "vp-env": "nv-maser-twin-pkg-vp-env",
           "envelope": "nv-maser-twin-pkg-basis-update-2a"}
STUDY_OWNER = {"S03_rf_coil_fields": "vp-coil", "S05_eddy_ringing": "vp-coil", "S07_interference": "vp-env", "S09_head_thermal": "vp-env",
               "S25_budgets": "vp-env", "S04_txrx_chain": None, "S11_capacitor_bank": None}
BASIS_REL = Path("docs") / "design-basis" / "design_basis.yaml"
sys.dont_write_bytecode = True         # nothing is written into a tree that is only read


def sha256_file(path: Path) -> str:
    """SHA-256 of a file with LF line endings, whatever the checkout holds."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(tree: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.decode("utf-8", "replace").strip()


def tree_state(tree: Path, paths: list[Path] | None = None) -> dict:
    """Name, commit and cleanliness of a source tree (no absolute path), for a record."""
    tree = Path(tree)
    top = _git(tree, "rev-parse", "--show-toplevel")
    top = Path(top) if top else tree
    rel = [Path(p).resolve().relative_to(top.resolve()).as_posix() for p in (paths or [])]
    status = _git(top, "status", "--porcelain", "--", *rel) if rel else _git(top, "status", "--porcelain")
    return dict(tree="this repository" if top.resolve() == ROOT.resolve() else f"worktree {top.name}",
                branch=_git(top, "rev-parse", "--abbrev-ref", "HEAD"), commit=_git(top, "rev-parse", "--short=7", "HEAD"),
                uncommitted_changes_in_the_files_read=bool(status) if status is not None else None)


def _basis_id(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("basis_id:"):
            return line.split(":", 1)[1].split("#")[0].strip().strip('"')
    return None


def reissue_root() -> Path:
    """Root of the tree that holds the re-issue of the design basis."""
    candidates = []
    if os.environ.get("NV_REISSUE_ROOT"):
        candidates.append(Path(os.environ["NV_REISSUE_ROOT"]))
    candidates += [ROOT, ROOT.parent / SIBLING["reissue"]]
    for c in candidates:
        if _basis_id(c / BASIS_REL) == REISSUE_ID:
            return c
    raise SystemExit(f"no tree with the design basis {REISSUE_ID} found: set NV_REISSUE_ROOT to the root of the tree that holds it "
                     f"(looked in this repository and in ../{SIBLING['reissue']})")


def reissue_basis() -> tuple[dict, dict]:
    """The re-issued design basis as a dictionary (flat keys, SI units), and where it was read."""
    root = reissue_root()
    path = root / BASIS_REL
    b = yaml.safe_load(path.read_text(encoding="utf-8"))
    src = dict(tree_state(root, [path]), file=BASIS_REL.as_posix(), basis_id=b["basis_id"], sha256=sha256_file(path))
    return b, src


def own_basis() -> dict:
    """The design basis of this repository (the first issue until the re-issue is merged)."""
    return yaml.safe_load((ROOT / BASIS_REL).read_text(encoding="utf-8"))


def study_dir(name: str) -> Path:
    """Folder of a validation study, wherever it lies today."""
    places = [ROOT / "studies" / "validation"]
    places += [Path(p) for p in os.environ.get("NV_STUDY_PATH", "").split(os.pathsep) if p]
    owner = STUDY_OWNER.get(name)
    if owner:
        places.append(ROOT.parent / SIBLING[owner] / "studies" / "validation")
    for p in places:
        if (p / name).is_dir():
            return p / name
    raise SystemExit(f"study folder {name} not found: add the folder that holds it to NV_STUDY_PATH")


def use_study(name: str, files: tuple[str, ...]) -> tuple[Path, dict]:
    """Put a study folder on the import path and describe what will be imported from it."""
    d = study_dir(name)
    for p in (d.parent, d):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    state = dict(tree_state(d, [d / f for f in files]), folder=f"studies/validation/{name}",
                 sha256={f: sha256_file(d / f) for f in files})
    return d, state


def envelope_part(study: str, files: tuple[str, ...]) -> tuple[Path, dict]:
    """Folder of one simulation of the other part of update 2 ("head envelope"), and what is read from it."""
    rel = Path("studies") / "design_basis" / "update_2" / "envelope"
    places = [ROOT / rel] + ([Path(os.environ["NV_ENVELOPE_PATH"])] if os.environ.get("NV_ENVELOPE_PATH") else []) + [ROOT.parent / SIBLING["envelope"] / rel]
    for p in places:
        d = p / study
        if all((d / f).is_file() for f in files):
            return d, dict(tree_state(d, [d / f for f in files]), folder=(rel / study).as_posix(), sha256={f: sha256_file(d / f) for f in files})
    raise SystemExit(f"simulation {study} of the other part of update 2 not found: set NV_ENVELOPE_PATH to the folder that holds it")


def load_c1():
    """The definitions of the chief check c1 of the re-issue (plate, corrected coil, tank-shape model, protocol search).

    c1 is a script: it runs its validation and every cassette when executed.  Here only the part
    before its validation section is executed, in a module of its own, so that its functions can be
    called with other limits.  The caller checks them against the results that c1 itself recorded.
    The imaging calculator keeps a cache below `sslib.HERE`; the caller sets that folder.
    """
    root = reissue_root()
    chief = root / "studies" / "design_basis" / "_chief"
    path = chief / "c1_baseline_head" / "run.py"
    text = path.read_text(encoding="utf-8")
    marker = "\n# ---------------------------------------------------------------------------------------------- V validation"
    cut = text.find(marker)
    if cut < 0:
        raise SystemExit("the layout of the chief check c1 changed: its validation section was not found")
    mod = type(sys)("c1_definitions")
    mod.__file__ = str(path)
    argv, sys.argv = sys.argv, [str(path)]          # c1 reads --quick from the command line: it must see none
    try:
        exec(compile(text[:cut], str(path), "exec"), mod.__dict__)
    finally:
        sys.argv = argv
    files = [path, chief / "c1_baseline_head" / "c1lib.py", chief / "inputs.py", chief / "c1_baseline_head" / "results.json",
             root / "studies" / "design_basis" / "imaging" / "sslib.py", root / "studies" / "design_basis" / "_verify_basis_signal" / "s1_coil" / "results.json"]
    state = dict(tree_state(root, files), part="definitions of studies/design_basis/_chief/c1_baseline_head/run.py before its validation section",
                 sha256={f.relative_to(root).as_posix(): sha256_file(f) for f in files})
    results = json.loads((chief / "c1_baseline_head" / "results.json").read_text(encoding="utf-8"))
    return mod, results, state


def c1_results() -> tuple[dict, dict]:
    """The stored results of the chief check c1 of the re-issue (nothing is executed), and where they were read."""
    root = reissue_root()
    path = root / "studies" / "design_basis" / "_chief" / "c1_baseline_head" / "results.json"
    return json.loads(path.read_text(encoding="utf-8")), dict(tree_state(root, [path]), file=path.relative_to(root).as_posix(), sha256=sha256_file(path))


def _plain(x):
    """Numbers and containers as plain JSON types."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


def _differences(a, b, path="", rtol=1e-6, atol=1e-12, out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'the new run' if k in b else 'the stored record'}")
            else:
                _differences(a[k], b[k], f"{path}/{k}", rtol, atol, out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} against {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _differences(x, y, f"{path}[{i}]", rtol, atol, out, limit)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} against {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (abs(a - b) <= atol + rtol * max(abs(a), abs(b))):
            out.append(f"{path}: {a!r} against {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} against {b!r}")
    return out


class Record:
    """What one simulation used, checked and found; written as results.json next to its script.

    Blocks of the file: `id`, `title`, `quick`, `seed`, `sources` (trees and file hashes), `inputs`
    (name, value, source of every number that is not a key of the design basis), `validation`
    (solver checks), `outputs`, `decisions` (what the outputs are used for), `figures`, and `run`
    (versions, machine, run time, command: the only block that differs between two runs).

        python <study>/run.py            writes results.json
        python <study>/run.py --quick    a short run; writes results_quick.json, never the record
        python <study>/run.py --check    runs in full and compares with the stored results.json
                                         (exit code 1 on a difference); writes nothing.  The block
                                         `sources` is reported and not compared: the trees that are
                                         read belong to other packages and move
    """

    def __init__(self, item: str, title: str, script: str, seed: int | None = None):
        self.script = Path(script).resolve()
        self.quick = "--quick" in sys.argv
        self.check = "--check" in sys.argv
        self.t0 = time.time()
        self.d = dict(id=item, title=title, quick=self.quick, seed=seed, evidence_class="model (M): every number below comes from a simulation or "
                      "a closed form; nothing was built or measured", sources={}, inputs=[], validation=[], outputs={}, decisions=[], figures=[], notes=[])

    def say(self, *a):
        print(f"[{time.time() - self.t0:6.1f} s]", *a, flush=True)

    def source(self, name: str, state: dict):
        self.d["sources"][name] = _plain(state)

    def input(self, name: str, value, source: str):
        self.d["inputs"].append(dict(name=name, value=_plain(value), source=source))

    def validate(self, name: str, value, expected, tolerance: float, reference: str, relative: bool = True) -> bool:
        value, expected = float(value), float(expected)
        err = abs(value - expected) / abs(expected) if relative and expected != 0 else abs(value - expected)
        ok = bool(err <= tolerance)
        self.d["validation"].append(dict(check=name, value=value, expected=expected, error=err, tolerance=tolerance, relative=relative, reference=reference,
                                         passed=ok))
        self.say(f"check {'ok  ' if ok else 'FAIL'} {err:.2e} (tol {tolerance:.0e}) {name}")
        return ok

    def output(self, name: str, value):
        self.d["outputs"][name] = _plain(value)

    def decision(self, change_id: str, text: str):
        self.d["decisions"].append(dict(change=change_id, finding=text))

    def figure(self, name: str):
        self.d["figures"].append(name)

    def note(self, text: str):
        self.d["notes"].append(text)

    def write(self) -> int:
        d = self.d
        d["all_checks_passed"] = bool(all(v["passed"] for v in d["validation"])) and bool(d["validation"])
        folder = self.script.parent
        try:
            rel = self.script.relative_to(ROOT).as_posix()
        except ValueError:
            rel = self.script.name
        import scipy

        d["run"] = dict(command="python " + rel + "".join(" " + a for a in sys.argv[1:]), runtime_s=round(time.time() - self.t0, 1),
                        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                        machine=f"{platform.system()} {platform.machine()}", threads=os.environ.get("OMP_NUM_THREADS", "not set"))
        target = folder / ("results_quick.json" if self.quick else "results.json")
        if self.check:
            stored = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            new = json.loads(json.dumps(d))
            # A record is reproduced when its inputs, checks, outputs and decisions are reproduced.  The trees that were read
            # belong to other packages and move while this one is written: their branch, commit and file hashes are reported
            # here and are not part of the comparison.  A moved file that changes a number shows as a difference below.
            moved = _differences(stored.get("sources", {}), new.get("sources", {}), limit=40)
            for block in (stored, new):
                block.pop("run", None)
                block.pop("sources", None)
            if moved:
                print("the sources have moved since the record was written (reported, not compared):\n  " + "\n  ".join(moved), flush=True)
            diff = _differences(stored, new)
            print(f"comparison with the stored results.json: {len(diff)} difference(s)" + ("" if not diff else ":\n  " + "\n  ".join(diff)), flush=True)
            print(f"solver checks: {sum(v['passed'] for v in d['validation'])} of {len(d['validation'])} passed", flush=True)
            return 1 if diff or not d["all_checks_passed"] else 0
        target.write_text(json.dumps(d, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        self.say(f"wrote {target.name}; solver checks {'all passed' if d['all_checks_passed'] else 'NOT all passed'}")
        return 0 if d["all_checks_passed"] else 1


def load_module(name: str, path: Path):
    """A module from a file, under a name of its own (two studies both call their helper 'run' or 'head')."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def save_figure(fig, path: Path, dpi: int = 110):
    """A PNG of at most about 300 kB."""
    fig.savefig(path, dpi=dpi)
    if path.stat().st_size > 300_000:
        fig.savefig(path, dpi=80)
