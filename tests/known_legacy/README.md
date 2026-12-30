# Registry of legacy code

Temporary. This folder lists what is left of the old 50 mT concept in the
twin and names, for each item, the package of the rebuild plan that acts on it
next. It exists so that packages can replace one domain at a time without
losing track of the rest. It ends empty when the last legacy code is gone (see
"How the registry ends").

Nothing has been built or measured; an entry is a statement about code.

## Entries

One YAML file per entry. The file name follows from the target, so two
packages of one wave never edit the same file.

| folder | one entry per | target |
|---|---|---|
| `modules/physics/`, `modules/rl/`, `modules/scripts/` | Python module of `src/nv_maser/physics`, `src/nv_maser/rl` and `scripts` | repository path of the module |
| `sections/` | section of `SimConfig` (read from the model at test time) | name of the section |
| `defects/` | test that is a strict expected failure because it exposes a defect of legacy code | test id, `tests/<file>.py::<Class>::<test>` |

A module entry is `modules/<namespace>/<module>.yaml`, a section entry
`sections/<section>.yaml`. A defect entry is
`defects/<test file>.<first 8 hex digits of the SHA-1 of the test id>.yaml`;
`registry.expected_path("defect", "<test id>")` gives the name, and the test
that finds an expected failure without an entry prints it.

```yaml
kind: module                  # module | section | defect
target: src/nv_maser/physics/thermal.py
package: twin-pump-heat       # the twin package that acts on the target next
wave: 6                       # the wave of that package in the plan
disposition: replace          # keep | fix | re-point | replace | retire
note: >-
  One or two sentences: what happens to the target and what succeeds it.
```

A section entry also has `software_only: true|false` (true: the section holds
no number of the device; a section with a field named with a physical unit,
such as `field_range_tesla`, cannot be marked true). A defect entry has
`audit` (the finding or source that explains the failure) in place of
`disposition`.

## Rules (`test_registry.py`)

The registry is strict in both directions.

1. Every module of the three old namespaces and every section of `SimConfig`
   has exactly one entry. A new module or section without an entry fails.
2. Every entry has a target that exists. An entry whose module or section is
   gone fails.
3. Every entry names a twin package of the plan and the wave of that package. The keys and
   waves in `registry.py` (`WAVES`) are those of revision 2 of the plan
   (`docs/design-basis/REBUILD_PLAN.md`, headings of section 6), and a test compares the two.
   No key of the first plan is left, in a key or in a note. `python
   tests/known_legacy/repoint.py` sets package and wave of every entry from the plan: a module
   from the row of its table 10.1 that covers the file, a section to the package that removes
   the legacy sections (section 2.4 of the plan), a defect from the row of its test file. Run it
   again after a revision of the plan; `--check` changes nothing and exits 1 if an entry would
   change.
4. Every expected failure in `tests/` is
   `@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known legacy defect (<package>): ...")`
   on a test function and has a defect entry; a defect entry whose test is
   repaired or removed fails. With `strict=True` a test that starts to pass
   fails the gate.
5. An expected failure can fail for its defect and for nothing else. The mark
   takes no condition and no `run=False`, and the test holds exactly one
   `assert` statement, which states the defect. An assertion that holds today
   is a premise: a repair that breaks the premise would keep the test failing
   and leave the marker in place. If a defect can be repaired on either of two
   sides (a report and the behaviour it describes), assert that the two agree.

## How a package closes an entry

- **The target is removed** (module deleted or moved to a new namespace,
  section deleted): delete the entry file in the same commit.
- **A module is removed and its configuration section stays**: the section
  entry stays with the package that removes the legacy sections; its note
  says `Orphaned:` and which package removed the module.
- **The target stays and another package acts on it later** (a module turned
  into a wrapper, a section whose numbers now come from the design basis):
  change `package` and `wave` to that package and bring `disposition` and
  `note` up to date. If no work is left, hand the entry to `twin-release`.
- **A defect is repaired**: remove the `xfail` marker and delete the entry.

An entry is never deleted while its target exists: a missing entry cannot be
told from a forgotten one. Nothing is added to the registry to get new code
through; new code belongs in the new namespaces, outside the registry's reach.

## How the registry ends

The registry is empty when no module is left in the three old namespaces and
no legacy section is left in `SimConfig`. The tests stay after that: a module
that returns to an old namespace fails them. If a target is to stay for good
(a script that was re-pointed, a section of the new configuration), the
package that closes the registry narrows what counts as legacy in
`registry.py` (`NAMESPACES`, `config_sections`) in the commit that deletes the
last entries, and says so in its report; an entry is not deleted to get there.

## Reading the registry

```
python tests/known_legacy/registry.py                 # counts per package
python tests/known_legacy/registry.py --package KEY   # the entries of one package
python tests/known_legacy/registry.py --imports       # who imports which legacy module
```

The import map is built from the code with `ast` each time it is asked for;
it is not stored. Before deleting a legacy module, run `--imports` to see
every file of `src`, `scripts`, `tests` and `benchmarks` that still imports it.
