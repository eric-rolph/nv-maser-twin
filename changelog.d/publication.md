# publication: the front page of the rebuilt repository, and older studies that can still be run

## Added

- **`NV_MASER_STUDY_BASIS`**: names the issue of the design basis that the studies and the checker of
  `nv_maser.results` read. A record belongs to the issue it was computed for; with the variable set to
  `studies/design_basis/_chief/first_issue/design_basis.yaml` the studies of the first issue run and
  check as they were recorded.
- `chief_results()` in `studies/validation/vp.py`: the results of a chief check for the issue in use.
- `tests/test_readme.py`: the numbers of the front page are those of the design basis.

## Changed

- `README.md` describes the three units, what the design study expects, and what is wrong or missing.
  It no longer describes the maser in the probe.
- `docs/design-basis/REBUILD_PLAN.md` opens with what is done and what comes next.
