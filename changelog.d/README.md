# Changelog fragments

While the rebuild runs, a work package does not edit `CHANGELOG.md`. It writes one file here,
`changelog.d/<package>.md`, and the release package merges all fragments into the `[Unreleased]`
section of `CHANGELOG.md` and removes them. Two packages therefore never edit the same lines.

A fragment has these parts, each a list; leave out a part that is empty:

```markdown
# <package>: <one line saying what the package is>

## Added
## Changed
## Removed
## Broke
## Fixed
```

- **Broke** lists every import path, command, file format and default value that no longer works
  as before, with what to use instead. An entry here is what a user of the old version needs.
- Name a file with its path from the repository root. A path that the same package removed is
  marked "(removed)".
- A number in a fragment is one that a command of the repository prints; say which command.
- Nothing in a fragment may say that hardware was built or measured.

This file stays; it is not a fragment.
