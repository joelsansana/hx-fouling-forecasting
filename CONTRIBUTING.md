# Contributing

Thanks for helping. The rules below keep the repository publishable: it is
**public code with private data**.

## Ground rules

- **Never commit plant data or identifiers.** `data/raw/` is git-ignored; the
  pre-commit guards refuse proprietary file types outside `data/synthetic/`
  and confidential marker strings. Do not write product or campaign ids, plant
  names or file paths outside the repository into tracked files — not in
  tests, docs, notebooks or commit messages. Synthetic stand-ins use small
  integer ids.
- **Behaviour-preserving port.** The forecasting protocol is reproduced as the
  research code implements it, including the parts that are easy to disagree
  with (PROTOCOL, section 11). Changes of behaviour are a separate decision and
  go in `docs/known-issues.md` with the reasoning.
- **Small diffs, conventional commits** (`feat:`, `fix:`, `docs:`, `test:`,
  `chore:` …), every commit green: `make check` before you commit.

## Development

```bash
uv sync                     # Python >= 3.12
make test-fast              # the suite without coverage
make check                  # ruff + ruff format + mypy (strict) + pytest (gate) + id guard
make notebooks              # execute the notebooks (outputs are stripped on commit)
```

Layout: `src/hxfouling/` (src layout, type hints, logging — library code never
writes files except `hxfouling.io` and the plotting module), `experiments/`
(thin runners over the package), `tests/` (pytest; new behaviour gets a test
first where it can), `docs/`, `configs/` (`configs/private/` is git-ignored),
`notebooks/`, `tools/`.

Probes and one-off scripts belong in your scratch directory, not in `/tmp` or
the repository. If the virtualenv inherits a `PYTHONPATH` from elsewhere,
prefix commands with `env -u PYTHONPATH`.

## Pull requests

Describe what changes and why, reference the protocol section or the research
script when the change touches behaviour, and paste the `make check` summary.
Reports that contain real-data numbers stay in the private briefs folder; the
repository carries structure and synthetic results only.

## Reporting issues

Open an issue with the command you ran, what you expected and what happened.
Do not attach plant data. For anything that touches the proprietary exports,
say so and keep the details for a private channel.
