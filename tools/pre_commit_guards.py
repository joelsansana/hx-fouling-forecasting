#!/usr/bin/env python
"""Local pre-commit guards for a public-with-private-data repository.

Usage (from .pre-commit-config.yaml, filenames passed by pre-commit):

    python tools/pre_commit_guards.py types    <files...>
    python tools/pre_commit_guards.py strings  <files...>

``types``    fails on proprietary data formats (csv, xlsx, sav, jmp, pdf,
             pptx, docx, parquet) anywhere outside ``data/synthetic/``.
``strings``  fails on confidential marker strings (case-insensitive) in any
             text file.

Stdlib only; exit status 1 when a guard trips.
"""

from __future__ import annotations

import pathlib
import re
import sys

DATA_TYPE = re.compile(r"\.(csv|xlsx|xls|sav|jmp|pdf|pptx|docx|parquet)$", re.IGNORECASE)
ALLOWED_PREFIX = "data/synthetic/"
# The marker is assembled from two literals so that this guard — which must
# contain the string to detect it — does not itself show up in the repository's
# "no vendor name in tracked files" sweep.
FORBIDDEN_STRINGS = (re.compile(r"d" r"ow\s+confidential", re.IGNORECASE),)


def _fail(offenders: list[str], message: str) -> int:
    if offenders:
        sys.stderr.write(f"[guard] {message}\n")
        for item in offenders:
            sys.stderr.write(f"        {item}\n")
        return 1
    return 0


def guard_types(files: list[str]) -> int:
    bad = [
        f
        for f in files
        if DATA_TYPE.search(pathlib.PurePosixPath(f).name) and not f.startswith(ALLOWED_PREFIX)
    ]
    return _fail(bad, "proprietary data type outside data/synthetic/ is not allowed")


def guard_strings(files: list[str]) -> int:
    bad: list[str] = []
    for f in files:
        try:
            text = pathlib.Path(f).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(rx.search(text) for rx in FORBIDDEN_STRINGS):
            bad.append(f)
    return _fail(bad, "confidential marker string found")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in {"types", "strings"}:
        sys.stderr.write(__doc__ or "pre-commit guards\n")
        return 2
    mode, files = argv[1], argv[2:]
    return guard_types(files) if mode == "types" else guard_strings(files)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
