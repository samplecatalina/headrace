"""Resolve source revisions recorded by historical benchmark runs.

The original revision remains in the measurement files. The mapping names a
development commit with the identical source files after the development and
measurement-publication histories were separated. Prefer that mapping even
when a local checkout still has the old object in its object database.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import subprocess


def resolve_commit(revision: str, *, repo: str | Path | None = None) -> str:
    """Return a current commit, resolving an original hexadecimal revision first.

    A dirty measurement has no committed source snapshot and cannot be checked
    out by pretending the suffix is absent. Ambiguous historical prefixes also
    fail rather than selecting an arbitrary source version.
    """
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    if revision.endswith("-dirty"):
        raise ValueError(f"revision {revision!r} includes uncommitted changes; a commit cannot reproduce it")
    reference = revision
    mapping = root / "docs" / "source-revisions.csv"
    if re.fullmatch(r"[0-9a-fA-F]{7,40}", revision) and mapping.exists():
        with mapping.open(newline="") as f:
            matches = [row for row in csv.DictReader(f) if row["original_commit"].startswith(revision.lower())]
        if len(matches) > 1:
            raise ValueError(f"historical revision {revision!r} is ambiguous; use the full original hash")
        if matches:
            reference = matches[0]["development_commit"]
            if not re.fullmatch(r"[0-9a-f]{40}", reference):
                raise ValueError(f"invalid mapped development commit for {revision!r}")
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{reference}^{{commit}}"],
        cwd=root, capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"source revision {revision!r} cannot be resolved in this checkout")
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("revision")
    args = parser.parse_args()
    try:
        print(resolve_commit(args.revision))
    except ValueError as error:
        parser.exit(2, f"revisions: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
