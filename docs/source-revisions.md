# Historical measurement source revisions

Development snapshots and measurement publication are recorded separately.
Commit dates in the reconstructed history describe that organization; the
original run IDs, timestamps, configuration, metrics and source identifiers in
`results/` and `profiling/` remain unchanged. Measurement time must be read
from the measurement record rather than inferred from a development commit's
date. Run IDs without an explicit offset retain their original recording
convention.

[`source-revisions.csv`](source-revisions.csv) maps each original repository
commit to a development commit with identical source files. The mapping covers
all original commits, including a measurement-publication commit that a later
run recorded as its source version. Multiple original commits can map to the
same development snapshot. External model and upstream-project revisions are
independent of this mapping.

The `source_snapshot_sha256` column hashes a sorted manifest of source paths,
Git file modes and blob IDs. Source includes the engine, tests, benchmark and
cluster-job code, dependency locks and build configuration. `README.md`,
`docs/`, `results/` and `profiling/` are excluded from that manifest. The
original source files are preserved byte-for-byte in the mapped development
commits; the reference-resolution adapter is added after measurement
publication.

To check out the source recorded in a historical row:

```bash
python3 -m bench.revisions ORIGINAL_COMMIT
git worktree add --detach /path/to/reference "$(python3 -m bench.revisions ORIGINAL_COMMIT)"
```

The throughput gate resolves its recorded `reference_commit` through this
table before checking out the reference. The prefix-tree comparison job does
the same for `PRE`. Resolution prefers the mapping even if an old object is
still present locally, and it works in a fresh clone containing only the
reconstructed history. Unknown revisions, ambiguous historical prefixes and
dirty snapshots fail explicitly.

Existing milestone tags identify their original versions' equivalent source
snapshots. The complete measurement-publication record is carried by `main`.
