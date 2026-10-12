"""Historical source references work without the original Git object database."""
from __future__ import annotations

import contextlib
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from bench import gate
from bench.revisions import resolve_commit


class HistoricalRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repository"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        (self.repo / "source.py").write_text("value = 1\n")
        self.git("add", "source.py")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Source snapshot")
        self.first = self.git("rev-parse", "HEAD")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--allow-empty", "-qm", "Equivalent source snapshot")
        self.second = self.git("rev-parse", "HEAD")
        self.old = "1234567890abcdef1234567890abcdef12345678"
        self.mapping = self.repo / "docs" / "source-revisions.csv"
        self.mapping.parent.mkdir()
        self.write_mapping([(self.old, self.second)])

    def git(self, *args, cwd=None):
        return subprocess.check_output(["git", *args], cwd=cwd or self.repo, stderr=subprocess.DEVNULL, text=True).strip()

    def write_mapping(self, rows):
        with self.mapping.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["original_commit", "development_commit", "source_snapshot_sha256"])
            writer.writerows((old, new, "0" * 64) for old, new in rows)

    def test_missing_original_object_resolves_from_full_and_short_hashes(self):
        result = subprocess.run(["git", "cat-file", "-e", self.old], cwd=self.repo, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        for revision in (self.old, self.old[:7], self.old[:12], self.old.upper()):
            self.assertEqual(resolve_commit(revision, repo=self.repo), self.second)

    def test_mapping_is_preferred_when_original_object_still_exists(self):
        self.write_mapping([(self.first, self.second)])
        self.assertEqual(resolve_commit(self.first, repo=self.repo), self.second)

    def test_current_refs_work_without_a_mapping(self):
        self.mapping.unlink()
        self.assertEqual(resolve_commit("main", repo=self.repo), self.second)
        self.assertEqual(resolve_commit(self.first, repo=self.repo), self.first)

    def test_unknown_revisions_fail(self):
        with self.assertRaisesRegex(ValueError, "cannot be resolved"):
            resolve_commit("0" * 40, repo=self.repo)

    def test_ambiguous_original_prefix_fails(self):
        other = self.old[:7] + "f" * 33
        self.write_mapping([(self.old, self.second), (other, self.first)])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            resolve_commit(self.old[:7], repo=self.repo)
        self.assertEqual(resolve_commit(self.old, repo=self.repo), self.second)

    def test_dirty_snapshot_is_not_silently_replaced(self):
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            resolve_commit(self.old + "-dirty", repo=self.repo)

    def test_invalid_or_unavailable_mapping_target_fails(self):
        for target in ("main", "0" * 40):
            self.write_mapping([(self.old, target)])
            with self.assertRaises(ValueError):
                resolve_commit(self.old, repo=self.repo)

    def test_gate_checks_out_mapped_reference_and_removes_worktree_on_failure(self):
        baseline = self.repo / "gate_baseline.json"
        baseline.write_text(json.dumps({"reference_commit": self.old}))
        before = baseline.read_bytes()
        dest = self.root / "reference"
        resolved = lambda revision: resolve_commit(revision, repo=self.repo)
        with contextlib.chdir(self.repo), mock.patch.object(gate, "resolve_commit", side_effect=resolved):
            with self.assertRaisesRegex(RuntimeError, "measurement failed"):
                with gate.checkout(json.loads(baseline.read_text())["reference_commit"], str(dest)):
                    self.assertEqual(self.git("rev-parse", "HEAD", cwd=dest), self.second)
                    self.assertEqual((dest / "source.py").read_text(), "value = 1\n")
                    raise RuntimeError("measurement failed")
        self.assertFalse(dest.exists())
        self.assertEqual(baseline.read_bytes(), before)
        self.assertEqual(len(self.git("worktree", "list", "--porcelain").split("worktree "))-1, 1)


if __name__ == "__main__":
    unittest.main()
