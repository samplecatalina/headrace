"""The question set for recording agent trajectories: three task classes, equal shares.

The DR Tulu paper reports tool-call counts for three kinds of task: long-form
scholarly questions (about 3.5 calls per trajectory), SearchArena-style questions
(3.1) and BrowseComp-style short answers (8.6). The set takes:

- ``long``: OpenScholar prompts from ``rl-research/dr-tulu-rl-data`` (long-form);
- ``arena``: SearchArena prompts from the same file (long-form);
- ``browse``: the BrowseComp test set (OpenAI simple-evals; problems are stored
  encrypted and decrypted here exactly as dr-agent-lib's loader does).

With ``--exclude-trace``, questions of that SFT-derived agent trace are skipped, so
a recorded trace and the derived one do not share prompts. (The RL and SFT data
draw on the same prompt pools: most SearchArena prompts of the RL file also have
an SFT trajectory, so excluding the whole SFT file would leave too few.) Each class is sampled
in ``sha256(seed|id)`` order. ``dataset_name`` is what dr-agent-lib's
``auto_search_sft`` workflow uses to choose the answer-format instruction appended
to a question (``sqav2``: long form; ``browsecomp``: exact answer).

The output holds plaintext benchmark problems; keep it out of public repositories.

    python -m bench.trace_questions --out traces/questions.jsonl [--n 100] [--seed 0] [--download]
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

from bench.trace import file_sha256
from bench.trace_from_sft import git_commit, sample_key

RL_REPO = "rl-research/dr-tulu-rl-data"
RL_REVISION = "cb3afa5054d50f856104d939bf6fb939441028e2"
RL_FILE = "data/train-00000-of-00001.parquet"
RL_SHA256 = "da3f8955fa17a11117d353163db7b5f3d672637c2166d3383aefb9ba21413161"
RL_SOURCES = {
    "long": "rl_rag_train_os_0915_2k_search_rubric_longform_rubrics_adaptive_rubric",
    "arena": "rl_rag_train_sa_3k_longform_rubrics_adaptive_rubric",
}
BROWSECOMP_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
BROWSECOMP_SHA256 = "7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf"
DATASET_NAME = {"long": "sqav2", "arena": "sqav2", "browse": "browsecomp"}
INSTRUCTIONS = {"long": "long_form", "arena": "long_form", "browse": "exact_answer"}
CLASSES = ("long", "arena", "browse")


def derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def xor_b64(data: bytes, password: str) -> bytes:
    return bytes(a ^ b for a, b in zip(data, derive_key(password, len(data))))


def decrypt(ciphertext_b64: str, password: str) -> str:
    """BrowseComp's field encryption: base64 of the text XORed with a SHA-256-derived key."""
    return xor_b64(base64.b64decode(ciphertext_b64), password).decode()


def encrypt(plaintext: str, password: str) -> str:
    return base64.b64encode(xor_b64(plaintext.encode(), password)).decode()


def split_counts(n: int, classes: tuple[str, ...] = CLASSES) -> dict[str, int]:
    """``n`` split as evenly as possible, earlier classes taking the remainder."""
    base, rem = divmod(n, len(classes))
    return {c: base + (i < rem) for i, c in enumerate(classes)}


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def rl_questions(download: bool) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(RL_REPO, RL_FILE, repo_type="dataset", revision=RL_REVISION, local_files_only=not download)
    if file_sha256(path) != RL_SHA256:
        raise SystemExit(f"{path}: sha256 differs from the pinned {RL_SHA256}")
    out: dict[str, list[dict]] = {c: [] for c in RL_SOURCES}
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        for cls, src in RL_SOURCES.items():
            if r["source"] == src:
                q = r["messages"][-1]["content"]
                out[cls].append({"id": hashlib.md5(q.encode()).hexdigest(), "problem": q,
                                 "origin": {"repo_id": RL_REPO, "revision": RL_REVISION, "row": i, "source": src}})
    return out


def browsecomp_questions(cache: Path, download: bool) -> list[dict]:
    path = cache / "browse_comp_test_set.csv"
    if not path.exists():
        if not download:
            raise SystemExit(f"{path} missing; rerun with --download")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BROWSECOMP_URL, path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BROWSECOMP_SHA256:
        raise SystemExit(f"{path}: sha256 differs from the pinned {BROWSECOMP_SHA256}")
    out = []
    for i, r in enumerate(csv.DictReader(io.StringIO(data.decode()))):
        q = decrypt(r["problem"], r["canary"])
        out.append({"id": hashlib.md5(q.encode()).hexdigest(), "problem": q,
                    "origin": {"url": BROWSECOMP_URL, "sha256": BROWSECOMP_SHA256, "row": i}})
    return out


def trace_questions(trace_path: str, download: bool) -> set[str]:
    """Normalized question texts of the trajectories in an SFT-derived trace."""
    from bench.trace import load_trace
    from bench.trace_from_sft import dataset_file

    trajs, _ = load_trace(trace_path)
    ids = {t.question_id for t in trajs}
    out = set()
    with open(dataset_file(download)) as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in ids:
                out.add(normalize(r["question"]))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output path, NAME.jsonl (meta written as NAME.meta.json)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-trace", help="skip the questions of this SFT-derived trace")
    ap.add_argument("--cache", default=None, help="where the BrowseComp CSV is kept (default $HF_HOME/browsecomp)")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args(argv)
    if not a.out.endswith(".jsonl"):
        ap.error("--out must end in .jsonl")
    import os

    cache = Path(a.cache or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "browsecomp")

    pools = rl_questions(a.download)
    pools["browse"] = browsecomp_questions(cache, a.download)
    excluded_q = trace_questions(a.exclude_trace, a.download) if a.exclude_trace else set()

    counts = split_counts(a.n)
    rows, skipped = [], {}
    for cls in CLASSES:
        pool = sorted(pools[cls], key=lambda q: sample_key(a.seed, q["id"]))
        fresh = [q for q in pool if normalize(q["problem"]) not in excluded_q]
        skipped[cls] = len(pool) - len(fresh)
        if len(fresh) < counts[cls]:
            raise SystemExit(f"class {cls}: {len(fresh)} questions < {counts[cls]}")
        for q in fresh[: counts[cls]]:
            rows.append({"id": q["id"], "class": cls, "dataset_name": DATASET_NAME[cls],
                         "instructions": INSTRUCTIONS[cls], "problem": q["problem"], "origin": q["origin"]})

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "generator": {"script": "bench/trace_questions.py", "args": vars(a), "git_commit": git_commit()},
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": [
            {"repo_id": RL_REPO, "revision": RL_REVISION, "file": RL_FILE, "sha256": RL_SHA256},
            {"url": BROWSECOMP_URL, "sha256": BROWSECOMP_SHA256},
        ],
        "classes": {c: {"count": counts[c], "pool": len(pools[c]), "skipped_as_in_excluded_trace": skipped[c],
                        "dataset_name": DATASET_NAME[c], "instructions": INSTRUCTIONS[c]} for c in CLASSES},
        "excluded_trace": a.exclude_trace,
        "questions": len(rows),
        "jsonl_sha256": file_sha256(out),
    }
    out.with_name(out.name[: -len(".jsonl")] + ".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{out}: {len(rows)} questions " + ", ".join(f"{c} {counts[c]}" for c in CLASSES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
