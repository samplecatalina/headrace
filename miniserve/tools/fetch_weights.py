"""Download pinned model snapshots into $HF_HOME.

Usage: ``python -m miniserve.tools.fetch_weights [--tokenizer-only] [NAME ...]``
(default: 0.6B). Names are the keys of ``miniserve.model.weights.MODELS``.
"""

import sys

from miniserve.model.weights import MODELS, model_path, spec_for


def main(argv: list[str] | None = None) -> int:
    args = list(argv or [])
    if any(a in ("-h", "--help") for a in args):
        print(f"usage: python -m miniserve.tools.fetch_weights [--tokenizer-only] [NAME ...]; names: {' '.join(sorted(MODELS))}")
        return 0
    weights = "--tokenizer-only" not in args
    names = [a for a in args if a != "--tokenizer-only"] or ["0.6B"]
    for name in names:
        spec = spec_for(name)
        path = model_path(spec, download=True, weights=weights)
        print(f"{spec.repo_id}@{spec.revision} -> {path}{'' if weights else ' (tokenizer only)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
