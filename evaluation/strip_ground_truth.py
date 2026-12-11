"""One-off migration (2026-12-11): remove IAM ground truth from the results files.

The per-system ``*_results.jsonl`` files originally embedded each line's IAM
ground-truth text. IAM may be used for non-commercial research only and is
distributed behind registration, so the text is now fetched at run time from
a pinned Teklia/IAM-line revision (``iam_ground_truth.py``) instead.

Safety checks, per file, before anything is written:
  1. every embedded ``ground_truth`` equals the fetched text at its row index;
  2. re-serializing each original record reproduces the original line byte for
     byte, so dropping the ``ground_truth`` key is the only change made.

Idempotent: files without ``ground_truth`` are left untouched.

    uv run --group eval python evaluation/strip_ground_truth.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from iam_ground_truth import load_iam_ground_truth  # evaluation/ (script dir)
from rescore_iam import EVAL_DIR, MODELS, resolve_index

STYLES = (
    {"ensure_ascii": True},
    {"ensure_ascii": False},
    {"ensure_ascii": True, "separators": (",", ":")},
    {"ensure_ascii": False, "separators": (",", ":")},
)


def _style_for(lines: list[str]) -> dict:
    for style in STYLES:
        if all(json.dumps(json.loads(ln), **style) == ln for ln in lines):
            return style
    raise ValueError("no JSON serialization style reproduces the file byte for byte")


def strip_file(path: Path, iam_gt: tuple[str, ...]) -> int:
    raw = path.read_text(encoding="utf-8")
    lines = [ln for ln in raw.split("\n") if ln.strip()]
    records = [json.loads(ln) for ln in lines]
    if not any("ground_truth" in r for r in records):
        return 0
    bad = [resolve_index(r) for r in records
           if "ground_truth" in r and r["ground_truth"] != iam_gt[resolve_index(r)]]
    if bad:
        raise ValueError(f"{path.name}: ground_truth differs from IAM at {bad[:10]}")
    style = _style_for(lines)
    for r in records:
        r.pop("ground_truth", None)
    trailing = "\n" if raw.endswith("\n") else ""
    path.write_text("\n".join(json.dumps(r, **style) for r in records) + trailing,
                    encoding="utf-8")
    return len(records)


def main() -> int:
    iam_gt = load_iam_ground_truth()
    for name in MODELS.values():
        n = strip_file(EVAL_DIR / name, iam_gt)
        print(f"{name}: {'stripped ' + str(n) + ' rows' if n else 'already clean'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
