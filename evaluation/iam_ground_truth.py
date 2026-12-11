"""IAM line ground truth, fetched from a pinned Hugging Face revision.

The per-system ``evaluation/*_results.jsonl`` files do not carry the IAM
ground-truth text: the IAM Handwriting Database may be used for non-commercial
research only and is distributed behind registration, so this repository does
not redistribute it (see README_DATA.md, "License"). Instead every script joins
the predictions to the ground truth by row index at run time.

Row index = position in the concatenation of the ``Teklia/IAM-line`` splits
train + validation + test, in that order (6,482 + 976 + 2,915 = 10,373). The
revision is pinned and the joined text is checked against a SHA-256, so a
changed upstream dataset fails loudly instead of silently shifting rows.

First call downloads the three parquet files (~254 MB; they also hold the line
images) into the Hugging Face cache; later calls read from the cache. Needs
``pyarrow`` (``uv sync --group eval``).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

REPO_ID = "Teklia/IAM-line"
REVISION = "fbdad97500ce54635c0d1ba306bf535cb40656cf"  # 2024-03-14
SPLITS = ("train", "validation", "test")
N_LINES = 10373
# sha256 of "\n".join(texts) over the concatenated splits, UTF-8
TEXT_SHA256 = "906cd47e36c654e936de63404b6e89595af951b62d1f926313aa6f13ec678451"


@lru_cache(maxsize=1)
def load_iam_ground_truth() -> tuple[str, ...]:
    """Return the 10,373 IAM line transcriptions, indexed by row index."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit(
            "pyarrow is required to read the IAM ground truth: uv sync --group eval"
        ) from exc
    from huggingface_hub import hf_hub_download

    texts: list[str] = []
    for split in SPLITS:
        path = hf_hub_download(REPO_ID, f"data/{split}.parquet",
                               repo_type="dataset", revision=REVISION)
        texts += pq.read_table(path, columns=["text"]).column("text").to_pylist()

    if len(texts) != N_LINES:
        raise ValueError(f"{REPO_ID}@{REVISION}: expected {N_LINES} lines, got {len(texts)}")
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    if digest != TEXT_SHA256:
        raise ValueError(f"{REPO_ID}@{REVISION}: ground-truth hash {digest} != {TEXT_SHA256}")
    return tuple(texts)


def provenance() -> dict:
    """Ground-truth source, for run manifests."""
    return {"repo_id": REPO_ID, "revision": REVISION, "splits": list(SPLITS),
            "n_lines": N_LINES, "text_sha256": TEXT_SHA256}
