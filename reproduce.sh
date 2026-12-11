#!/usr/bin/env bash
# Reproduce the misnomer IAM evaluation tables.
#
#   ./reproduce.sh          smoke run: every 100th IAM line (~104 lines x 10 systems)
#   FULL=1 ./reproduce.sh   full run: all 10,373 lines x 10 systems
#
# Requires: uv, git-lfs (data already pulled), internet access on first run.
# Downloads from the Hugging Face Hub into its cache: the scorer models
# Qwen/Qwen2.5-0.5B and sentence-transformers/all-MiniLM-L6-v2 (~1.1 GB) and
# the IAM ground truth, Teklia/IAM-line at a pinned revision (~254 MB).
# Outputs go to ./outputs/.
set -euo pipefail
cd "$(dirname "$0")"

# Fail early if the LFS data has not been pulled (pointer files are ~130 bytes).
if head -c 40 evaluation/tesseract_results.jsonl | grep -q "git-lfs"; then
  echo "evaluation/*.jsonl are Git LFS pointers. Run: git lfs install && git lfs pull" >&2
  exit 1
fi

UV=(--frozen --all-extras --group eval)
uv sync "${UV[@]}"

OUT=outputs
SAMPLE=(--sample-every 100)
if [[ "${FULL:-0}" == "1" ]]; then
  OUT=outputs/full
  SAMPLE=()
fi

uv run "${UV[@]}" python evaluation/rescore_iam.py --out "$OUT/rescored" \
  "${SAMPLE[@]}" --device auto --dtype float32 --allow-download
uv run "${UV[@]}" python evaluation/analysis.py "$OUT/rescored" --out "$OUT"

echo "Done. Tables: $OUT/summary_table.txt, $OUT/sensitivity_tables.txt"
