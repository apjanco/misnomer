# Archive

Exploratory code kept for the record. **Nothing here runs against the
current tree**, and none of it is part of the reproduction workflow
(`reproduce.sh`, `codecheck.yml`).

Both items read data files that were removed on 2026-12-11 because they
embedded IAM Handwriting Database ground truth (non-commercial research use
only; see `evaluation/README_DATA.md`, "License" and "Removed files"):

- `evaluation/full_eval_noteboot.ipynb` read `evaluation/full_eval_results.jsonl`,
  a self-appended composite that was already quarantined as unreliable.
- `scripts/false_negatives/` (`analyse.py`, `analysis.ipynb`) read
  `full_eval_results.jsonl` and wrote `evaluation/false_negatives_analysis.jsonl`.
  `analyse.py` also needs `pandas`, `srsly`, `tqdm`, `portkey_ai`, and a
  `PORTKEY_API_KEY`, none of which are project dependencies.

To run them, check out a commit before the removal (e.g. `fa02bbf`), where the
data files still exist; relative paths inside the files assume their original
locations (`evaluation/`, `scripts/false_negatives/`).
