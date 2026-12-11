# Working notes

Internal design and review notes from development, kept for provenance. They
describe the code at the time they were written and are not kept up to date;
the README and `semantic_error_spec.md` describe current behaviour.

- `misnomer-review.md`: code review of v0.1.0 (single-commit state) listing
  actionable fixes. Cited by `tests/test_strict.py` (item 1.1).
- `issue-multi-token-perplexity-deflation.md`: bug report on multi-token words
  receiving deflated perplexity, addressed by the full-word surprisal contrast
  in scorer v1.1.
- `information_budget_revision.md`: draft specification (v0.1) for
  information-budget scoring, adapted from Chlon et al. (arXiv:2509.11208).
