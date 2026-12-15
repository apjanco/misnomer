"""The batched fast path computes what the per-substitution reference path does."""

import random

import pytest

from misnomer import ScorerConfig
from misnomer.models.lm import LMScorer, _word_token_indices

TEXT = (
    "In the second year the committee published its findings and the town council "
    "voted on the 14 of May 1832 to preserve the old bridge for another century while "
    "the bishop of Winchester wrote that the parish registers were incomplete"
)


@pytest.fixture(scope="module")
def lm() -> LMScorer:
    lm = LMScorer(ScorerConfig(strict=True))
    if not lm.is_transformer_backed:
        pytest.skip("LM not available")
    return lm


def test_many_substitutions_match_reference(lm: LMScorer) -> None:
    """Single- and multi-token predictions at many positions in one document,
    so several rows share each continuation batch."""
    words = TEXT.split()
    rng = random.Random(0)
    replacements = ["counsel", "Winchestre", "1823", "registres", "publishd", "bridg", "centurie", "x", "the"]
    subs = {i: rng.choice(replacements) for i in rng.sample(range(1, len(words)), 15)}
    fast = lm.substitution_surprisals(words, subs)
    reference = lm._substitution_surprisals_legacy(words, subs)
    for i in subs:
        assert fast[i] is not None and reference[i] is not None
        assert fast[i] == pytest.approx(reference[i], abs=2e-3), (words[i], subs[i])


def test_small_memory_budget_gives_same_result(lm: LMScorer) -> None:
    """One row per batch (tiny budget) and many rows per batch agree."""
    words = TEXT.split()
    fp = lm._full_pass(" ".join(words))
    tok = lm.tokenizer
    requests = [(5, tok(" registres", add_special_tokens=False)["input_ids"]),
                (12, tok(" Winchestre", add_special_tokens=False)["input_ids"]),
                (20, tok(" centurie", add_special_tokens=False)["input_ids"])]
    batched = lm._continuation_log_probs(fp, requests)
    one_by_one = lm._continuation_log_probs(fp, requests, memory_budget=1)
    assert batched == pytest.approx(one_by_one, abs=1e-3)


def test_word_token_indices_matches_brute_force() -> None:
    rng = random.Random(1)
    for _ in range(50):
        pos, offsets = 0, []
        for _ in range(rng.randint(1, 40)):
            length = rng.randint(0, 4)
            offsets.append([pos, pos + length])
            pos += length
        spans, cursor = [], 0
        while cursor < pos:
            start = cursor + rng.randint(0, 2)
            end = start + rng.randint(1, 5)
            spans.append((start, end))
            cursor = end + 1
        brute = [[t for t, (s, e) in enumerate(offsets) if e > ws and s < we] for ws, we in spans]
        assert _word_token_indices(offsets, spans) == brute
