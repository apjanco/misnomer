"""Model reuse, coverage fields and the medieval-latin-script profile.

Uses model names that do not exist, so the LM and embedder fall back to their
proxies: these tests need no downloads and run in well under a second.
"""

from __future__ import annotations

import pytest

import misnomer
import misnomer.scorer as scorer_mod
from misnomer import Scorer, ScorerConfig, clear_model_cache, score
from misnomer.classifier import classify_substitution_v2
from misnomer.traditions import builtin_traditions

OFFLINE = {"lm_model": "misnomer-test/no-such-lm", "embedder_model": "misnomer-test/no-such-embedder"}


@pytest.fixture
def count_lm_loads(monkeypatch):
    loads = []
    real = scorer_mod.LMScorer

    class CountingLM(real):
        def __init__(self, config):
            loads.append(config.lm_model)
            super().__init__(config)

    monkeypatch.setattr(scorer_mod, "LMScorer", CountingLM)
    clear_model_cache()
    yield loads
    clear_model_cache()


def test_score_reuses_models(count_lm_loads):
    cfg = ScorerConfig(**OFFLINE)
    for _ in range(5):
        score("The house stood in the field.", "The horse stood in the field.", config=cfg)
    assert len(count_lm_loads) == 1


def test_score_reloads_for_a_different_config(count_lm_loads):
    score("a b", "a c", config=ScorerConfig(**OFFLINE))
    score("a b", "a c", config=ScorerConfig(**OFFLINE, dictionary_lang="fr"))
    assert len(count_lm_loads) == 2


def test_clear_model_cache(count_lm_loads):
    cfg = ScorerConfig(**OFFLINE)
    score("a b", "a c", config=cfg)
    clear_model_cache()
    score("a b", "a c", config=cfg)
    assert len(count_lm_loads) == 2


def test_scorer_matches_score():
    cfg = ScorerConfig(**OFFLINE)
    pair = ("The steed stood in the field.", "The horse stood in the field.")
    a = Scorer(cfg).score(*pair).model_dump()
    b = score(*pair, config=cfg).model_dump()
    assert a == b


def test_public_api():
    assert {"Scorer", "clear_model_cache"} <= set(misnomer.__all__)


def test_coverage_full_transcription():
    r = score("The house stood in the field.", "The horse stood in the field.", config=ScorerConfig(**OFFLINE))
    assert (r.reference_word_count, r.predicted_word_count) == (6, 6)
    assert (r.substitution_count, r.insertion_count, r.deletion_count) == (1, 0, 0)
    assert r.coverage == 1.0
    assert r.length_ratio == 1.0


def test_coverage_truncated_transcription():
    # a transcription that stopped after the first words: fewer substitutions
    # to count, so coverage is what shows the problem
    r = score("The house", "The house stood in the field by the old gate.", config=ScorerConfig(**OFFLINE))
    assert r.reference_word_count == 10
    assert r.deletion_count == 8
    assert r.coverage == pytest.approx(0.2)
    assert r.length_ratio == pytest.approx(0.2)
    assert r.semantic_error_count == 0


def test_coverage_repetition_loop():
    r = score("the the the the the the the the", "the house", config=ScorerConfig(**OFFLINE))
    assert r.length_ratio == 4.0
    assert r.insertion_count == 6


def test_coverage_refusal():
    r = score("I'm sorry, I cannot transcribe this image.", "The house stood in the field.",
              config=ScorerConfig(**OFFLINE))
    assert r.is_refusal
    assert r.reference_word_count == 6
    assert r.deletion_count == 6
    assert r.coverage == 0.0


def test_coverage_counts_agree_with_word_scores():
    r = score("A large hound slept near the gate today.", "A small hound slept near the door.",
              config=ScorerConfig(**OFFLINE))
    kinds = [w.alignment_type for w in r.word_scores]
    assert r.substitution_count == kinds.count("SUBSTITUTION")
    assert r.insertion_count == kinds.count("INSERTION")
    assert r.deletion_count == kinds.count("DELETION")
    assert r.reference_word_count == len(kinds) - kinds.count("INSERTION")


MEDIEVAL = builtin_traditions()["medieval-latin-script"]


@pytest.mark.parametrize(
    "predicted,truth,expected",
    [
        ("devant", "deuant", "NORMALIZATION"),          # u/v
        ("soit", "soıt", "NORMALIZATION"),              # dotless i
        ("de", "ꝺe", "NORMALIZATION"),                  # insular d
        ("mort", "moꝛt", "NORMALIZATION"),              # r rotunda
        ("ꝺe", "de", "ARCHAIZING"),                     # letter form written in
        ("victorieuses", "uictorieuses", "NORMALIZATION"),
        ("grand", "grãd", "SEMANTIC"),                  # abbreviation: not a letter variant
    ],
)
def test_medieval_profile(predicted, truth, expected):
    cfg = ScorerConfig(tradition="medieval-latin-script")
    assert classify_substitution_v2(predicted, truth, 0.9, cfg, None, MEDIEVAL) == expected


def test_medieval_profile_is_opt_in():
    # the default "modern" profile applies no period equivalences
    cfg = ScorerConfig()
    assert classify_substitution_v2("de", "ꝺe", 0.9, cfg, None, None) != "NORMALIZATION"


def test_builtin_markers_loaded():
    assert "ꝺ" in MEDIEVAL.markers
    assert builtin_traditions()["modern"].markers == frozenset()
