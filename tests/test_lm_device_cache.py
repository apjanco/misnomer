"""Regression tests: fast-path surprisals agree with the reference path,
models honour ScorerConfig.device, and score()'s cache is immune to config
mutation."""

import pytest

import misnomer
from misnomer import ScorerConfig
from misnomer.models.embedder import Embedder
from misnomer.models.lm import LMScorer

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def lm() -> LMScorer:
    lm = LMScorer(ScorerConfig(strict=True))
    if not lm.is_transformer_backed:
        pytest.skip("LM not available")
    return lm


@pytest.mark.parametrize(
    ("text", "position", "predicted"),
    [
        # Qwen emits the space before a digit as a token of its own
        ("in the year 1832 the king", 3, "l832"),
        ("in the year 1832 the king", 3, "1833"),
        ("he paid 25 pounds for it", 2, "26"),
        ("on 3 May 1832 at 10 o'clock", 1, "8"),
        # the space is folded into the word's first token
        ("The horse stood in the field", 1, "house"),
        ("The horse stood in the field", 1, "steed"),
        ("le roi de France vint", 3, "Franche"),
    ],
)
def test_fast_surprisals_match_reference(lm: LMScorer, text: str, position: int, predicted: str) -> None:
    words = text.split()
    fast = lm.substitution_surprisals(words, {position: predicted})[position]
    reference = lm._substitution_surprisals_legacy(words, {position: predicted})[position]
    assert fast is not None and reference is not None
    assert fast == pytest.approx(reference, abs=1e-3)


def test_default_config_keeps_embedder_on_cpu() -> None:
    embedder = Embedder(ScorerConfig())
    if not embedder.is_model_backed:
        pytest.skip("embedder not available")
    assert embedder.resolved_device == "cpu"
    assert str(embedder._model.device) == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_embedder_follows_cuda_device() -> None:
    embedder = Embedder(ScorerConfig(device="cuda"))
    if not embedder.is_model_backed:
        pytest.skip("embedder not available")
    assert str(embedder._model.device).startswith("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_first_token_surprisal_on_cuda() -> None:
    cuda_lm = LMScorer(ScorerConfig(device="cuda", strict=True))
    if not cuda_lm.is_transformer_backed:
        pytest.skip("LM not available")
    cpu_lm = LMScorer(ScorerConfig(strict=True))
    on_cuda = cuda_lm.first_token_surprisal("The horse stood in the", "field")
    on_cpu = cpu_lm.first_token_surprisal("The horse stood in the", "field")
    assert on_cuda is not None and on_cpu is not None
    assert on_cuda == pytest.approx(on_cpu, abs=1e-3)


def test_score_cache_ignores_later_config_mutation() -> None:
    misnomer.clear_model_cache()
    cfg = ScorerConfig(scorer_version="1.1")
    misnomer.score("a b", "a c", config=cfg)
    cfg.scorer_version = "1.0"  # mutate after use
    misnomer.score("a b", "a c", config=cfg)
    report = misnomer.score("a b", "a c", config=ScorerConfig(scorer_version="1.1"))
    assert report.scorer_version == "1.1"
