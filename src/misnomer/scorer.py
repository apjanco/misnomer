from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from rapidfuzz.distance import Levenshtein

from misnomer.aligner import align_words, char_edit_distance, tokenize_words
from misnomer.anchor import WordAnchors
from misnomer.classifier import SpellDictionary, classify_substitution, classify_substitution_v2
from misnomer.traditions import resolve_tradition
from misnomer.composite import composite_score, contrast_to_override_risk, normalize_perplexities
from misnomer.config import ScorerConfig
from misnomer.models.embedder import Embedder
from misnomer.models.lm import LMScorer
from misnomer.preprocess import preprocess
from misnomer.report import SemanticErrorReport, ScorerMode, WordScore, DocumentErrorType


class StrictModeError(RuntimeError):
    """Raised when strict=True but the full scorer stack is unavailable."""


def _enforce_strict(
    cfg: ScorerConfig,
    lm: LMScorer,
    embedder: Embedder,
    dictionary: SpellDictionary | None = None,
) -> None:
    if not cfg.strict:
        return
    missing: list[str] = []
    if not lm.is_transformer_backed:
        missing.append(f"LM {cfg.lm_model!r} (frequency-proxy fallback active)")
    if not embedder.is_model_backed:
        missing.append(
            f"embedder {cfg.resolved_embedder_model()!r} (char-similarity fallback active)"
        )
    if cfg.gates_active and (dictionary is None or not dictionary.available):
        missing.append(
            f"dictionary {cfg.dictionary_lang!r} (GARBLE gate off; install misnomer[gates])"
        )
    if missing:
        raise StrictModeError(
            "strict mode requires the full scorer stack; unavailable: "
            + "; ".join(missing)
            + ". Install `misnomer[model]`, pre-download the models, or set allow_download=True."
        )


def _frequency_weight(word: str, counts: dict[str, int]) -> float:
    freq = counts.get(word, 1)
    return 1.0 / float(freq)


def _build_dictionary(cfg: ScorerConfig) -> SpellDictionary | None:
    return SpellDictionary(cfg.dictionary_lang) if cfg.gates_active else None


def _score_with_models(
    predicted: str | None,
    ground_truth: str | None,
    lm: LMScorer,
    embedder: Embedder,
    cfg: ScorerConfig,
    metadata: dict[str, object] | None = None,
    dictionary: SpellDictionary | None = None,
) -> SemanticErrorReport:
    """Core scoring logic. Accepts pre-built model instances so callers can
    amortize the model-loading cost across many document pairs."""
    _enforce_strict(cfg, lm, embedder, dictionary)
    ground_truth = ground_truth or ""

    profile = resolve_tradition(cfg) if cfg.gates_active else None

    pre = preprocess(predicted, reference=ground_truth)
    predicted = pre.text

    # Canonically equivalent texts must score as identical: NFD and NFC
    # spellings of the same word are the same text.
    nfc_pred = unicodedata.normalize("NFC", predicted)
    nfc_gt = unicodedata.normalize("NFC", ground_truth)
    if (nfc_pred, nfc_gt) != (predicted, ground_truth):
        predicted, ground_truth = nfc_pred, nfc_gt
        pre.transformations.append("nfc_normalize")

    # An empty response to an empty reference (a blank page read as blank)
    # is correct, not a refusal: score it on the ordinary path.
    if pre.is_refusal and not predicted.strip() and not ground_truth.strip():
        pre.is_refusal = False

    if pre.is_refusal:
        refusal_cer = Levenshtein.distance(predicted, ground_truth) / max(1, len(ground_truth))
        refusal_gt_words = len(tokenize_words(ground_truth, tokenizer=lm.tokenizer))
        return SemanticErrorReport(
            predicted_text=predicted,
            ground_truth_text=ground_truth,
            scorer_version=cfg.scorer_version,
            lm_model=lm.resolved_model_name,
            embedder_model=embedder.resolved_model_name,
            scorer_mode="text_only",
            word_scores=[],
            document_score=1.0,
            semantic_error_count=0,
            obvious_error_count=0,
            wer=1.0,
            cer=refusal_cer,
            insertion_ratio=0.0,
            substitution_rate=1.0,
            document_embedding_similarity=None,
            document_error_type="refusal",
            is_refusal=True,
            reference_word_count=refusal_gt_words,
            predicted_word_count=0,
            deletion_count=refusal_gt_words,
            coverage=0.0 if refusal_gt_words else 1.0,
            length_ratio=0.0,
            strict=cfg.strict,
            tradition=profile.name if profile else None,
            preprocessing_applied=pre.transformations,
            metadata=metadata or {},
        )

    alignment = align_words(predicted, ground_truth, tokenizer=lm.tokenizer)

    gt_words = tokenize_words(ground_truth, tokenizer=lm.tokenizer)
    gt_counts: dict[str, int] = {}
    for w in gt_words:
        gt_counts[w] = gt_counts.get(w, 0) + 1

    # Determine operational tier based on available backends.
    if lm.is_transformer_backed and embedder.is_model_backed:
        scorer_mode: ScorerMode = "full"
    elif lm.is_transformer_backed:
        scorer_mode = "standard"
    else:
        scorer_mode = "text_only"

    gt_perplexities = lm.word_perplexities(gt_words)
    substitution_gt_indices: list[int] = []
    substitution_words: dict[int, str] = {}

    # v1.1: character anchoring over the raw strings, valid only when its
    # whitespace tokenization reproduces the alignment's token sequences
    # exactly (else anchor fields stay None — safe degradation).
    anchors: WordAnchors | None = None
    if cfg.gates_active:
        candidate = WordAnchors(predicted, ground_truth)
        align_pred = [it.predicted_word for it in alignment
                      if it.alignment_type in {"MATCH", "SUBSTITUTION", "INSERTION"}]
        align_gt = [it.ground_truth_word for it in alignment
                    if it.alignment_type in {"MATCH", "SUBSTITUTION", "DELETION"}]
        if candidate.pred_texts() == align_pred and candidate.gt_texts() == align_gt:
            anchors = candidate

    # (anchor_confidence, segmentation) per substitution, in alignment order
    anchor_info: list[tuple[float | None, str | None]] = []

    gt_idx = -1
    pred_idx = -1
    for item in alignment:
        if item.alignment_type in {"MATCH", "SUBSTITUTION", "INSERTION"}:
            pred_idx += 1
        if item.alignment_type in {"MATCH", "SUBSTITUTION", "DELETION"}:
            gt_idx += 1
        if item.alignment_type == "SUBSTITUTION":
            substitution_gt_indices.append(gt_idx)
            if anchors is not None:
                confidence, segmentation = anchors.describe(pred_idx, gt_idx)
            else:
                confidence, segmentation = None, None
            anchor_info.append((confidence, segmentation))
            # segmentation events are not readings: no Δ is computed for them
            if segmentation is None:
                substitution_words[gt_idx] = item.predicted_word

    substitution_raw_perplexities = [gt_perplexities[i] for i in substitution_gt_indices]
    substitution_norm_perplexities = normalize_perplexities(substitution_raw_perplexities)

    # v1.1: full-word surprisals per substituted position, one batched call
    # per document; Δ and the surprisal-contrast fields both derive from it,
    # so delta == −surprisal_contrast by construction.
    surprisal_pairs: dict[int, tuple[float, float] | None] = {}
    deltas: dict[int, float | None] = {}
    if cfg.gates_active and substitution_words:
        surprisal_pairs = lm.substitution_surprisals(gt_words, substitution_words)
        deltas = {
            i: (None if pair is None else pair[0] - pair[1])
            for i, pair in surprisal_pairs.items()
        }

    # Embedding similarity of every substituted pair, in one batched call.
    sub_similarities: list[float] = []
    if embedder.is_model_backed:
        sub_similarities = embedder.similarities(
            [(it.predicted_word, it.ground_truth_word) for it in alignment
             if it.alignment_type == "SUBSTITUTION"]
        )

    word_scores: list[WordScore] = []
    class_counts: Counter[str] = Counter()
    substitutions = 0
    insertions = 0
    deletions = 0

    subst_cursor = 0
    weighted_sum = 0.0
    weight_total = 0.0

    for item in alignment:
        distance = char_edit_distance(item.predicted_word, item.ground_truth_word)

        if item.alignment_type == "MATCH":
            ws = WordScore(
                predicted_word=item.predicted_word,
                ground_truth_word=item.ground_truth_word,
                alignment_type="MATCH",
                embedding_similarity=1.0,
                composite_score=0.0,
                char_edit_distance=distance,
            )
            word_scores.append(ws)
            continue

        if item.alignment_type == "SUBSTITUTION":
            substitutions += 1
            position = substitution_gt_indices[subst_cursor]
            perplexity = substitution_raw_perplexities[subst_cursor]
            normalized_perplexity = substitution_norm_perplexities[subst_cursor]
            subst_cursor += 1

            # Surprisal contrast (scorer_version >= 1.1). Both candidates are
            # scored under the SAME gold left-context so the intrinsic rarity of
            # the slot cancels in the difference; Δ = S(pred) − S(gold) < 0 is
            # the language-prior-override signature. Values come from the one
            # batched full-word computation above (surprisal_contrast == −delta);
            # segmentation events, which are alignment facts rather than
            # readings, get no contrast — consistent with delta.
            # The empty surprisal_pairs dict keeps a pinned scorer_version="1.0"
            # bit-identical: fields stay None and the composite's perplexity
            # leg falls back to the gold-only normalized perplexity.
            surprisal_gold: float | None = None
            surprisal_pred: float | None = None
            surprisal_contrast: float | None = None
            override_risk: float | None = None
            if cfg.use_surprisal_contrast:
                pair = surprisal_pairs.get(position)
                if pair is not None:
                    surprisal_gold, surprisal_pred = pair
                    surprisal_contrast = surprisal_pred - surprisal_gold
                    override_risk = contrast_to_override_risk(
                        surprisal_contrast, cfg.contrast_temperature
                    )

            similarity: float | None = (
                sub_similarities[subst_cursor - 1] if embedder.is_model_backed else None
            )

            confidence, segmentation = (
                anchor_info[subst_cursor - 1] if cfg.gates_active else (None, None)
            )
            if segmentation is not None:
                error_type = "SEGMENTATION"
            elif cfg.gates_active:
                error_type = classify_substitution_v2(
                    item.predicted_word,
                    item.ground_truth_word,
                    similarity,
                    cfg,
                    dictionary,
                    profile=profile,
                )
            elif similarity is not None:
                error_type = classify_substitution(similarity, cfg.semantic_threshold)
            else:
                error_type = None

            # Perplexity leg of the composite: the signed-contrast override risk
            # when available (word not at position 0, contrast enabled), else
            # the gold-only normalized perplexity (scorer 1.0 behaviour).
            perplexity_leg = override_risk if override_risk is not None else normalized_perplexity
            score_value = composite_score(
                perplexity_leg,
                similarity,
                perplexity_weight=cfg.perplexity_weight,
                semantic_weight=cfg.semantic_weight,
            )

            if error_type is not None:
                class_counts[error_type] += 1

            wt = _frequency_weight(item.ground_truth_word, gt_counts)
            weighted_sum += score_value * wt
            weight_total += wt

            ws = WordScore(
                predicted_word=item.predicted_word,
                ground_truth_word=item.ground_truth_word,
                alignment_type="SUBSTITUTION",
                error_type=error_type,
                perplexity=perplexity,
                embedding_similarity=similarity,
                composite_score=score_value,
                char_edit_distance=distance,
                delta=deltas.get(position) if cfg.gates_active else None,
                context_words=position if cfg.gates_active else None,
                anchor_confidence=confidence,
                surprisal_gold=surprisal_gold,
                surprisal_pred=surprisal_pred,
                surprisal_contrast=surprisal_contrast,
                override_risk=override_risk,
            )
            word_scores.append(ws)
            continue

        if item.alignment_type == "INSERTION":
            insertions += 1
            word_scores.append(
                WordScore(
                    predicted_word=item.predicted_word,
                    ground_truth_word=item.ground_truth_word,
                    alignment_type="INSERTION",
                    embedding_similarity=0.0,
                    composite_score=0.0,
                    char_edit_distance=distance,
                )
            )
            continue

        deletions += 1
        word_scores.append(
            WordScore(
                predicted_word=item.predicted_word,
                ground_truth_word=item.ground_truth_word,
                alignment_type="DELETION",
                embedding_similarity=0.0,
                composite_score=0.0,
                char_edit_distance=distance,
            )
        )

    document_score = (weighted_sum / weight_total) if weight_total > 0 else 0.0
    wer = (substitutions + insertions + deletions) / max(1, len(gt_words))

    gt_chars = len(ground_truth)
    cer = Levenshtein.distance(predicted, ground_truth) / max(1, gt_chars)

    pred_words = tokenize_words(predicted, tokenizer=lm.tokenizer)
    insertion_ratio = insertions / max(1, len(pred_words))
    substitution_rate = substitutions / max(1, len(gt_words))

    doc_sim = embedder.document_similarity(predicted, ground_truth)

    semantic_error_count = class_counts["SEMANTIC"]
    obvious_error_count = class_counts["OBVIOUS"]

    def _document_error_type() -> DocumentErrorType:
        if (
            doc_sim is not None
            and doc_sim < cfg.hallucination_similarity_threshold
            and substitution_rate >= cfg.hallucination_substitution_rate_threshold
        ):
            return "hallucinated"
        if semantic_error_count > 0 or obvious_error_count > 0 or wer > 0:
            return "partial"
        return "correct"

    return SemanticErrorReport(
        predicted_text=predicted,
        ground_truth_text=ground_truth,
        scorer_version=cfg.scorer_version,
        lm_model=lm.resolved_model_name,
        embedder_model=embedder.resolved_model_name,
        scorer_mode=scorer_mode,
        word_scores=word_scores,
        document_score=document_score,
        semantic_error_count=semantic_error_count,
        obvious_error_count=obvious_error_count,
        numeric_error_count=class_counts["NUMERIC"],
        normalization_count=class_counts["NORMALIZATION"],
        archaizing_count=class_counts["ARCHAIZING"],
        garble_count=class_counts["GARBLE"],
        homoglyph_count=class_counts["HOMOGLYPH"],
        segmentation_count=class_counts["SEGMENTATION"],
        wer=wer,
        cer=cer,
        insertion_ratio=insertion_ratio,
        substitution_rate=substitution_rate,
        document_embedding_similarity=doc_sim,
        document_error_type=_document_error_type(),
        is_refusal=False,
        reference_word_count=len(gt_words),
        predicted_word_count=len(pred_words),
        substitution_count=substitutions,
        insertion_count=insertions,
        deletion_count=deletions,
        coverage=1.0 - deletions / len(gt_words) if gt_words else 1.0,
        length_ratio=len(pred_words) / max(1, len(gt_words)),
        strict=cfg.strict,
        tradition=profile.name if profile else None,
        preprocessing_applied=pre.transformations,
        metadata=metadata or {},
    )


def _resolve_config(config: ScorerConfig | None, scorer_version: str | None) -> ScorerConfig:
    """The configuration to score with. Without a ``config``, the default
    ``ScorerConfig`` (scorer 1.2), pinned to ``scorer_version`` when given.
    A ``scorer_version`` that contradicts ``config`` is an error rather
    than silently ignored."""
    if config is None:
        return ScorerConfig() if scorer_version is None else ScorerConfig(scorer_version=scorer_version)
    if scorer_version is not None and scorer_version != config.scorer_version:
        raise ValueError(
            f"scorer_version={scorer_version!r} contradicts config.scorer_version="
            f"{config.scorer_version!r}; pass one or the other"
        )
    return config


class Scorer:
    """A scorer with its models loaded once, for scoring many pairs.

    Loading the auditor LM and the embedder takes seconds; scoring a short
    pair takes milliseconds. Build one ``Scorer`` and reuse it::

        scorer = Scorer(ScorerConfig(device="cuda"))
        for pred, gt in pairs:
            report = scorer.score(pred, gt)
    """

    def __init__(self, config: ScorerConfig | None = None, scorer_version: str | None = None):
        self.config = _resolve_config(config, scorer_version)
        self.lm = LMScorer(self.config)
        self.embedder = Embedder(self.config)
        self.dictionary = _build_dictionary(self.config)
        _enforce_strict(self.config, self.lm, self.embedder, self.dictionary)

    def score(
        self,
        predicted: str | None,
        ground_truth: str | None,
        metadata: dict[str, object] | None = None,
    ) -> SemanticErrorReport:
        return _score_with_models(
            predicted, ground_truth, self.lm, self.embedder, self.config, metadata, self.dictionary
        )


# score() keeps a few Scorers, keyed by their full configuration, so that
# calling it in a loop does not reload the models for every pair.
_SCORER_CACHE: dict[str, Scorer] = {}
_SCORER_CACHE_SIZE = 2


def _cached_scorer(cfg: ScorerConfig) -> Scorer:
    key = cfg.model_dump_json()
    scorer = _SCORER_CACHE.pop(key, None)
    if scorer is None:
        # A private copy: the entry is keyed by this configuration, so a
        # caller changing their config object afterwards must not change
        # what the cached scorer does.
        scorer = Scorer(cfg.model_copy(deep=True))
    _SCORER_CACHE[key] = scorer  # most recently used last
    while len(_SCORER_CACHE) > _SCORER_CACHE_SIZE:
        _SCORER_CACHE.pop(next(iter(_SCORER_CACHE)))
    return scorer


def clear_model_cache() -> None:
    """Release the models that score() keeps between calls."""
    _SCORER_CACHE.clear()


def score(
    predicted: str | None,
    ground_truth: str | None,
    scorer_version: str | None = None,
    metadata: dict[str, object] | None = None,
    config: ScorerConfig | None = None,
) -> SemanticErrorReport:
    """Score one pair. Models are loaded on the first call and reused by later
    calls with the same configuration (see clear_model_cache)."""
    cfg = _resolve_config(config, scorer_version)
    return _cached_scorer(cfg).score(predicted, ground_truth, metadata)


def score_batch(
    pairs: list[tuple[str, str]] | list[tuple[str, str, dict]],
    scorer_version: str | None = None,
    metadata: dict[str, object] | None = None,
    config: ScorerConfig | None = None,
) -> list[SemanticErrorReport]:
    """Score multiple document pairs, loading models only once."""
    scorer = Scorer(_resolve_config(config, scorer_version))
    reports = []
    for pair in pairs:
        pred, gt = pair[0], pair[1]
        pair_meta: dict[str, object] = dict(pair[2]) if len(pair) > 2 else (metadata or {})  # type: ignore[misc]
        reports.append(scorer.score(pred, gt, pair_meta))
    return reports


def score_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    predicted_field: str = "predicted",
    ground_truth_field: str = "ground_truth",
    scorer_version: str | None = None,
    config: ScorerConfig | None = None,
) -> int:
    """Score document pairs from a JSONL file and write reports to another JSONL file.

    Streams both input and output so large files don't need to fit in memory.
    Models are loaded once for the entire file.

    Parameters
    ----------
    input_path:
        Path to a JSONL file. Each line must be a JSON object with at least
        ``predicted_field`` and ``ground_truth_field`` keys. All other fields
        are passed through into the report's ``metadata``.
    output_path:
        Path where scored reports are written as JSONL (one JSON object per line).
    predicted_field:
        Key in each input record that contains the predicted text.
    ground_truth_field:
        Key in each input record that contains the ground truth text.
    scorer_version:
        Scorer version string, pinned for reproducibility. Defaults to the
        ``ScorerConfig`` default (1.1).
    config:
        Optional :class:`ScorerConfig` override.

    Returns
    -------
    int
        Number of records scored.
    """
    scorer = Scorer(_resolve_config(config, scorer_version))

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with (
        input_path.open(encoding="utf-8") as in_fh,
        output_path.open("w", encoding="utf-8") as out_fh,
    ):
        for line in in_fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            predicted = record.get(predicted_field) or ""
            ground_truth = record.get(ground_truth_field) or ""
            meta = {k: v for k, v in record.items() if k not in {predicted_field, ground_truth_field}}
            report = scorer.score(predicted, ground_truth, meta)
            out_fh.write(report.model_dump_json() + "\n")
            count += 1

    return count
