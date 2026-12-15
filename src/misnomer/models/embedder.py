from __future__ import annotations

import logging

from rapidfuzz.fuzz import ratio

from misnomer.config import ScorerConfig

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, config: ScorerConfig):
        self.config = config
        self.model_name = config.resolved_embedder_model()
        self._model = None
        self._device: str | None = None

        try:
            import torch
            from sentence_transformers import SentenceTransformer  # type: ignore

            from misnomer.models.lm import LMScorer

            # Same device as the LM. Without device=, SentenceTransformer
            # picks CUDA or MPS whenever one is present, even under the
            # default device="cpu".
            self._device = LMScorer._resolve_device(torch, config.device)
            self._model = SentenceTransformer(
                self.model_name, device=self._device, **self.config.model_kwargs()
            )
        except (ImportError, OSError, ValueError) as exc:
            log.warning("Embedder: could not load %r (%s: %s); falling back to rapidfuzz char-similarity.",
                        self.model_name, type(exc).__name__, exc)
            self._model = None

    @property
    def resolved_device(self) -> str | None:
        """Device the sentence-transformer runs on; None without a model."""
        return self._device if self._model is not None else None

    @property
    def is_model_backed(self) -> bool:
        return self._model is not None

    @property
    def resolved_model_name(self) -> str:
        return self.model_name if self._model is not None else "rapidfuzz-char-similarity"

    def document_similarity(self, text_a: str, text_b: str) -> float | None:
        """Cosine similarity between two full-length texts.

        Unlike :meth:`similarity`, texts are encoded as-is (no word-frame
        wrapping) so the sentence-transformer uses full document context.
        Returns ``None`` when the model is not available.
        """
        if self._model is None:
            return None
        if not text_a and not text_b:
            return 1.0
        if not text_a or not text_b:
            return 0.0
        embeddings = self._model.encode([text_a, text_b], normalize_embeddings=True)
        score = float((embeddings[0] * embeddings[1]).sum())
        return max(0.0, min(1.0, score))

    def similarity(self, left: str, right: str) -> float:
        if not left and not right:
            return 1.0
        if self._model is None:
            return ratio(left, right) / 100.0

        # Wrap bare words in a minimal sentence frame so the sentence-transformer
        # has enough context to produce meaningful semantic embeddings.
        # Bare single-word encoding loses distributional context and inverts
        # synonym/near-homograph ordering (e.g. steed < house vs horse).
        left_frame = f"A {left}." if left else left
        right_frame = f"A {right}." if right else right
        embeddings = self._model.encode([left_frame, right_frame], normalize_embeddings=True)
        score = float((embeddings[0] * embeddings[1]).sum())
        return max(0.0, min(1.0, score))

