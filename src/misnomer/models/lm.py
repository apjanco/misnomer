from __future__ import annotations

import inspect
import logging
import math
from typing import Any
from collections import Counter

from misnomer.config import ScorerConfig

log = logging.getLogger(__name__)



class _FullPass:
    """One forward pass over a ground-truth text, shared by
    :meth:`LMScorer.word_perplexities` and :meth:`LMScorer.substitution_surprisals`."""

    def __init__(self, input_ids, offsets, log_probs, cache, token_log_probs):
        self.input_ids = input_ids              # (1, seq_len), CPU
        self.offsets = offsets                  # list of [start, end], or None
        self.log_probs = log_probs              # (seq_len, vocab), on the model's device
        self.cache = cache                      # DynamicCache of the pass (never mutated)
        self.token_log_probs = token_log_probs  # [None, lp(token 1), ..., lp(token n-1)]


def _word_token_indices(offsets: list, spans: list[tuple[int, int]]) -> list[list[int]]:
    """For each character span, the indices of the tokens that overlap it,
    ascending. Linear in tokens + words when token starts are ascending (as
    offset mappings are); otherwise falls back to checking every pair."""
    result: list[list[int]] = [[] for _ in spans]
    starts = [start for start, _ in offsets]
    if any(b < a for a, b in zip(starts, starts[1:])):
        for tok_idx, (tok_start, tok_end) in enumerate(offsets):
            for word_idx, (w_start, w_end) in enumerate(spans):
                if tok_end > w_start and tok_start < w_end:
                    result[word_idx].append(tok_idx)
        return result
    first = 0
    for word_idx, (w_start, w_end) in enumerate(spans):
        while first < len(offsets) and offsets[first][1] <= w_start and offsets[first][0] < w_start:
            first += 1
        tok_idx = first
        while tok_idx < len(offsets) and offsets[tok_idx][0] < w_end:
            tok_start, tok_end = offsets[tok_idx]
            if tok_end > w_start and tok_start < w_end:
                result[word_idx].append(tok_idx)
            tok_idx += 1
    return result


class LMScorer:
    """Compute per-word perplexity using a causal language model.

    Falls back to a deterministic frequency-based proxy when ``transformers``
    or ``torch`` are not installed or the model is unavailable locally.
    """

    _DTYPES = ("float32", "float16", "bfloat16")

    def __init__(self, config: ScorerConfig):
        self.config = config
        self.model_name = config.lm_model
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None  # the torch module once the model has loaded
        self._device = "cpu"
        # The last full pass, keyed by its text (see _full_pass).
        self._last_pass: tuple[str, _FullPass] | None = None
        self._cache_arg = "past_key_values"

        # Config errors must raise, never silently degrade to the proxy.
        if config.torch_dtype not in self._DTYPES:
            raise ValueError(
                f"torch_dtype must be one of {self._DTYPES}, got {config.torch_dtype!r}"
            )

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            kwargs = self.config.model_kwargs()
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=getattr(torch, config.torch_dtype),
                **kwargs,
            )
            self._model.eval()
            # transformers renamed forward's `past_key_values` to `cache`
            # (deprecated in 5.27, removed in 5.40); pass whichever this
            # version's model accepts.
            self._cache_arg = (
                "cache" if "cache" in inspect.signature(self._model.forward).parameters else "past_key_values"
            )
            self._device = self._resolve_device(torch, config.device)
            self._model.to(self._device)
            self._torch = torch
        except (ImportError, OSError, ValueError) as exc:
            log.warning("LMScorer: could not load %r (%s: %s); falling back to frequency proxy.",
                        self.model_name, type(exc).__name__, exc)
            self._model = None
            self._tokenizer = None
            self._torch = None

    @staticmethod
    def _resolve_device(torch, device: str) -> str:
        if device != "auto":
            return device
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _full_pass(self, text: str) -> _FullPass | None:
        """Forward pass over *text*, kept for the next call with the same text.

        The scorer asks for gold-word perplexities and then for substitution
        surprisals over the same ground truth; both read this one pass.
        Returns None for text that tokenizes to nothing."""
        if self._last_pass is not None and self._last_pass[0] == text:
            return self._last_pass[1]
        self._last_pass = None  # release the previous document's tensors first

        import torch.nn.functional as F
        from transformers import DynamicCache

        torch = self._torch
        enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        input_ids = enc["input_ids"]
        seq_len = input_ids.shape[1]
        if seq_len == 0:
            return None
        offset_mapping = enc.get("offset_mapping")
        with torch.no_grad():
            pass_cache = DynamicCache()
            out = self._model(input_ids.to(self._device), use_cache=True, **{self._cache_arg: pass_cache})
            # float() for numerical stability under float16/bfloat16
            # (identity under the default float32).
            logits = out.logits[0].float()
            del out
            if logits.device.type == "cpu":
                # The v1.0 snapshot pins CPU results to log_softmax's exact output.
                log_probs = F.log_softmax(logits, dim=-1)
            else:
                # In place, in blocks of rows: a page of several thousand tokens has logits of
                # several GB; a second (seq_len, vocab) tensor, or logsumexp's
                # temporary over all rows at once, would double that.
                for begin in range(0, logits.shape[0], 512):
                    block = logits[begin: begin + 512]
                    block.sub_(torch.logsumexp(block, dim=-1, keepdim=True))
                log_probs = logits
            del logits
            if seq_len > 1:
                targets = input_ids[0, 1:].to(log_probs.device)
                rows = torch.arange(seq_len - 1, device=log_probs.device)
                gathered = log_probs[rows, targets].tolist()
            else:
                gathered = []
        fp = _FullPass(
            input_ids,
            offset_mapping[0].tolist() if offset_mapping is not None else None,
            log_probs,
            pass_cache,
            [None, *gathered],
        )
        self._last_pass = (text, fp)
        return fp

    def _continuation_log_probs(
        self, fp: _FullPass, requests: list[tuple[int, list[int]]], memory_budget: int = 512 * 2**20
    ) -> list[float]:
        """Sum of log P(ids[1:]) for each ``(prefix_len, ids)`` request, where
        the context is the first ``prefix_len`` tokens of *fp* followed by
        ``ids[0]``.

        Requests are batched. Every row reuses the full pass's key/value
        cache (expanded, not copied); an attention mask hides the gold tokens
        from ``prefix_len`` on, and position ids continue from ``prefix_len``,
        so each row computes what a forward pass over the cropped prefix
        would. Rows per batch are bounded by *memory_budget* for the
        expanded cache's attention."""
        if not requests:
            return []
        from transformers import DynamicCache

        torch = self._torch
        cache_len = fp.input_ids.shape[1]
        layers = fp.cache.layers
        kv_bytes_per_token = sum(
            (layer.keys.numel() + layer.values.numel()) * layer.keys.element_size() for layer in layers
        ) / cache_len
        rows_per_batch = int(max(1, min(64, memory_budget // max(1.0, kv_bytes_per_token * cache_len))))
        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._tokenizer.eos_token_id or 0

        results: list[float] = []
        for begin in range(0, len(requests), rows_per_batch):
            batch = requests[begin: begin + rows_per_batch]
            rows = len(batch)
            width = max(len(ids) - 1 for _, ids in batch)
            input_ids = torch.full((rows, width), pad_id, dtype=torch.long)
            mask = torch.zeros((rows, cache_len + width), dtype=torch.long)
            positions = torch.zeros((rows, width), dtype=torch.long)
            for row, (prefix_len, ids) in enumerate(batch):
                fed = ids[:-1]
                input_ids[row, : len(fed)] = torch.tensor(fed, dtype=torch.long)
                mask[row, :prefix_len] = 1
                mask[row, cache_len: cache_len + len(fed)] = 1
                positions[row] = torch.arange(prefix_len, prefix_len + width)
            kv = DynamicCache(
                ddp_cache_data=[
                    (layer.keys.expand(rows, -1, -1, -1), layer.values.expand(rows, -1, -1, -1))
                    for layer in layers
                ]
            )
            # Output row k of a request predicts ids[k + 1].
            row_idx: list[int] = []
            col_idx: list[int] = []
            tok_idx: list[int] = []
            for row, (_, ids) in enumerate(batch):
                for k in range(len(ids) - 1):
                    row_idx.append(row)
                    col_idx.append(k)
                    tok_idx.append(ids[k + 1])
            with torch.no_grad():
                out = self._model(
                    input_ids=input_ids.to(self._device),
                    attention_mask=mask.to(self._device),
                    position_ids=positions.to(self._device),
                    use_cache=True,
                    **{self._cache_arg: kv},
                )
                picked = out.logits[row_idx, col_idx].float()
                values = (
                    picked[torch.arange(len(tok_idx)), tok_idx] - torch.logsumexp(picked, dim=-1)
                ).tolist()
            totals = [0.0] * rows
            for row, value in zip(row_idx, values):
                totals[row] += value
            results.extend(totals)
        return results

    @property
    def is_transformer_backed(self) -> bool:
        return self._model is not None

    @property
    def tokenizer(self):
        """The loaded HuggingFace tokenizer, or ``None`` when in proxy mode."""
        return self._tokenizer

    @property
    def resolved_model_name(self) -> str:
        return self.model_name if self._model is not None else "frequency-proxy"

    @property
    def resolved_device(self) -> str:
        return self._device if self._model is not None else "none"

    @property
    def resolved_dtype(self) -> str:
        return self.config.torch_dtype if self._model is not None else "none"

    def word_perplexities(self, ground_truth_words: list[str]) -> dict[int, float]:
        if not ground_truth_words:
            return {}
        if self._model is not None and self._tokenizer is not None:
            return self._transformer_perplexities(ground_truth_words)
        return self._proxy_perplexities(ground_truth_words)

    def first_token_surprisal(
        self, left_context: str, word: str
    ) -> float | None:
        """Surprisal (−log P) of *word*'s first token given *left_context*.

        This is the reusable primitive behind the surprisal *contrast* signal.
        Where :meth:`word_perplexities` scores every gold word in one pass and
        returns ``exp(−logprob)`` (perplexity), this scores a *single* candidate
        word placed after an arbitrary context and returns the raw natural-log
        surprisal ``−logprob`` — the additive, signed quantity that contrasts
        (``S(pred|c) − S(gold|c)``) are built from.

        Only the first token whose character span overlaps *word* is used, for
        the same reason as in :meth:`word_perplexities`: it is the token the LM
        predicts purely from context, whereas within-word continuation tokens
        are near-certain and would dilute the contextual signal.

        Parameters
        ----------
        left_context:
            The text preceding *word* (the correctly-read neighbours). May be
            empty, in which case *word* has no predecessor to condition on.
        word:
            The single candidate word to score.

        Returns
        -------
        float | None
            ``−logprob`` (nats, ≥ 0) of *word*'s first token, or ``None`` when
            the scorer is in frequency-proxy mode, *word* is empty, or the word
            lands at sequence position 0 (no predecessor token to condition on,
            e.g. empty *left_context*).
        """
        if self._model is None or self._tokenizer is None:
            return None
        if not word or not word.strip():
            return None

        import torch.nn.functional as F

        left = left_context or ""
        # A single space joins context and word so the word carries its natural
        # leading-space token (byte-level BPE encodes the space into the word's
        # first token). When there is no context the word starts the sequence.
        if left and not left.endswith((" ", "\n", "\t")):
            text = left + " " + word
        else:
            text = left + word
        word_start = len(text) - len(word)
        word_end = len(text)

        enc = self._tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        input_ids = enc["input_ids"]
        if input_ids.shape[1] == 0:
            return None
        offset_mapping = enc.get("offset_mapping")

        with self._torch.no_grad():
            outputs = self._model(input_ids.to(self._device))
            # float() for numerical stability under float16/bfloat16
            logits = outputs.logits[0].float().cpu()

        log_probs = F.log_softmax(logits, dim=-1)

        seq_len = input_ids.shape[1]
        if offset_mapping is None:
            return None
        offsets = offset_mapping[0].tolist()
        # Find the FIRST token whose character span overlaps the word.
        for tok_idx in range(seq_len):
            tok_start, tok_end = offsets[tok_idx]
            if tok_end > word_start and tok_start < word_end:
                # token i's logprob is predicted from position i-1; a word's
                # first token at sequence position 0 has no predecessor to
                # condition on, so it carries no contextual surprisal. Scoring
                # a later (within-word continuation) token instead would return
                # a near-certain character continuation, not a contextual
                # prediction — so return None rather than a misleading value.
                if tok_idx == 0:
                    return None
                lp = log_probs[tok_idx - 1, input_ids[0, tok_idx]].item()
                return -lp
        # No token overlaps the word span.
        return None

    # ------------------------------------------------------------------
    # Transformer path
    # ------------------------------------------------------------------

    def _transformer_perplexities(self, ground_truth_words: list[str]) -> dict[int, float]:
        text = " ".join(ground_truth_words)
        fp = self._full_pass(text)
        # Guard: a model with seq_len==0 (empty text) cannot be forward-passed.
        if fp is None:
            return {i: 1.0 for i in range(len(ground_truth_words))}
        # For a causal LM, token i's logprob = log_probs[i-1][token_id[i]].
        # Position 0 (usually BOS) has no predecessor; it has no logprob.
        token_log_probs = fp.token_log_probs

        word_spans = self._word_char_spans(text, ground_truth_words)
        result: dict[int, float] = {}

        if fp.offsets is not None:
            # Use only the first token (after position 0) whose span overlaps
            # the word. Subsequent tokens are within-word continuations
            # conditioned on the word already being started — near-certain
            # predictions that dilute the contextual surprisal signal when
            # averaged.
            overlapping = _word_token_indices(fp.offsets, word_spans)
            for word_idx in range(len(word_spans)):
                first = next((t for t in overlapping[word_idx] if t >= 1), None)
                first_lp = token_log_probs[first] if first is not None else None
                result[word_idx] = self._perplexity_from_logprob(first_lp)
        else:
            # Slow tokenizer fallback: distribute logprobs equally across words.
            valid_lps = [lp for lp in token_log_probs if lp is not None]
            avg_lp = sum(valid_lps) / max(1, len(valid_lps))
            for word_idx, word in enumerate(ground_truth_words):
                result[word_idx] = math.exp(-avg_lp)

        return result

    @staticmethod
    def _word_char_spans(text: str, words: list[str]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        pos = 0
        for word in words:
            start = text.find(word, pos)
            if start == -1:
                start = pos
            end = start + len(word)
            spans.append((start, end))
            pos = end
        return spans

    @staticmethod
    def _perplexity_from_logprob(logprob: float | None) -> float:
        """Convert a single token log-probability to perplexity.

        Only the first token of a word's span is used — it is the one the LM
        predicts purely from context.  Within-word continuation tokens are
        conditioned on the word already being started and inflate the average
        log-prob toward zero, deflating perplexity for multi-token words.
        """
        if logprob is None:
            return 1.0
        return math.exp(-logprob)

    # ------------------------------------------------------------------
    # Δ — the prior's preference for the substituted reading
    # ------------------------------------------------------------------

    def substitution_surprisals(
        self,
        ground_truth_words: list[str],
        substitutions: dict[int, str],
        chunk_size: int = 16,
    ) -> dict[int, tuple[float, float] | None]:
        """Full-word surprisals ``(s_gold, s_pred)`` per substituted position.

        ``s(w) = −log P(w | c_i)`` in nats, where c_i is the ground-truth
        prefix (words before position i) and the probability is the SUM over
        ALL of the word's tokens, teacher-forced on the same prefix —
        full-word scoring, never first-token-only. First-token contrasts
        fail two ways: orthographic neighbors frequently share their opening
        subword (``in|sure`` / ``in|jure`` — the contrast collapses to
        exactly zero), and when tokenizations differ in granularity the
        shorter first token carries the probability mass of every possible
        continuation, so fragment-like openings look spuriously fluent.

        Position 0 (empty prefix) is anchored on the tokenizer's BOS token,
        falling back to EOS — the contrast then degenerates gracefully
        toward a frequency contrast. Returns ``None`` per position in proxy
        mode or for empty words. :meth:`substitution_deltas` and the
        scorer's ``surprisal_contrast``/``override_risk`` fields all derive
        from this one batched computation.

        Implementation note (performance): earlier versions rebuilt and
        reprocessed the ground-truth prefix from scratch for every
        substituted word, independently, with no reuse across positions.
        For a document of length L with S substitutions this is
        O(S x L) token-forward work, and because positions are batched by
        ``chunk_size`` with right-padding to the batch's longest sequence, a
        single substitution deep in a long document could force the whole
        batch's logits tensor to shape
        (chunk_size x that document's full prefix length x vocab_size) --
        observed in practice requesting a single allocation of 180+ GiB on
        an 80GB GPU, unbounded in document length with no fix from added
        memory. This version instead reads ONE forward pass over the full
        ground-truth sequence, shared with :meth:`word_perplexities` (see
        :meth:`_full_pass`), which gives every position's gold-word
        log-probs and every predicted word's first-token log-prob from that
        single pass's logits. Only predicted words of two or more tokens
        need more computation, for their remaining tokens: those are scored
        in batches that reuse the pass's key/value cache, each row masked
        to its own substitution's prefix (see
        :meth:`_continuation_log_probs`), with the rows per batch bounded
        by memory. Total cost is O(L) for the shared pass plus
        O(sum of predicted-word lengths), independent of how many
        substitutions there are or how late in the document they occur.
        ``chunk_size`` is accepted for backward compatibility; the fast
        path does not use it. Falls back to the original
        per-entry method (:meth:`_substitution_surprisals_legacy`) for the
        rare cases the fast path does not cover: position 0 (no real
        prefix; needs the BOS/EOS anchor), and inputs where a fast tokenizer
        with offset mapping is unavailable.
        """
        if not substitutions:
            return {}
        if self._model is None or self._tokenizer is None:
            return {i: None for i in substitutions}

        torch = self._torch
        tok = self._tokenizer

        results: dict[int, tuple[float, float] | None] = {}
        pending: dict[int, str] = {}
        for i, predicted in substitutions.items():
            truth = ground_truth_words[i]
            if not predicted.strip() or not truth.strip():
                results[i] = None
                continue
            pending[i] = predicted

        if not pending:
            return results

        text = " ".join(ground_truth_words)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
        input_ids = enc["input_ids"]
        offset_mapping = enc.get("offset_mapping")
        seq_len = input_ids.shape[1]

        if seq_len == 0 or offset_mapping is None:
            # Degenerate text or a slow tokenizer without offsets: the fast
            # path needs character spans to find word/token boundaries.
            legacy = self._substitution_surprisals_legacy(ground_truth_words, pending, chunk_size)
            results.update(legacy)
            return results

        # Position 0 has no real prefix (needs the BOS/EOS anchor rather than
        # a slice of this pass); rare enough to route through the legacy
        # per-entry path rather than special-case the fast path for it.
        zero_pos = {i: p for i, p in pending.items() if i == 0}
        fast_pos = {i: p for i, p in pending.items() if i != 0}
        if zero_pos:
            results.update(self._substitution_surprisals_legacy(ground_truth_words, zero_pos, chunk_size))
        if not fast_pos:
            return results

        fp = self._full_pass(text)
        assert fp is not None and fp.offsets is not None  # seq_len and offsets checked above
        token_log_probs = fp.token_log_probs

        word_spans = self._word_char_spans(text, ground_truth_words)

        # Each word's span includes the space that joins it to the previous
        # word. Byte-level BPE usually folds that space into the word's first
        # token (" horse"), but sometimes emits it as a token of its own (Qwen
        # before a digit: " ", "1", "8", "3", "2"; SentencePiece models: "▁",
        # "▁word"). The predicted word is tokenized with its own leading space,
        # as in _substitution_surprisals_legacy, so the gold word's score and
        # the prefix it is compared under must both start at that space.
        word_spans = [
            (max(0, w_start - 1) if word_idx > 0 else w_start, w_end)
            for word_idx, (w_start, w_end) in enumerate(word_spans)
        ]
        # Every token index whose character span overlaps each word (not just
        # the first, to preserve full-word scoring), in ascending order.
        word_token_indices = _word_token_indices(fp.offsets, word_spans)

        def gold_word_logprob(word_idx: int) -> float | None:
            values = [token_log_probs[t] for t in word_token_indices[word_idx] if t >= 1]
            return sum(values) if values else None  # type: ignore[arg-type]

        # (position, s_gold, prefix_len, predicted token ids) per substitution
        # whose predicted word must be scored.
        scored: list[tuple[int, float, int, list[int]]] = []
        for i in sorted(fast_pos):
            predicted = fast_pos[i]
            truth = ground_truth_words[i]
            gold_lp = gold_word_logprob(i)
            if gold_lp is None or not word_token_indices[i]:
                # Word's span matched no token (should not happen with a
                # well-formed offset mapping) -- fall back rather than guess.
                results.update(self._substitution_surprisals_legacy(ground_truth_words, {i: predicted}, chunk_size))
                continue
            s_gold = -gold_lp
            if predicted == truth:
                results[i] = (s_gold, s_gold)
                continue
            pred_ids = tok(" " + predicted, add_special_tokens=False)["input_ids"]
            if not pred_ids:
                results[i] = (s_gold, s_gold)
                continue
            scored.append((i, s_gold, word_token_indices[i][0], pred_ids))

        if not scored:
            return results

        # The predicted word's first token is scored from the full pass: the
        # row that predicts whatever follows the prefix (the row gold's first
        # token was read from, in another vocabulary column). One gather for
        # all of them.
        log_probs = fp.log_probs
        with torch.no_grad():
            rows = torch.tensor([prefix_len - 1 for _, _, prefix_len, _ in scored], device=log_probs.device)
            cols = torch.tensor([ids[0] for _, _, _, ids in scored], device=log_probs.device)
            first_lps = log_probs[rows, cols].tolist()

        # Only multi-token predicted words need another forward pass, for
        # their remaining tokens; those passes are batched.
        multi = [k for k, (_, _, _, ids) in enumerate(scored) if len(ids) > 1]
        rest = self._continuation_log_probs(fp, [(scored[k][2], scored[k][3]) for k in multi])
        rest_by_item = dict(zip(multi, rest))

        for k, (i, s_gold, _, _) in enumerate(scored):
            results[i] = (s_gold, -(first_lps[k] + rest_by_item.get(k, 0.0)))

        return results

    def _substitution_surprisals_legacy(
        self,
        ground_truth_words: list[str],
        substitutions: dict[int, str],
        chunk_size: int = 16,
    ) -> dict[int, tuple[float, float] | None]:
        """Original per-entry implementation, kept for the rare inputs the
        fast path in :meth:`substitution_surprisals` routes here (position 0,
        missing offset mapping) and as the reference implementation these
        cases are validated against. See :meth:`substitution_surprisals` for
        why this is no longer the default: O(substitutions x document
        length) with no cache reuse, batched in a way that lets one long
        prefix force an unbounded single-allocation blowup for the whole
        batch.
        """
        if not substitutions:
            return {}
        if self._model is None or self._tokenizer is None:
            return {i: None for i in substitutions}

        torch = self._torch
        import torch.nn.functional as F

        tok = self._tokenizer
        anchor = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

        # Build one scoring entry per (position, candidate) pair.
        # entry = (position, role, prefix_len_tokens, full_ids)
        entries: list[tuple[int, str, int, list[int]]] = []
        results: dict[int, tuple[float, float] | None] = {}
        for i, predicted in substitutions.items():
            truth = ground_truth_words[i]
            if not predicted.strip() or not truth.strip():
                results[i] = None
                continue
            prefix = " ".join(ground_truth_words[:i])
            # Equal words (defensive; the aligner emits them as MATCH): score
            # once and reuse for both roles, so the contrast is exactly 0.0.
            roles = (
                (("pred", predicted), ("truth", truth))
                if predicted != truth
                else (("truth", truth),)
            )
            for role, word in roles:
                if prefix:
                    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
                    f_ids = tok(prefix + " " + word, add_special_tokens=False)["input_ids"]
                    # Prefix stability guard: BPE pre-tokenization keeps merges
                    # inside word boundaries, but verify rather than assume.
                    k = 0
                    while k < min(len(p_ids), len(f_ids)) and p_ids[k] == f_ids[k]:
                        k += 1
                    p_len = k
                else:
                    p_ids = [anchor] if anchor is not None else []
                    f_ids = p_ids + tok(word, add_special_tokens=False)["input_ids"]
                    p_len = len(p_ids)
                entries.append((i, role, p_len, f_ids))

        # Teacher-forced scoring, chunked; right padding is safe for causal
        # models (padded positions are never read for real-token logprobs).
        logprob_sums: dict[tuple[int, str], float] = {}
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (anchor or 0)
        for start in range(0, len(entries), chunk_size):
            chunk = entries[start : start + chunk_size]
            if not chunk:
                continue
            max_len = max(len(e[3]) for e in chunk)
            batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
            for row, (_, _, _, f_ids) in enumerate(chunk):
                batch[row, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long)
                mask[row, : len(f_ids)] = 1
            with torch.no_grad():
                out = self._model(batch.to(self._device), attention_mask=mask.to(self._device))
                logits = out.logits.float().cpu()  # (rows, max_len, vocab)
            log_probs = F.log_softmax(logits, dim=-1)
            for row, (i, role, p_len, f_ids) in enumerate(chunk):
                total = 0.0
                # token at index j is predicted from logits at j-1; j >= 1
                for j in range(max(p_len, 1), len(f_ids)):
                    total += log_probs[row, j - 1, f_ids[j]].item()
                logprob_sums[(i, role)] = total

        for i in substitutions:
            if i in results:  # degenerate cases handled above
                continue
            s_gold = -logprob_sums[(i, "truth")]
            s_pred = -logprob_sums[(i, "pred")] if (i, "pred") in logprob_sums else s_gold
            results[i] = (s_gold, s_pred)
        return results

    def substitution_deltas(
        self,
        ground_truth_words: list[str],
        substitutions: dict[int, str],
        chunk_size: int = 16,
    ) -> dict[int, float | None]:
        """Δ_i = log P(ŵ_i | c_i) − log P(w*_i | c_i) per substituted position.

        Positive Δ: the model's prior prefers what was written over what the
        reference attests (lectio facilior as a sign test). Derived from
        :meth:`substitution_surprisals` as ``s_gold − s_pred``; see there for
        the full-word scoring rationale and position-0 anchoring.
        """
        pairs = self.substitution_surprisals(ground_truth_words, substitutions, chunk_size)
        return {i: (None if pair is None else pair[0] - pair[1]) for i, pair in pairs.items()}

    # ------------------------------------------------------------------
    # Deterministic proxy (used when transformers/torch unavailable)
    # ------------------------------------------------------------------

    def _proxy_perplexities(self, ground_truth_words: list[str]) -> dict[int, float]:
        counts = Counter(ground_truth_words)
        total = max(1, len(ground_truth_words))
        result: dict[int, float] = {}
        for idx, word in enumerate(ground_truth_words):
            freq = counts[word]
            rarity = math.log1p(total / max(1, freq))
            result[idx] = rarity
        return result

