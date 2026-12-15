from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein


def _is_word_char(ch: str) -> bool:
    """Letters, digits, underscore and combining marks (Unicode category M*).

    ``\\w`` in ``re`` excludes combining marks, so stripping ``\\W`` from a
    word's edges deleted abbreviation marks (``q̄`` → ``q``), Arabic final
    harakat and every mark of a decomposed (NFD) word-final letter."""
    return ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith("M")


def strip_word_boundary(token: str) -> str:
    """Strip leading and trailing punctuation, symbols and whitespace from a
    token, keeping combining marks: ``"Macleod,"`` → ``"Macleod"``, ``","`` → ``""``,
    ``"q̄,"`` → ``"q̄"``."""
    start, end = 0, len(token)
    while start < end and not _is_word_char(token[start]):
        start += 1
    while end > start and not _is_word_char(token[end - 1]):
        end -= 1
    return token[start:end]


@dataclass(frozen=True)
class AlignmentItem:
    predicted_word: str
    ground_truth_word: str
    alignment_type: str


def tokenize_words(text: str | None, tokenizer=None) -> list[str]:
    """Split *text* into a list of content words, discarding punctuation tokens.

    Words are whitespace-delimited tokens with leading and trailing
    punctuation stripped (combining marks are kept); punctuation-only tokens
    are dropped.

    ``tokenizer`` is accepted for backward compatibility and ignored. Earlier
    versions grouped the LM's subword tokens into words by their character
    offsets, which was meant to reproduce exactly this whitespace split but
    diverged from it: byte-level BPE tokens such as ``",\\n"`` joined the words
    on either side of a line break (``"end,\\nand"``), and offsets inside
    decomposed (NFD) characters split one word in two.
    """
    if not text or not text.strip():
        return []
    tokens = []
    for tok in text.split():
        stripped = strip_word_boundary(tok)
        if stripped:
            tokens.append(stripped)
    return tokens


def align_words(
    predicted_text: str,
    ground_truth_text: str,
    tokenizer=None,
) -> list[AlignmentItem]:
    pred = tokenize_words(predicted_text, tokenizer)
    gt = tokenize_words(ground_truth_text, tokenizer)

    m, n = len(pred), len(gt)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pred[i - 1].lower() == gt[j - 1].lower() else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    aligned: list[AlignmentItem] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if pred[i - 1].lower() == gt[j - 1].lower() else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                aligned.append(
                    AlignmentItem(
                        predicted_word=pred[i - 1],
                        ground_truth_word=gt[j - 1],
                        alignment_type="MATCH" if cost == 0 else "SUBSTITUTION",
                    )
                )
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append(
                AlignmentItem(
                    predicted_word=pred[i - 1],
                    ground_truth_word="",
                    alignment_type="INSERTION",
                )
            )
            i -= 1
            continue
        aligned.append(
            AlignmentItem(
                predicted_word="",
                ground_truth_word=gt[j - 1],
                alignment_type="DELETION",
            )
        )
        j -= 1

    aligned.reverse()
    return aligned


def char_edit_distance(left: str, right: str) -> int:
    return Levenshtein.distance(left, right)
