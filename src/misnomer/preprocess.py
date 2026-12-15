from __future__ import annotations

import re
from dataclasses import dataclass, field

# Each pattern below must match only text a model writes *about* a
# transcription, never the transcription itself. Ordinary sentence openings
# ("I cannot tell you…", "The following day…", "Here is the house…") and
# ordinary words ("banknote", French and Italian "note") are transcribed text.
# When the ground truth is available, preprocess() also refuses to remove
# anything that occurs in it (see _in_reference).

# Words that tie a remark to the transcription task.
_TASK = (
    r"(?:transcri\w*|decipher\w*|legib\w*|illegib\w*|read|make out|ocr"
    r"|images?|pictures?|photo\w*|scans?|text|script|handwriting|manuscripts?"
    r"|characters?|letters|spellings?|words?|lines?|page)"
)

# Words that make a closing line an offer of more help.
_HELP = r"(?:further|anything else|any questions?|clarif\w*|help|assist\w*)"

# ---------------------------------------------------------------------------
# Refusal detection
# ---------------------------------------------------------------------------

# An apology or inability opener ("I'm sorry", "I can't", "Unable to").
_REFUSAL_OPENER = (
    r"(?:i(?:'m| am) (?:sorry|unable|not able)"
    r"|i can(?:not|'t)"
    r"|i apologi[sz]e"
    r"|(?:i'm )?(?:unable|not able) to"
    r"|(?:sorry|apologies)[,.]? i)"
)

# A refusal is either an opener followed within the same sentence by a word
# about the task ("I'm sorry, I cannot transcribe this image", not "I cannot
# tell you how glad I was" or "Sorry, I missed your letter"), or a response
# that is nothing but a short generic refusal ("I'm sorry, I can't assist
# with that."), which names no task at all.
_REFUSAL_RE = re.compile(
    r"^\s*(?:"
    rf"{_REFUSAL_OPENER}[^.!?\n]{{0,120}}?\b{_TASK}\b"
    rf"|{_REFUSAL_OPENER}[^.!?\n]{{0,40}}?"
    r"\b(?:help|assist|do|fulfil+|comply with|provide|process)\b"
    r"(?:\s+(?:with\s+)?(?:that|this|it|your|the)\b)?[^.!?\n]{0,20}[.!]?\s*\Z"
    r"|as an? (?:ai|language model|llm)\b"
    r")",
    re.IGNORECASE,
)


def is_refusal(text: str) -> bool:
    """Return True if *text* looks like a VLM refusal rather than a transcription."""
    return bool(_REFUSAL_RE.match(text.strip().replace("\u2019", "'")))


# ---------------------------------------------------------------------------
# Boilerplate stripping
# ---------------------------------------------------------------------------

# Markdown fences (opening and closing), e.g. ```markdown ... ```
_FENCE_RE = re.compile(r"^```[a-z]*\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)

# A preamble is a header line the model puts before the transcription. It
# must end in a colon (or, for "Here is …"-style headers that name the task, a
# line break), so a transcription that merely starts with "The following day"
# or "Here is the house" is left alone. Markdown emphasis around it is allowed.
_PREAMBLE_RE = re.compile(
    r"^[\s#*_]*(?:"
    # "Here is the transcription of the page:", "Below is the extracted text:"
    rf"(?:here (?:is|are)|below (?:is|are)|i found)\b[^\n:]{{0,120}}?\b(?:{_TASK}|extracted|following|content)\b[^\n:]{{0,120}}?[*_]*(?::|\n)"
    # "Transcription:", "The transcribed text reads:", "Extracted text:"
    r"|(?:the )?(?:transcri(?:bed|ption)|extracted)(?: text)?(?:\s+(?:is|reads|below|follows))?[*_]*:"
    r")[\s*_]*",
    re.IGNORECASE,
)

# Trailing conversational remarks. A remark starts a line or follows the end
# of a sentence, mentions the task, and is the last paragraph of the text.
_TRAILING_RE = re.compile(
    r"(?:(?<=[.!?:;)\]\"'»”])[ \t]+|\s*\n)[ \t*_(]*(?:"
    r"i hope this helps\b"
    rf"|(?:please )?note\b[^\n]{{0,200}}?\b{_TASK}\b"
    rf"|please let me know\b[^\n.!?]{{0,120}}?\b{_HELP}\b"
    rf"|(?:let me know if|if you (?:need|have|would like))\b[^\n.!?]{{0,120}}?\b{_HELP}\b"
    # ...and runs to the end within its paragraph: a remark followed by a
    # blank line and more text opens the response rather than closing it.
    r")(?:(?!\n[ \t]*\n)[\s\S])*\Z",
    re.IGNORECASE,
)


def _words(s: str) -> list[str]:
    """Casefolded word-character runs, for containment checks."""
    return re.findall(r"[^\W_]+", s.casefold())


def _in_reference(removed: str, reference: str | None) -> bool:
    """True when the text about to be removed is part of the reference.

    Short pieces must occur in the reference verbatim (as words); longer
    ones count as reference text when at least 30% of their word trigrams
    occur in it, which tolerates recognition errors in a transcribed
    passage while a model's remark about the transcription shares few
    trigrams with the text itself."""
    if reference is None:
        return False
    removed_words = _words(removed)
    if not removed_words:
        return False
    ref_words = _words(reference)
    if len(removed_words) < 6:
        return f" {' '.join(removed_words)} " in f" {' '.join(ref_words)} "
    ref_trigrams = set(zip(ref_words, ref_words[1:], ref_words[2:]))
    trigrams = list(zip(removed_words, removed_words[1:], removed_words[2:]))
    return sum(t in ref_trigrams for t in trigrams) / len(trigrams) >= 0.3


@dataclass
class PreprocessResult:
    text: str
    is_refusal: bool = False
    transformations: list[str] = field(default_factory=list)


def preprocess(text: str | None, reference: str | None = None) -> PreprocessResult:
    """Detect refusals and strip VLM boilerplate from *text*.

    Returns a :class:`PreprocessResult` with the cleaned text and a record
    of which transformations were applied. When *reference* (the ground
    truth) is given, text that occurs in it is never treated as a refusal or
    stripped as boilerplate.
    """
    if not text or not text.strip():
        return PreprocessResult(text="", is_refusal=True, transformations=["empty_response"])

    if is_refusal(text) and not _in_reference(text.strip()[:200], reference):
        return PreprocessResult(text=text, is_refusal=True, transformations=["refusal_detected"])

    cleaned = text
    transformations: list[str] = []

    # Strip markdown fences
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1)
        transformations.append("strip_markdown_fence")

    # Strip preamble phrases
    match = _PREAMBLE_RE.match(cleaned)
    if match and match.end() > 0 and not _in_reference(match.group(0), reference):
        cleaned = cleaned[match.end():]
        transformations.append("strip_preamble")

    # Strip trailing conversational remarks
    cleaned = cleaned.rstrip()
    match = _TRAILING_RE.search(cleaned)
    if match and not _in_reference(match.group(0), reference):
        cleaned = cleaned[: match.start()]
        transformations.append("strip_trailing_remark")

    return PreprocessResult(text=cleaned.strip(), transformations=transformations)
