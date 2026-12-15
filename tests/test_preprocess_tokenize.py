"""Regression tests: preprocessing must not remove or reject transcribed text,
and word tokenization must keep combining marks and respect line breaks."""

import unicodedata

import pytest

from misnomer import ScorerConfig, score
from misnomer.aligner import align_words, strip_word_boundary, tokenize_words
from misnomer.preprocess import preprocess

# ---------------------------------------------------------------------------
# preprocess: transcribed text is left alone
# ---------------------------------------------------------------------------

TRANSCRIBED = [
    "the banknote was signed",
    "We met to denote the line",
    "The following day we rode north",
    "Here is the house where I was born",
    "I found the key under the mat",
    "Transcription of the will follows",
    "Extracted from the parish register",
    "I cannot tell you how glad I was",
    "Sorry, I missed your letter",
    "I am sorry to hear of your loss",
    "As an assistant to the bishop he served",
    "Please let me know whether you will come",
    "If you need anything write to me",
    "I can't help thinking of her.\nShe was kind to us all.",
    "I cannot do without them, he said, and went out",
    "Sorry, I can't help it, but the train was late again this morning",
    "Le « Clément-Bayard ». — Une note communiquée par le ministère de la Guerre",
    "Non vorrei essere importunato, ma le note so copie delle mie Canzoni",
    "The day was fine.\nIf you have travelled on a North German Lloyd boat you will "
    "be interested in the magnificent building that houses the company's offices.",
]


@pytest.mark.parametrize("text", TRANSCRIBED)
def test_preprocess_keeps_transcribed_text(text: str) -> None:
    result = preprocess(text)
    assert result.text == text
    assert not result.is_refusal
    assert result.transformations == []


def test_trailing_note_in_opening_paragraph_keeps_transcription() -> None:
    """A note that opens the response is followed by the transcription itself."""
    text = (
        "Note that some characters are faded or stylized in this script.\n\n"
        "Si alguno quisiere ganar carta\nde la chancelleria"
    )
    assert preprocess(text).text == text


# ---------------------------------------------------------------------------
# preprocess: model boilerplate is still removed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, I cannot transcribe this image.",
        "I am not able to transcribe the text you provided as it appears to be in a non-English language.",
        "As an AI language model, I can't see images.",
        "Sorry, I can't read the handwriting in this image.",
        "I'm sorry, I can't assist with that.",
        "I'm sorry, I can’t help with that.",
        "I'm sorry, I cannot assist with this request.",
        "I'm sorry, I can't fulfill that request.",
        "I can't help with that.",
        "Sorry, I can't do that.",
    ],
)
def test_preprocess_detects_refusals(text: str) -> None:
    assert preprocess(text).is_refusal


@pytest.mark.parametrize(
    ("text", "expected", "step"),
    [
        ("Here is the transcription: The house stood.", "The house stood.", "strip_preamble"),
        ("Here is the text transcribed from the page:\n\nDear Sir", "Dear Sir", "strip_preamble"),
        ("**Transcription:**\nThe house stood.", "The house stood.", "strip_preamble"),
        ("Transcription:\nThe house stood.", "The house stood.", "strip_preamble"),
        (
            "The house stood.\n\nNote: The transcription is based on visual interpretation of the script.",
            "The house stood.",
            "strip_trailing_remark",
        ),
        (
            "The house stood. Please note that this line of text appears to be archaic.",
            "The house stood.",
            "strip_trailing_remark",
        ),
        ("The house stood.\n\nI hope this helps!\n\n", "The house stood.", "strip_trailing_remark"),
        (
            "The house stood. Let me know if you need any further help.",
            "The house stood.",
            "strip_trailing_remark",
        ),
    ],
)
def test_preprocess_strips_boilerplate(text: str, expected: str, step: str) -> None:
    result = preprocess(text)
    assert result.text == expected
    assert step in result.transformations


def test_preprocess_never_strips_text_found_in_reference() -> None:
    reference = "I cannot transcribe the lines, he said, for the ink has faded."
    assert not preprocess("I cannot transcribe the lines, he said", reference=reference).is_refusal


def test_generic_refusal_that_is_the_reference_is_kept() -> None:
    """A line that reads like a refusal is transcription when the reference has it."""
    assert not preprocess("I can't help it.", reference="I can't help it.").is_refusal

    reference = "The house stood. Note that the transcription of these lines is mine."
    pred = "The house stood. Note that the transcription of these lines is mine."
    assert preprocess(pred, reference=reference).text == pred


# ---------------------------------------------------------------------------
# tokenization
# ---------------------------------------------------------------------------

def test_strip_word_boundary_keeps_combining_marks() -> None:
    assert strip_word_boundary("q̄,") == "q̄"
    assert strip_word_boundary("(nr̄)") == "nr̄"
    assert strip_word_boundary("Macleod,") == "Macleod"
    assert strip_word_boundary(",") == ""


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("dñs nr̄ q̄ uult", ["dñs", "nr̄", "q̄", "uult"]),
        ("e͛ ſeine", ["e͛", "ſeine"]),
        ("وَلِلهِ الْأَسْمَاءُ", ["وَلِلهِ", "الْأَسْمَاءُ"]),
        (unicodedata.normalize("NFD", "Þórður sá óðinn"),
         unicodedata.normalize("NFD", "Þórður sá óðinn").split()),
    ],
)
def test_tokenize_words_keeps_combining_marks(text: str, words: list[str]) -> None:
    assert tokenize_words(text) == words


def test_abbreviation_mark_is_not_a_match() -> None:
    """q and q̄ (que) are different readings."""
    aligned = align_words("q uult", "q̄ uult")
    assert [a.alignment_type for a in aligned] == ["SUBSTITUTION", "MATCH"]


@pytest.mark.parametrize("text", ["the end,\nand then", "the end.\nAnd then", "word;\nnext", "end,\n\nand"])
def test_tokenize_words_splits_at_line_breaks(text: str) -> None:
    assert tokenize_words(text) == tokenize_words(" ".join(text.split()))


# ---------------------------------------------------------------------------
# end to end through the scorer
# ---------------------------------------------------------------------------

CFG = ScorerConfig(strict=True)


@pytest.mark.parametrize(
    "text",
    [
        "I cannot tell you how glad I was to hear from you.",
        "The following day we rode north.",
        "the banknote was signed",
        "the end,\nand then he left.",
        "dñs nr̄ q̄ uult",
    ],
)
def test_identical_text_scores_correct(text: str) -> None:
    report = score(text, text, config=CFG)
    assert report.document_error_type == "correct"
    assert report.wer == 0.0
    assert not report.is_refusal


def test_line_break_matches_flat_text() -> None:
    report = score("the end,\nand then he left.", "the end, and then he left.", config=CFG)
    assert report.document_error_type == "correct"
    assert report.wer == 0.0


def test_nfd_and_nfc_score_as_identical() -> None:
    text = "café naïve résumé"
    report = score(unicodedata.normalize("NFD", text), unicodedata.normalize("NFC", text), config=CFG)
    assert report.wer == 0.0
    assert report.cer == 0.0
    assert "nfc_normalize" in report.preprocessing_applied


@pytest.mark.parametrize(("pred", "gt"), [("", ""), (None, ""), ("   ", "   "), (None, None)])
def test_empty_prediction_of_empty_reference_is_correct(pred, gt) -> None:
    report = score(pred, gt, config=CFG)
    assert not report.is_refusal
    assert report.document_error_type == "correct"
    assert report.document_score == 0.0
    assert report.wer == 0.0
    assert report.coverage == 1.0


def test_empty_prediction_of_text_is_still_a_refusal() -> None:
    report = score("", "The house stood.", config=CFG)
    assert report.is_refusal
    assert report.document_error_type == "refusal"
