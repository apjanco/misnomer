# Changelog

## 0.1.5 (2026-12-15)

**Scores change only for generic refusals.** Scorer 1.2 in 0.1.4 scored a
response such as "I'm sorry, I can't assist with that." as a transcription.
0.1.5 treats it as a refusal again. Re-score with 0.1.5 if your predictions
contain such responses; all other 1.2 scores are unchanged.

- **Short generic refusals are detected.** 0.1.4 recognized a refusal only when
  it named the task ("I cannot transcribe this image"). A response that is
  nothing but an apology or inability followed by "help", "assist", "do that",
  "fulfill" and the like is a refusal again. Curly apostrophes are handled.
  On the IAM evaluation this restores 111 GPT-4o refusals. As before, such a
  line is kept as text when the ground truth contains it.
- **Correction to the 0.1.4 notes.** The text-preparation fixes listed under
  scorer 1.2 (boilerplate and refusal detection, combining marks, NFC,
  whitespace splitting, empty predictions) apply to every scorer version.
  Scorer 1.0 results change for inputs those fixes affect; the frozen 1.0
  snapshot is unchanged.
- The reference smoke-run tables in `outputs/` are regenerated with scorer 1.2.

## 0.1.4 (2026-12-15)

**Scores change.** Scorer 1.2 replaces 1.1 as the default, and 1.1 is retired.
Results from 0.1.3 and earlier labelled 1.1 are not comparable with 1.2 results;
re-score with 0.1.4 to compare. To reproduce 1.1 scores, install misnomer 0.1.3.
Scorer 1.0 results are unchanged.

### Scorer 1.2

Scorer 1.2 is scorer 1.1 with these corrections:

- **Transcribed text is no longer removed as boilerplate.** The cleanup of model
  output removed real text: "banknote" became "bank", French and Italian *note*
  cut off the rest of a page, and predictions that began "The following day…" or
  "Here is the house…" lost their first words. Predictions that began "I cannot
  tell you…" or "Sorry, I missed…" were scored as refusals. Headers, closing notes
  and refusals are now recognized only when they are about the transcription, and
  text that also occurs in the ground truth is never removed.
- **Combining marks are kept.** Marks at the start or end of a word were stripped
  as punctuation, so `q̄` matched `q` and Arabic final harakat were ignored. Both
  texts are also normalized to NFC, so decomposed and precomposed spellings of the
  same word are the same text.
- **Words are split at whitespace.** A line break after punctuation no longer
  joins two words.
- **An empty prediction for an empty reference is correct**, not a refusal.
- **Surprisals are corrected for words the tokenizer gives a separate leading
  space**, mostly numerals: contrasts such as 1832→1833 were off by 4–9 nats.

### Other changes

- The Python API (`score`, `score_batch`, `score_jsonl`, `Scorer`) and the CLI
  default to the `ScorerConfig` default (1.2). The API defaulted to 1.0 when no
  config was passed, and so did the CLI. Passing a `scorer_version` that
  contradicts the given `config` raises an error.
- About 7 times faster on GPU and 2.7 times faster on CPU: the embedder and the
  language model now work per document rather than per substitution. Peak GPU
  memory is unchanged.
- The sentence-transformer runs on the configured `device`. With the default
  `device="cpu"` it ran on a GPU whenever one was present.
- `LMScorer.first_token_surprisal` works on CUDA.
- Compatible with transformers 5.27 and later, which renamed the model's
  `past_key_values` argument to `cache` (the old name is removed in 5.40).
- `score()`'s model cache is not affected by changes to a config object after it
  is passed in.
- `misnomer version` prints the one default scorer version.
- `tokenize_words` ignores its `tokenizer` argument, which is kept for
  compatibility.
