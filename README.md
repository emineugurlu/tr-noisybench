# TR-NoisyBench

A robustness benchmark measuring how Turkish-specific text noise (ASCII folding, typos, abbreviations, spacing errors) affects modern LLMs on intent classification and slot extraction.

- **Status:** V1 evaluation in progress (paired runs across free-tier APIs)
- **Base dataset:** [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) (`tr-TR`, CC BY 4.0)

## Quick Start

## Quick Start

```bash
pip install -r requirements.txt

# 1) Download MASSIVE (tr-TR, test split) with Hugging Face metadata intact
#    from [https://huggingface.co/datasets/AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive)
#    and save it to: data/raw/massive_tr_test.parquet

# 2) Build the clean 300-row sample and matched 1,500-row V1 dataset
python -m src.sample
python -m src.build_dataset

# 3) Run tests
python -m pytest

# 4) Evaluate, score, test significance, and plot
python -m src.run_eval --provider gemini --model gemini-3.5-flash-lite --limit 0 --delay 4.2
python -m src.score
python -m src.stats
python -m src.plot
```

Set GEMINI_API_KEY and/or GROQ_API_KEY in a local .env file (excluded from git). Evaluations are fully resumable and stop safely on daily HTTP 429 limits. Use --limit with any multiple of 5 (e.g., --limit 20) for pilot runs.

## Design Notes

- **Dataset sampling (`src/sample.py`):** Selects 300 intent-balanced utterances (58 of 60 intents represented; `cooking_query` and `general_greet` are excluded) from `AmazonScience/massive` (`tr-TR`, test split). To avoid pre-existing dataset noise rather than cherry-picking easy sentences, only utterances with `< 3` words or unambiguously detached Turkish suffix artifacts (e.g., `"koridor u"`, `"uçuş um"`, `"alarm ımı"`) are excluded.
- **Matched V1 dataset (`src/build_dataset.py`):** Builds 1,500 rows (300 `clean` + 4 noisy variants per utterance: `ascii` at 1.0, `typo` at 0.20, `spacing` at 0.20, `casual` at 0.20).
- **Keyboard neighbors (`KEYBOARD_NEIGHBORS`):** Models the standard Turkish Q keyboard with 32 keys (29 Turkish letters + `q`, `w`, `x`), including both horizontal and directly above/below adjacent keys, verified to be 100% symmetric.
- **V1 slot extraction rules (`src/run_eval.py`):** Surface denoising only — fix Turkish diacritics, typos, and broken word spacing, while keeping original date/time formats, spelled-out numbers, Turkish suffixes, and meaning unchanged.

## Evaluation & Statistical Methodology

- **Deterministic scoring (`src/score.py`):** No LLM-as-a-judge. Reports Intent Accuracy, Exact and ASCII-folded Slot Exact Match, Non-Empty Slot Exact Match, Micro Slot Precision/Recall/F1 (Exact & ASCII), Bad JSON rate, API error counts, token usage, and fair common `(id, variant)` overlap tables across models.
- **Paired significance testing (`src/stats.py`):** Runs exact two-sided McNemar tests comparing each noisy variant against `clean` on matched utterance IDs, with Holm-Bonferroni step-down correction (`p_holm`) across all tests to control false positives from multiple comparisons.
- **Visualization (`src/plot.py`):** Compares models strictly on common completed `(id, variant)` pairs with 95% Wilson confidence interval bars for binomial metrics (Intent Accuracy and Slot Exact Match). Charts are labeled *Preliminary* until all 1,500 rows are complete.

## Error Analysis: Why `clean` Slot Exact Match Plateaus (~53%)

In a small sample of 5 mismatches from `gemini-3.5-flash-lite`, errors came from annotation-style differences rather than misunderstanding; a larger analysis is pending:

| ID | Intent | Utterance | Gold Slots | Predicted Slots | Error Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1812 | `iot_coffee` | lütfen bana tatlandırıcısız kahve yap | `{'coffee_type': ['tatlandırıcısız']}` | `{'coffee_type': ['tatlandırıcısız kahve']}` | Span boundary difference |
| 6083 | `alarm_set` | bugün sabah on için bir alarm oluştur | `{'date': ['bugün'], 'time': ['sabah on']}` | `{'date': ['bugün'], 'time': ['on'], 'timeofday': ['sabah']}` | Slot splitting difference |
| 5623 | `alarm_set` | alarm sabah on | `{'time': ['sabah on']}` | `{'time': ['sabah on'], 'timeofday': ['sabah']}` | Extra overlapping slot |
| 1352 | `audio_volume_down` | lütfen hoparlörün sesini kıs | `{}` | `{'device_type': ['hoparlör']}` | Missing gold label + dropped suffix |
| 5219 | `audio_volume_down` | lütfen hoparlörün sesini azalt | `{}` | `{'device_type': ['hoparlörün']}` | Missing gold label |

For this reason, V1 focuses on paired relative drops (`noisy - clean`) under a frozen prompt rather than absolute exact-match scores.

## Known Limitations (V1)

- **Intent coverage:** 58 of 60 intents in MASSIVE (`tr-TR`) are represented in `clean_300.jsonl` (`cooking_query` and `general_greet` are excluded by the `>= 3`-word / detached-suffix filter).
- **Zero-shot annotation mismatch:** Because models do not see few-shot MASSIVE examples, exact slot match is penalized by boundary differences, slot splitting, and occasional missing gold labels (see *Error Analysis* above).
- **Casual noise fallback:** `CASUAL_MAP` matches 111 / 300 (37%) utterances directly; the remaining sentences fall back to inner vowel dropping (e.g., `"dns dersi"`, `"ssini"`), which can occasionally look less natural than hand-written slang.
- **Real-word collisions:** Inner vowel dropping can occasionally produce another valid Turkish word and shift meaning (e.g., `"ses ayarı yap"` → `"ses ayrı yap"`). Such cases should be counted during manual error analysis.
- **Unchanged rows:** `ascii` noise changes 275 / 300 utterances (25 contain no Turkish diacritics), `spacing` changes 298 / 300, and `casual` changes 295 / 300. Every row in `noisy_v1.jsonl` stores a `changed` boolean so `src/score.py` can report scores both overall and on changed-only subsets.
- **Multiple comparisons & sample size:** Running multiple paired McNemar tests across models and variants inflates false-positive risk; Holm-Bonferroni correction (`p_holm`) is applied in `src/stats.py`. Non-significant results indicate insufficient evidence at the current sample size, not proof of zero noise effect.

## Related Work

Related benchmarks and studies on Turkish LLM evaluation and noise robustness (not directly used as code dependencies):

- **TurkBench:** Toraman et al., *TurkBench: A Benchmark for Evaluating Turkish Large Language Models*, EACL 2026 SIGTURK — [arXiv:2601.07020](https://arxiv.org/abs/2601.07020)
**WikiTypo:** Aliakbarzadeh, Flek & Karimi, *Exploring Robustness of Multilingual LLMs on Real-World Noisy Data* (2025) — [arXiv:2501.08322](https://arxiv.org/abs/2501.08322). *(Includes **Turkish** among 6 languages using real-world typos mined from Wikipedia edit history on SNIPS, WikiANN, and XNLI. TR-NoisyBench differs by isolating 4 paired synthetic Turkish-specific noise types—`ascii`, `typo`, `spacing`, `casual`—on `MASSIVE` intent classification and JSON slot extraction with strict surface-denoising rules.)*
- **MulTypo:** Zhao et al., *Evaluating Robustness of Large Language Models Against Multilingual Typographical Errors*, ACL 2026 — [arXiv:2510.09536](https://arxiv.org/abs/2510.09536)
- **Noisy Instructions:** Wang et al., *Resilience of Large Language Models for Noisy Instructions*, Findings of EMNLP 2024 — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.697/) / [arXiv:2404.09754](https://arxiv.org/abs/2404.09754)