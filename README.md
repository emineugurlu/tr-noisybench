# TR-NoisyBench

<img src="https://github.com/emineugurlu/tr-noisybench/actions/workflows/tests.yml/badge.svg" alt="tests">

Testing how everyday Turkish text noise (missing diacritics, typos, casual abbreviations, broken spacing) breaks LLM intent classification and slot extraction.

Most Turkish benchmarks test clean, formal sentences. Real user messages are rarely clean, and even when a model still guesses the right intent, extracted slots can quietly fall apart. This repo measures that gap per noise type using paired clean and noisy inputs.

V1 evaluation is currently running across free-tier APIs. Base dataset is [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) (`tr-TR` test split, CC BY 4.0).

## Quick Start

```bash
pip install -r requirements.txt

# 1) Download MASSIVE (tr-TR, test split) with metadata intact
python -m src.download
#    from [https://huggingface.co/datasets/AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive)
#    and save it to: data/raw/massive_tr_test.parquet

# 2) Build the clean 300-row sample and matched 1,500-row V1 dataset
python -m src.sample
python -m src.build_dataset

# 3) Run tests
python -m pytest

# 4) Run eval, score, test significance, and plot
python -m src.run_eval --provider gemini --model gemini-3.5-flash-lite --limit 0 --delay 4.2
python -m src.score
python -m src.stats
python -m src.plot
```

Put your `GEMINI_API_KEY` and/or `GROQ_API_KEY` in a local `.env` file (ignored by git). Eval runs append as they go and stop cleanly on daily 429 limits, so you can resume anytime. Pass `--limit` with any multiple of 5 (like `--limit 20`) for a quick pilot run.

## How the dataset is built

`src/sample.py` picks 300 balanced sentences from `AmazonScience/massive` (`tr-TR` test split). That covers 58 of the 60 intents; `cooking_query` and `general_greet` get dropped because the filter removes sentences shorter than 3 words or ones with broken Turkish suffix spacing already present in MASSIVE (like `"koridor u"`, `"uçuş um"`, `"alarm ımı"`).

From those 300 sentences, `src/build_dataset.py` builds 1,500 matched rows: one `clean` version plus four noisy variants (`ascii` at 1.0, `typo` at 0.20, `spacing` at 0.20, `casual` at 0.20).

For `typo` noise, `KEYBOARD_NEIGHBORS` models a 32-key Turkish Q layout (29 Turkish letters plus `q`, `w`, `x`), covering both horizontal and directly above/below neighbors. The table is symmetric.

In `src/run_eval.py`, the V1 prompt asks for surface denoising only: fix diacritics, typos, and broken spacing, while keeping the original date/time wording, spelled-out numbers, Turkish suffixes, and meaning as they are.

## Scoring and stats

Scoring in `src/score.py` is fully deterministic (no LLM-as-a-judge). It tracks intent accuracy, exact and ASCII-folded slot exact match, non-empty slot exact match, micro precision/recall/F1 (exact and ASCII), invalid JSON rate, API errors, and token usage. When comparing models, it reports results strictly on the `(id, variant)` pairs completed by all models being compared.

For significance, `src/stats.py` runs exact two-sided McNemar tests comparing each noisy variant against `clean` on matched utterance IDs, with Holm-Bonferroni correction (`p_holm`) across all tests.

`src/plot.py` plots common completed `(id, variant)` pairs with 95% Wilson confidence intervals for intent accuracy and slot exact match. Plots stay marked Preliminary until all 1,500 rows are done.

## Why clean slot exact match sits around 53%

Looking at 5 mismatches from `gemini-3.5-flash-lite`, the gap mostly came from annotation-style differences rather than the model misunderstanding the sentence:

| ID | Intent | Utterance | Gold Slots | Predicted Slots | Error Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1812 | `iot_coffee` | lütfen bana tatlandırıcısız kahve yap | `{'coffee_type': ['tatlandırıcısız']}` | `{'coffee_type': ['tatlandırıcısız kahve']}` | Span boundary difference |
| 6083 | `alarm_set` | bugün sabah on için bir alarm oluştur | `{'date': ['bugün'], 'time': ['sabah on']}` | `{'date': ['bugün'], 'time': ['on'], 'timeofday': ['sabah']}` | Slot splitting difference |
| 5623 | `alarm_set` | alarm sabah on | `{'time': ['sabah on']}` | `{'time': ['sabah on'], 'timeofday': ['sabah']}` | Extra overlapping slot |
| 1352 | `audio_volume_down` | lütfen hoparlörün sesini kıs | `{}` | `{'device_type': ['hoparlör']}` | Missing gold label + dropped suffix |
| 5219 | `audio_volume_down` | lütfen hoparlörün sesini azalt | `{}` | `{'device_type': ['hoparlörün']}` | Missing gold label |

A larger manual error analysis is still pending. Because of this baseline noise, V1 focuses on paired relative drops (`noisy - clean`) under a frozen prompt instead of absolute exact-match numbers.

## Known limitations

Only 58 of 60 MASSIVE (`tr-TR`) intents make it into `clean_300.jsonl`, since `cooking_query` and `general_greet` don't pass the length and suffix filters.

Because models run zero-shot without MASSIVE examples, exact slot match gets penalized by boundary differences, slot splitting, and occasional missing gold labels (like the table above).

For `casual` noise, `CASUAL_MAP` hits 111 / 300 (37%) sentences directly. The rest fall back to dropping inner vowels (e.g., `"dns dersi"`, `"ssini"`), which can look less natural than real slang and can occasionally create another real Turkish word with a different meaning (e.g., `"ses ayarı yap"` turning into `"ses ayrı yap"`). Those collisions should be counted during manual error analysis.

Not every noisy row actually changes the text: `ascii` modifies 275 / 300 utterances (25 have no Turkish diacritics), `spacing` modifies 298 / 300, and `casual` modifies 295 / 300. Every row in `noisy_v1.jsonl` includes a `changed` boolean so `src/score.py` can report both overall and changed-only scores.

On the stats side, running many paired McNemar tests raises false-positive risk, which is why `src/stats.py` applies Holm-Bonferroni (`p_holm`). A non-significant result just means there isn't enough evidence at the current sample size, not that noise has zero effect.

## Related work

- TurkBench (Toraman et al., SIGTURK 2026, [arXiv:2601.07020](https://arxiv.org/abs/2601.07020)): broad Turkish LLM benchmark, clean inputs only.
- WikiTypo (Aliakbarzadeh et al., 2025, [arXiv:2501.08322](https://arxiv.org/abs/2501.08322)): real-world noise across several languages including Turkish, tested on smaller models.
- Cooper Stickland et al. (EACL 2023, [arXiv:2210.04782](https://arxiv.org/abs/2210.04782)): real-world noise robustness including Turkish, on encoder models.
- MulTypo (Zhao et al., ACL 2026, [arXiv:2510.09536](https://arxiv.org/abs/2510.09536)): keyboard-aware typos in 12 languages (Turkish isn't one of them).
- Wang et al. (Findings of EMNLP 2024, [arXiv:2404.09754](https://arxiv.org/abs/2404.09754)): noisy instructions in English.
- MASSIVE (FitzGerald et al., [arXiv:2204.08582](https://arxiv.org/abs/2204.08582)): source dataset for our utterances and labels.

TR-NoisyBench adds a paired, Turkish-specific look at how recent LLMs handle intent and slot extraction across individual noise types.