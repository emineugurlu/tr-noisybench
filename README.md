# TR-NoisyBench

A robustness benchmark measuring how Turkish-specific text noise (ASCII folding, typos, abbreviations, spacing errors) affects modern LLMs on intent classification and slot extraction.

- **Status:** Early development (V1 in progress)
- **Base dataset:** [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) (`tr-TR`, CC BY 4.0)

## Design Notes

-- **Dataset sampling (`src/sample.py`):** Selects 300 intent-balanced utterances (`58` of `60` intents represented; `cooking_query` and `general_greet` are excluded) from `AmazonScience/massive` (`tr-TR`, `test` split). To avoid pre-existing dataset noise rather than cherry-picking easy sentences, only utterances with `< 3` words or unambiguously detached Turkish suffix artifacts (e.g., `"koridor u"`, `"uçuş um"`, `"alarm ımı"`) are excluded.
- **Keyboard neighbors (`KEYBOARD_NEIGHBORS`):** Models the standard Turkish Q keyboard with **32 keys** (29 Turkish letters + `q`, `w`, `x`), including both horizontal and directly above/below adjacent keys, verified to be **100% symmetric**.

## Known Limitations (V1)

- **Intent coverage:** `58` of `60` intents in `MASSIVE` (`tr-TR`) are represented in `clean_300.jsonl` (`cooking_query` and `general_greet` are excluded by the `>= 3`-word / detached-suffix filter).
- **Casual noise fallback:** `CASUAL_MAP` matches `111 / 300` (`37%`) utterances directly; the remaining sentences fall back to inner vowel dropping (e.g., `"dns dersi"`, `"ssini"`), which can occasionally look less natural than hand-written slang.
- **Real-word collisions:** Inner vowel dropping can occasionally produce another valid Turkish word and shift meaning (e.g., `"ses ayarı yap"` → `"ses ayrı yap"`). Such cases should be counted during manual error analysis.
- **Unchanged rows:** `ascii` noise changes `275 / 300` utterances (`25` contain no Turkish diacritics), `spacing` changes `298 / 300`, and `casual` changes `295 / 300`. Every row in `noisy_v1.jsonl` stores a `changed` boolean so `src/score.py` can report scores both **overall** and on **changed-only** subsets.