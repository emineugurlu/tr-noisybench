# TR-NoisyBench

A robustness benchmark measuring how Turkish-specific text noise (ASCII folding, typos, abbreviations, spacing errors) affects modern LLMs on intent classification and slot extraction.

- **Status:** Early development (V1 in progress)
- **Base dataset:** [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) (`tr-TR`, CC BY 4.0)

## Design Notes

-- **Dataset sampling (`src/sample.py`):** Selects 300 intent-balanced utterances (`58` of `60` intents represented; `cooking_query` and `general_greet` are excluded) from `AmazonScience/massive` (`tr-TR`, `test` split). To avoid pre-existing dataset noise rather than cherry-picking easy sentences, only utterances with `< 3` words or unambiguously detached Turkish suffix artifacts (e.g., `"koridor u"`, `"uçuş um"`, `"alarm ımı"`) are excluded.
- **Keyboard neighbors (`KEYBOARD_NEIGHBORS`):** Models the standard Turkish Q keyboard with **32 keys** (29 Turkish letters + `q`, `w`, `x`), including both horizontal and directly above/below adjacent keys, verified to be **100% symmetric**.