"""Select 300 clean, intent-balanced examples from MASSIVE (tr-TR test split)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.noise import CASUAL_MAP, _split_word_punct, _tr_lower

RAW_PATH = Path("data/raw/massive_tr_test.parquet")
OUT_PATH = Path("data/processed/clean_300.jsonl")
TARGET_COUNT = 300
SEED = 42

# Detached Turkish suffixes seen in MASSIVE tr-TR (e.g. "koridor u", "uçuş um", "alarm ımı").
# Real standalone words like "da", "de", "mi", "mı", "o" are intentionally NOT included.
DETACHED_SUFFIXES = frozenset({
    "u", "ü", "ı", "i",
    "um", "üm", "ım", "im",
    "umu", "ümü", "ımı", "imi",
    "unu", "ünü", "ını", "ini",
    "su", "sü", "sı", "si",
    "nun", "nün", "nın", "nin",
    "lar", "ler",
})

# Matches MASSIVE slot annotations like "[date : yarın]" or "[time : saat beşte]".
SLOT_RE = re.compile(r"\[([^:\]]+)\s*:\s*([^\]]+)\]")


def load_intent_labels(parquet_path: Path) -> dict[int, str]:
    """Read numeric intent ID -> string label mapping from Hugging Face Parquet metadata."""
    table = pq.read_table(parquet_path)
    raw_meta = table.schema.metadata.get(b"huggingface")
    if not raw_meta:
        return {}
    meta = json.loads(raw_meta.decode("utf-8"))
    names = meta["info"]["features"]["intent"]["names"]
    return {idx: name for idx, name in enumerate(names)}


def is_clean_sentence(text: str) -> bool:
    """Return True if sentence has >= 3 words and no detached suffix artifacts."""
    if not isinstance(text, str) or not text.strip():
        return False
    words = text.strip().split()
    if len(words) < 3:
        return False
    for word in words:
        _, core, _ = _split_word_punct(word)
        if _tr_lower(core) in DETACHED_SUFFIXES:
            return False
    return True


def parse_slots(annot_utt: str) -> dict[str, list[str]]:
    """Extract gold slots from MASSIVE annot_utt into {slot_name: [values]}."""
    slots: dict[str, list[str]] = {}
    if not isinstance(annot_utt, str):
        return slots
    for name, value in SLOT_RE.findall(annot_utt):
        key = name.strip()
        val = value.strip()
        slots.setdefault(key, []).append(val)
    return slots


def count_casual_matches(utterances: list[str]) -> int:
    """Count how many sentences contain at least one word from CASUAL_MAP."""
    matched = 0
    for utt in utterances:
        words = [_tr_lower(_split_word_punct(w)[1]) for w in utt.split()]
        if any(w in CASUAL_MAP for w in words):
            matched += 1
    return matched


def main() -> None:
    df = pd.read_parquet(RAW_PATH)
    intent_labels = load_intent_labels(RAW_PATH)

    df["intent_label"] = df["intent"].map(lambda i: intent_labels.get(int(i), str(i)))
    clean_df = df[df["utt"].apply(is_clean_sentence)].copy()

    # Stratified (balanced) sampling across intents: take up to 5 per intent first,
    # then fill any remaining slots randomly from leftover clean rows.
    clean_df = clean_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    per_intent = TARGET_COUNT // clean_df["intent_label"].nunique()

    selected_parts = []
    for _, group in clean_df.groupby("intent_label", sort=True):
        selected_parts.append(group.head(per_intent))
    selected = pd.concat(selected_parts, ignore_index=True)

    if len(selected) < TARGET_COUNT:
        used_ids = set(selected["id"])
        leftover = clean_df[~clean_df["id"].isin(used_ids)]
        need = TARGET_COUNT - len(selected)
        selected = pd.concat([selected, leftover.head(need)], ignore_index=True)

    selected = selected.head(TARGET_COUNT).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for _, row in selected.iterrows():
            record = {
                "id": int(row["id"]),
                "intent": row["intent_label"],
                "scenario": row["scenario"],
                "utt": row["utt"],
                "annot_utt": row["annot_utt"],
                "slots": parse_slots(row["annot_utt"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    casual_hits = count_casual_matches(selected["utt"].tolist())
    print(f"Toplam ham satir        : {len(df)}")
    print(f"Temiz filtreden gecen   : {len(clean_df)}")
    print(f"Secilen cumle sayisi    : {len(selected)}")
    print(f"Temsil edilen intent    : {selected['intent_label'].nunique()}")
    print(f"CASUAL_MAP eslesen      : {casual_hits} / {len(selected)}")
    print(f"Kaydedilen dosya        : {OUT_PATH}")
    print("\nIlk 5 ornek:")
    for _, row in selected.head(5).iterrows():
        print(f"  [{row['intent_label']}] {row['utt']}")


if __name__ == "__main__":
    main()