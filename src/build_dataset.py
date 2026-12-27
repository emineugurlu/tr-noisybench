"""Build the matched V1 evaluation dataset (1 clean + 4 noisy per utterance)."""

from __future__ import annotations

import json
from pathlib import Path

from src.noise import (
    add_ascii_noise,
    add_casual_noise,
    add_spacing_noise,
    add_typo_noise,
)

IN_PATH = Path("data/processed/clean_300.jsonl")
OUT_PATH = Path("data/processed/noisy_v1.jsonl")
BASE_SEED = 42

# (variant_name, noise_function, ratio)
NOISE_CONFIGS = [
    ("ascii", add_ascii_noise, 1.0),
    ("typo", add_typo_noise, 0.20),
    ("spacing", add_spacing_noise, 0.20),
    ("casual", add_casual_noise, 0.20),
]


def main() -> None:
    rows = [
        json.loads(line)
        for line in IN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    changed_counts = {name: 0 for name, _, _ in NOISE_CONFIGS}
    total_written = 0
    first_example: list[tuple[str, str]] = []

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            seed = BASE_SEED + idx
            clean_text = row["utt"]

            # 1) Write clean baseline row.
            base_record = {
                "id": row["id"],
                "variant": "clean",
                "ratio": 0.0,
                "seed": None,
                "intent": row["intent"],
                "scenario": row["scenario"],
                "text": clean_text,
                "clean_text": clean_text,
                "slots": row["slots"],
                "changed": False,
            }
            f.write(json.dumps(base_record, ensure_ascii=False) + "\n")
            total_written += 1
            if idx == 0:
                first_example.append(("clean", clean_text))

            # 2) Write the 4 matched noisy variants.
            for name, fn, ratio in NOISE_CONFIGS:
                noisy_text = fn(clean_text, ratio=ratio, seed=seed)
                did_change = noisy_text != clean_text
                if did_change:
                    changed_counts[name] += 1

                record = {
                    "id": row["id"],
                    "variant": name,
                    "ratio": ratio,
                    "seed": seed,
                    "intent": row["intent"],
                    "scenario": row["scenario"],
                    "text": noisy_text,
                    "clean_text": clean_text,
                    "slots": row["slots"],
                    "changed": did_change,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_written += 1
                if idx == 0:
                    first_example.append((name, noisy_text))

    print(f"Temiz cumle sayisi      : {len(rows)}")
    print(f"Yazilan toplam satir    : {total_written}")
    print(f"Kaydedilen dosya        : {OUT_PATH}\n")
    print("Gercekten degisen cumle sayilari:")
    for name, count in changed_counts.items():
        print(f"  {name:<10}: {count} / {len(rows)}")

    print("\nIlk ornegin tum halleri:")
    for variant, text in first_example:
        print(f"  {variant:<10}: {text}")


if __name__ == "__main__":
    main()