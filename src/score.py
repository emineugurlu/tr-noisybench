"""Deterministic scorer for TR-NoisyBench (no LLM-as-a-judge)."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from src.noise import _TR_TO_ASCII_TABLE, _tr_lower

RESULTS_DIR = Path("results")
OUT_CSV = RESULTS_DIR / "summary_scores.csv"
VARIANT_ORDER = ["clean", "ascii", "typo", "spacing", "casual"]
_MULTI_WS_RE = re.compile(r"\s+")


def normalize_text(value: str, ascii_fold: bool = False) -> str:
    """Lowercase with Turkish rules, collapse spaces, optionally fold diacritics."""
    text = _MULTI_WS_RE.sub(" ", _tr_lower(str(value).strip()))
    if ascii_fold:
        text = text.translate(_TR_TO_ASCII_TABLE)
    return text


def normalize_slots(slots: dict | None, ascii_fold: bool = False) -> dict[str, list[str]]:
    """Normalize slot keys and sort values so list order does not penalize models."""
    if not isinstance(slots, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in slots.items():
        key = normalize_text(str(k), ascii_fold=ascii_fold)
        items = v if isinstance(v, list) else ([v] if v is not None else [])
        norm_items = sorted(normalize_text(str(x), ascii_fold=ascii_fold) for x in items if str(x).strip())
        if norm_items:
            out[key] = norm_items
    return dict(sorted(out.items()))


def score_rows(rows: list[dict]) -> dict[str, float | int]:
    """Compute deterministic accuracy, dual slot match, bad JSON, and token stats."""
    n = len(rows)
    if n == 0:
        return {}

    intent_ok = 0
    slot_exact_ok = 0
    slot_ascii_ok = 0
    bad_json = 0
    changed_rows = 0
    changed_intent_ok = 0
    tokens: list[int] = []

    for r in rows:
        parsed_ok = bool(r.get("parsed_ok"))
        if not parsed_ok:
            bad_json += 1

        is_intent_ok = parsed_ok and r.get("pred_intent") == r.get("gold_intent")
        if is_intent_ok:
            intent_ok += 1

        if r.get("changed"):
            changed_rows += 1
            if is_intent_ok:
                changed_intent_ok += 1

        gold_exact = normalize_slots(r.get("gold_slots"), ascii_fold=False)
        pred_exact = normalize_slots(r.get("pred_slots"), ascii_fold=False)
        if parsed_ok and gold_exact == pred_exact:
            slot_exact_ok += 1

        gold_ascii = normalize_slots(r.get("gold_slots"), ascii_fold=True)
        pred_ascii = normalize_slots(r.get("pred_slots"), ascii_fold=True)
        if parsed_ok and gold_ascii == pred_ascii:
            slot_ascii_ok += 1

        pt = r.get("prompt_tokens")
        ct = r.get("completion_tokens")
        if isinstance(pt, (int, float)) and isinstance(ct, (int, float)):
            tokens.append(int(pt + ct))

    return {
        "n": n,
        "intent_acc": round(100.0 * intent_ok / n, 1),
        "slot_exact": round(100.0 * slot_exact_ok / n, 1),
        "slot_ascii": round(100.0 * slot_ascii_ok / n, 1),
        "bad_json": round(100.0 * bad_json / n, 1),
        "changed_n": changed_rows,
        "changed_intent_acc": round(100.0 * changed_intent_ok / changed_rows, 1) if changed_rows else 0.0,
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
    }


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("results/ klasorunde hic .jsonl dosyasi bulunamadi.")

    summary_rows: list[dict] = []

    for path in files:
        grouped: dict[str, list[dict]] = defaultdict(list)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("error") is not None:
                    continue
                grouped[str(rec["variant"])].append(rec)

        model_name = path.stem
        print(f"\n=== {model_name} ===")
        print(f"{'Varyant':<9} | {'N':>3} | {'Intent%':>7} | {'SlotEx%':>7} | {'SlotAS%':>7} | {'BadJS%':>6} | {'ChgInt%':>7} | {'AvgTok':>6}")
        print("-" * 74)

        variants = [v for v in VARIANT_ORDER if v in grouped] + sorted(set(grouped) - set(VARIANT_ORDER))
        for variant in variants:
            stats = score_rows(grouped[variant])
            print(
                f"{variant:<9} | {stats['n']:>3} | {stats['intent_acc']:>7.1f} | "
                f"{stats['slot_exact']:>7.1f} | {stats['slot_ascii']:>7.1f} | "
                f"{stats['bad_json']:>6.1f} | {stats['changed_intent_acc']:>7.1f} | {stats['avg_tokens']:>6.1f}"
            )
            summary_rows.append({"model": model_name, "variant": variant, **stats})

    if summary_rows:
        fieldnames = ["model", "variant", "n", "intent_acc", "slot_exact", "slot_ascii", "bad_json", "changed_n", "changed_intent_acc", "avg_tokens"]
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nOzet tablo kaydedildi: {OUT_CSV}")


if __name__ == "__main__":
    main()