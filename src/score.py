"""Deterministic scorer for TR-NoisyBench (no LLM-as-a-judge).

Reports Intent Accuracy, Exact & ASCII-normalized Slot Exact Match,
Non-Empty Slot Exact Match, Micro Slot Precision/Recall/F1 (Exact & ASCII),
Bad JSON rate, API error counts, token usage, and fair common-(id, variant)
comparison across models.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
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


def slots_to_counter(slots: dict[str, list[str]]) -> Counter[tuple[str, str]]:
    """Flatten a normalized slots dict into a multiset of (key, value) pairs."""
    bag: Counter[tuple[str, str]] = Counter()
    for key, values in slots.items():
        for val in values:
            bag[(key, val)] += 1
    return bag


def compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute micro Precision, Recall, and F1 as percentages (0.0 to 100.0)."""
    precision = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return round(precision, 1), round(recall, 1), round(f1, 1)


def load_model_records(path: Path) -> tuple[dict[tuple[int, str], dict], dict[str, int]]:
    """Load latest successful record per (id, variant) and count API errors per variant."""
    good: dict[tuple[int, str], dict] = {}
    err_keys_by_variant: dict[str, set[tuple[int, str]]] = defaultdict(set)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (int(rec["id"]), str(rec["variant"]))
            if rec.get("error") is not None:
                err_keys_by_variant[str(rec["variant"])].add(key)
                continue
            good[key] = rec

    # Count only keys that never succeeded on a later retry.
    api_errors = {
        variant: len([k for k in keys if k not in good])
        for variant, keys in err_keys_by_variant.items()
    }
    return good, api_errors


def score_rows(rows: list[dict], api_err_n: int = 0) -> dict[str, float | int]:
    """Compute all deterministic TR-NoisyBench V1 metrics for a list of rows."""
    n = len(rows)
    if n == 0:
        return {}

    intent_ok = 0
    slot_exact_ok = 0
    slot_ascii_ok = 0
    non_empty_n = 0
    non_empty_exact_ok = 0
    bad_json = 0
    changed_rows = 0
    changed_intent_ok = 0
    tokens: list[int] = []

    tp_ex = fp_ex = fn_ex = 0
    tp_as = fp_as = fn_as = 0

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
        pred_exact = normalize_slots(r.get("pred_slots"), ascii_fold=False) if parsed_ok else {}
        if parsed_ok and gold_exact == pred_exact:
            slot_exact_ok += 1
        if gold_exact:
            non_empty_n += 1
            if parsed_ok and gold_exact == pred_exact:
                non_empty_exact_ok += 1

        g_bag_ex = slots_to_counter(gold_exact)
        p_bag_ex = slots_to_counter(pred_exact)
        row_tp_ex = sum((g_bag_ex & p_bag_ex).values())
        tp_ex += row_tp_ex
        fp_ex += sum(p_bag_ex.values()) - row_tp_ex
        fn_ex += sum(g_bag_ex.values()) - row_tp_ex

        gold_ascii = normalize_slots(r.get("gold_slots"), ascii_fold=True)
        pred_ascii = normalize_slots(r.get("pred_slots"), ascii_fold=True) if parsed_ok else {}
        if parsed_ok and gold_ascii == pred_ascii:
            slot_ascii_ok += 1

        g_bag_as = slots_to_counter(gold_ascii)
        p_bag_as = slots_to_counter(pred_ascii)
        row_tp_as = sum((g_bag_as & p_bag_as).values())
        tp_as += row_tp_as
        fp_as += sum(p_bag_as.values()) - row_tp_as
        fn_as += sum(g_bag_as.values()) - row_tp_as

        pt = r.get("prompt_tokens")
        ct = r.get("completion_tokens")
        if isinstance(pt, (int, float)) and isinstance(ct, (int, float)):
            tokens.append(int(pt + ct))

    p_ex, r_ex, f1_ex = compute_prf(tp_ex, fp_ex, fn_ex)
    _, _, f1_as = compute_prf(tp_as, fp_as, fn_as)

    return {
        "n": n,
        "api_err_n": api_err_n,
        "intent_acc": round(100.0 * intent_ok / n, 1),
        "slot_exact": round(100.0 * slot_exact_ok / n, 1),
        "slot_ascii": round(100.0 * slot_ascii_ok / n, 1),
        "non_empty_n": non_empty_n,
        "non_empty_exact": round(100.0 * non_empty_exact_ok / non_empty_n, 1) if non_empty_n else 0.0,
        "slot_p": p_ex,
        "slot_r": r_ex,
        "slot_f1": f1_ex,
        "slot_f1_ascii": f1_as,
        "bad_json": round(100.0 * bad_json / n, 1),
        "changed_n": changed_rows,
        "changed_intent_acc": round(100.0 * changed_intent_ok / changed_rows, 1) if changed_rows else 0.0,
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
    }


def print_model_table(
    title: str,
    model_data: dict[str, dict[tuple[int, str], dict]],
    api_errors: dict[str, dict[str, int]],
    key_filter: set[tuple[int, str]] | None = None,
) -> list[dict]:
    """Print per-model metrics table and return rows for CSV export."""
    summary_rows: list[dict] = []
    print(f"\n### {title}")

    for model_name, records in model_data.items():
        grouped: dict[str, list[dict]] = defaultdict(list)
        for key, rec in records.items():
            if key_filter is not None and key not in key_filter:
                continue
            grouped[str(rec["variant"])].append(rec)

        print(f"\n=== {model_name} ===")
        print(
            f"{'Varyant':<8} | {'N':>3} | {'Err':>3} | {'Int%':>5} | {'Ex%':>5} | {'NE_Ex%':>6} | "
            f"{'P%':>5} | {'R%':>5} | {'F1%':>5} | {'F1_AS%':>6} | {'BadJS%':>6} | {'AvgTok':>6}"
        )
        print("-" * 97)

        variants = [v for v in VARIANT_ORDER if v in grouped] + sorted(set(grouped) - set(VARIANT_ORDER))
        for variant in variants:
            err_n = api_errors[model_name].get(variant, 0) if key_filter is None else 0
            stats = score_rows(grouped[variant], api_err_n=err_n)
            print(
                f"{variant:<8} | {stats['n']:>3} | {stats['api_err_n']:>3} | {stats['intent_acc']:>5.1f} | "
                f"{stats['slot_exact']:>5.1f} | {stats['non_empty_exact']:>6.1f} | "
                f"{stats['slot_p']:>5.1f} | {stats['slot_r']:>5.1f} | {stats['slot_f1']:>5.1f} | "
                f"{stats['slot_f1_ascii']:>6.1f} | {stats['bad_json']:>6.1f} | {stats['avg_tokens']:>6.1f}"
            )
            summary_rows.append({"model": model_name, "variant": variant, **stats})

    return summary_rows


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("results/ klasorunde hic .jsonl dosyasi bulunamadi.")

    model_data: dict[str, dict[tuple[int, str], dict]] = {}
    api_errors: dict[str, dict[str, int]] = {}
    for path in files:
        good, errs = load_model_records(path)
        model_data[path.stem] = good
        api_errors[path.stem] = errs

    all_rows = print_model_table("Tum Basarili Kayitlar", model_data, api_errors)

    # Check fair cross-model overlap on identical (id, variant) pairs.
    if len(model_data) >= 2:
        key_sets = [set(recs.keys()) for recs in model_data.values()]
        common_keys = set.intersection(*key_sets)
        union_keys = set.union(*key_sets)
        print(f"\nOrtak (id, variant) sayisi: {len(common_keys)} / {len(union_keys)}")
        if len(common_keys) != len(union_keys):
            print("UYARI: Modeller farkli kayit kumelerini tamamlamis! Adil kiyaslama tablosu asagida:")
            print_model_table("Ortak (id, variant) Adil Kiyaslama", model_data, api_errors, key_filter=common_keys)

    if all_rows:
        fieldnames = [
            "model", "variant", "n", "api_err_n", "intent_acc", "slot_exact", "slot_ascii",
            "non_empty_n", "non_empty_exact", "slot_p", "slot_r", "slot_f1", "slot_f1_ascii",
            "bad_json", "changed_n", "changed_intent_acc", "avg_tokens",
        ]
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nOzet tablo kaydedildi: {OUT_CSV}")


if __name__ == "__main__":
    main()