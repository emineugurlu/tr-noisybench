"""Exact McNemar paired significance tests for TR-NoisyBench results.

Compares each noisy variant (ascii, typo, spacing, casual) against the
matched clean baseline on the exact same utterance IDs, without requiring
extra third-party packages like scipy.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from src.score import RESULTS_DIR, VARIANT_ORDER, load_model_records, normalize_slots

OUT_CSV = RESULTS_DIR / "stats_mcnemar.csv"
NOISY_VARIANTS = [v for v in VARIANT_ORDER if v != "clean"]


def mcnemar_exact_p(clean_only: int, noisy_only: int) -> float:
    """Compute two-sided exact McNemar p-value from discordant pair counts."""
    total = clean_only + noisy_only
    if total == 0:
        return 1.0
    k = min(clean_only, noisy_only)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail)


def _is_intent_ok(rec: dict) -> bool:
    return bool(rec.get("parsed_ok")) and rec.get("pred_intent") == rec.get("gold_intent")


def _is_slot_exact_ok(rec: dict) -> bool:
    if not rec.get("parsed_ok"):
        return False
    return normalize_slots(rec.get("pred_slots")) == normalize_slots(rec.get("gold_slots"))


def analyze_model(model_name: str, records: dict[tuple[int, str], dict]) -> list[dict]:
    """Run paired clean-vs-noisy McNemar tests for intent and slot exact match."""
    results: list[dict] = []
    all_ids = sorted({uid for uid, _ in records.keys()})

    for metric_name, check_fn in [
        ("intent_acc", _is_intent_ok),
        ("slot_exact", _is_slot_exact_ok),
    ]:
        for variant in NOISY_VARIANTS:
            pairs = [
                (records[(uid, "clean")], records[(uid, variant)])
                for uid in all_ids
                if (uid, "clean") in records and (uid, variant) in records
            ]
            n = len(pairs)
            if n == 0:
                continue

            clean_ok = 0
            noisy_ok = 0
            b_clean_only = 0  # clean RIGHT, noisy WRONG
            c_noisy_only = 0  # clean WRONG, noisy RIGHT

            for c_rec, n_rec in pairs:
                c_hit = check_fn(c_rec)
                n_hit = check_fn(n_rec)
                if c_hit:
                    clean_ok += 1
                if n_hit:
                    noisy_ok += 1
                if c_hit and not n_hit:
                    b_clean_only += 1
                elif n_hit and not c_hit:
                    c_noisy_only += 1

            clean_pct = 100.0 * clean_ok / n
            noisy_pct = 100.0 * noisy_ok / n
            delta_pp = noisy_pct - clean_pct
            p_val = mcnemar_exact_p(b_clean_only, c_noisy_only)

            results.append(
                {
                    "model": model_name,
                    "metric": metric_name,
                    "variant": variant,
                    "pairs_n": n,
                    "clean_pct": round(clean_pct, 1),
                    "noisy_pct": round(noisy_pct, 1),
                    "delta_pp": round(delta_pp, 1),
                    "clean_only_ok": b_clean_only,
                    "noisy_only_ok": c_noisy_only,
                    "p_value": round(p_val, 4),
                    "significant_005": p_val < 0.05,
                }
            )
    return results


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("results/ klasorunde hic .jsonl dosyasi bulunamadi.")

    all_rows: list[dict] = []
    for path in files:
        good, _ = load_model_records(path)
        model_rows = analyze_model(path.stem, good)
        all_rows.extend(model_rows)

        print(f"\n=== {path.stem} (Eslestirilmis McNemar Testi) ===")
        print(
            f"{'Metrik':<11} | {'Varyant':<8} | {'N':>3} | {'Temiz%':>6} | "
            f"{'Bozuk%':>6} | {'Fark':>6} | {'T>B':>3} | {'B>T':>3} | {'p':>6} | Sonuc"
        )
        print("-" * 92)
        for r in model_rows:
            flag = "ANLAMLI (*)" if r["significant_005"] else "degil"
            print(
                f"{r['metric']:<11} | {r['variant']:<8} | {r['pairs_n']:>3} | "
                f"{r['clean_pct']:>6.1f} | {r['noisy_pct']:>6.1f} | {r['delta_pp']:>+6.1f} | "
                f"{r['clean_only_ok']:>3} | {r['noisy_only_ok']:>3} | {r['p_value']:>6.4f} | {flag}"
            )

    if all_rows:
        fieldnames = [
            "model", "metric", "variant", "pairs_n", "clean_pct", "noisy_pct",
            "delta_pp", "clean_only_ok", "noisy_only_ok", "p_value", "significant_005",
        ]
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nIstatistik tablosu kaydedildi: {OUT_CSV}")


if __name__ == "__main__":
    main()