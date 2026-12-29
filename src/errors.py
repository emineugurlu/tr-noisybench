import argparse
import json
from pathlib import Path

VARIANTS = ("ascii", "typo", "spacing", "casual")


def tr_lower(text):
    return str(text).replace("İ", "i").replace("I", "ı").lower().strip()


def norm_slots(slots):
    if not isinstance(slots, dict):
        return {}
    out = {}
    for k, v in slots.items():
        key = tr_lower(k)
        if not key:
            continue
        vals = v if isinstance(v, (list, tuple)) else [v]
        cleaned = sorted(tr_lower(x) for x in vals if str(x).strip())
        if cleaned:
            out[key] = cleaned
    return out


def is_intent_ok(row):
    return bool(row.get("parsed_ok")) and row.get("pred_intent") == row.get("gold_intent")


def is_slot_ok(row):
    return bool(row.get("parsed_ok")) and norm_slots(row.get("pred_slots")) == norm_slots(row.get("gold_slots"))


def load_results(path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("error") is not None:
                continue
            rows[(row["id"], row["variant"])] = row
    return rows


def format_example(clean_row, noisy_row, metric):
    if metric == "intent":
        gold = clean_row.get("gold_intent")
        c_pred = clean_row.get("pred_intent")
        n_pred = noisy_row.get("pred_intent")
    else:
        gold = clean_row.get("gold_slots")
        c_pred = clean_row.get("pred_slots")
        n_pred = noisy_row.get("pred_slots")

    return (
        f"- **id {clean_row['id']}**\n"
        f"  - clean: `{clean_row['text']}`\n"
        f"  - {noisy_row['variant']}: `{noisy_row['text']}`\n"
        f"  - gold: `{gold}` | clean_pred: `{c_pred}` | noisy_pred: `{n_pred}`\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="Max examples per direction")
    parser.add_argument("--out", default="results/error_examples.md")
    args = parser.parse_args()

    result_files = sorted(Path("results").glob("*.jsonl"))
    if not result_files:
        print("No result files found in results/.")
        return

    md_lines = ["# Error Examples (clean vs noisy)\n"]

    for path in result_files:
        rows = load_results(path)
        clean_ids = sorted(i for (i, v) in rows if v == "clean")
        print(f"\n=== {path.stem} ===")
        md_lines.append(f"\n## {path.stem}\n")

        for variant in VARIANTS:
            for metric, check in (("intent", is_intent_ok), ("slot_exact", is_slot_ok)):
                broken = []
                fixed = []
                for uid in clean_ids:
                    noisy = rows.get((uid, variant))
                    if noisy is None:
                        continue
                    clean = rows[(uid, "clean")]
                    c_ok = check(clean)
                    n_ok = check(noisy)
                    if c_ok and not n_ok:
                        broken.append((clean, noisy))
                    elif not c_ok and n_ok:
                        fixed.append((clean, noisy))

                n_pairs = sum(1 for uid in clean_ids if (uid, variant) in rows)
                if n_pairs == 0:
                    continue

                print(f"{variant:7s} {metric:10s} | n={n_pairs:3d} | T>B={len(broken):2d} | B>T={len(fixed):2d}")
                md_lines.append(f"\n### {variant} / {metric} (n={n_pairs}, T>B={len(broken)}, B>T={len(fixed)})\n")

                if broken:
                    md_lines.append("\nBroken (T>B):\n")
                    for c, n in broken[: args.limit]:
                        md_lines.append(format_example(c, n, metric))
                if fixed:
                    md_lines.append("\nFixed (B>T):\n")
                    for c, n in fixed[: args.limit]:
                        md_lines.append(format_example(c, n, metric))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(md_lines), encoding="utf-8")
    print(f"\nSaved examples to {out_path}")


if __name__ == "__main__":
    main()