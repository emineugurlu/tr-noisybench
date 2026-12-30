"""Generate fair, publication-ready charts for TR-NoisyBench results.

Compares models strictly on common completed (id, variant) pairs, displays
95% Wilson confidence interval error bars for binomial metrics (Intent
Accuracy and Slot Exact Match), and automatically labels the title
"Preliminary" until all 1,500 matched rows are completed.
"""

from __future__ import annotations

import math
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "matplotlib kurulu degil. Once su komutu calistir:\n  pip install matplotlib"
    ) from exc

from src.score import RESULTS_DIR, VARIANT_ORDER, load_model_records, normalize_slots

OUT_PNG = Path("assets/tr_noisybench_v1.png")
TARGET_COMMON_ROWS = 1500
Z_95 = 1.959964
COLORS = ["#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EF4444"]

DISPLAY_NAMES = {
    "gemini_gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "groq_openai_gpt-oss-120b": "gpt-oss-120b",
    "groq_qwen_qwen3.8-27b": "Qwen 3.8 27B",
}


def display_name(stem: str) -> str:
    """Return a clean human-readable model label."""
    return DISPLAY_NAMES.get(stem, stem)


def wilson_ci_95(successes: int, total: int) -> tuple[float, float, float]:
    """Return (percent, lower_err, upper_err) for a 95% Wilson confidence interval."""
    if total == 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    val = 100.0 * p
    low = 100.0 * max(0.0, center - half)
    high = 100.0 * min(1.0, center + half)
    return val, max(0.0, val - low), max(0.0, high - val)


def _is_intent_ok(rec: dict) -> bool:
    return bool(rec.get("parsed_ok")) and rec.get("pred_intent") == rec.get("gold_intent")


def _is_slot_exact_ok(rec: dict) -> bool:
    if not rec.get("parsed_ok"):
        return False
    return normalize_slots(rec.get("pred_slots")) == normalize_slots(rec.get("gold_slots"))


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("results/ klasorunde hic .jsonl dosyasi bulunamadi.")

    model_data = {}
    for path in files:
        good, _ = load_model_records(path)
        model_data[path.stem] = good

    models = sorted(model_data.keys())
    common_keys = set.intersection(*(set(model_data[m].keys()) for m in models))
    complete_ids = {
        uid
        for uid in {k[0] for k in common_keys}
        if all((uid, v) in common_keys for v in VARIANT_ORDER)
    }
    common_keys = {k for k in common_keys if k[0] in complete_ids}
    if not common_keys:
        raise SystemExit("Modeller arasinda hic ortak tamamlanan (id, variant) kaydi yok.")

    variants = [v for v in VARIANT_ORDER if any(k[1] == v for k in common_keys)]
    variant_counts = {v: sum(1 for k in common_keys if k[1] == v) for v in variants}
    common_id_count = len({k[0] for k in common_keys})
    is_preliminary = len(common_keys) < TARGET_COMMON_ROWS

    x_positions = list(range(len(variants)))
    n_models = len(models)
    bar_width = min(0.36, 0.78 / max(1, n_models))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    panels = [
        (_is_intent_ok, "Intent Accuracy (%)"),
        (_is_slot_exact_ok, "Slot Exact Match (%)"),
    ]

    for ax, (check_fn, title) in zip(axes, panels):
        for m_idx, model in enumerate(models):
            offset = (m_idx - (n_models - 1) / 2) * bar_width
            xs = [x + offset for x in x_positions]
            ys: list[float] = []
            lows: list[float] = []
            highs: list[float] = []

            for v in variants:
                keys_v = [k for k in common_keys if k[1] == v]
                hits = sum(1 for k in keys_v if check_fn(model_data[model][k]))
                val, low_err, high_err = wilson_ci_95(hits, len(keys_v))
                ys.append(val)
                lows.append(low_err)
                highs.append(high_err)

            bars = ax.bar(
                xs,
                ys,
                width=bar_width,
                yerr=[lows, highs],
                capsize=3.5,
                error_kw={"elinewidth": 1.1, "ecolor": "#374151"},
                color=COLORS[m_idx % len(COLORS)],
                label=display_name(model),
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            for bar, val, high_err in zip(bars, ys, highs):
                label_y = min(108.5, val + high_err + 1.8)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    label_y,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1F2937",
                )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"{v}\n(n={variant_counts[v]})" for v in variants], fontsize=9.5)
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (%) with 95% Wilson CI", fontsize=10)
    prefix = "Preliminary — " if is_preliminary else ""
    fig.suptitle(
        f"{prefix}TR-NoisyBench V1: Paired Comparison ({common_id_count} common utterances, {len(common_keys)} rows)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(3, n_models), frameon=False, bbox_to_anchor=(0.5, 0.015))

    plt.tight_layout(rect=(0, 0.08, 1, 0.92))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Grafik kaydedildi: {OUT_PNG} (ortak kayit: {len(common_keys)})")


if __name__ == "__main__":
    main()