"""Generate publication-ready summary charts for TR-NoisyBench results.

Reads results/summary_scores.csv (produced by src.score) and saves a
side-by-side PNG chart comparing Intent Accuracy and Slot F1 across
noise variants for every evaluated model.
"""

from __future__ import annotations

import csv
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "matplotlib kurulu degil. Once su komutu calistir:\n  pip install matplotlib"
    ) from exc

SUMMARY_CSV = Path("results/summary_scores.csv")
OUT_PNG = Path("results/tr_noisybench_v1.png")
VARIANT_ORDER = ["clean", "ascii", "typo", "spacing", "casual"]
COLORS = ["#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EF4444"]


def _load_summary(path: Path) -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            variant = row["variant"]
            data.setdefault(model, {})[variant] = {
                "n": int(row["n"]),
                "intent_acc": float(row["intent_acc"]),
                "slot_f1": float(row["slot_f1"]),
            }
    return data


def _short_label(model_name: str, model_rows: dict[str, dict]) -> str:
    clean_n = model_rows.get("clean", {}).get("n", 0)
    return f"{model_name} (N={clean_n})"


def main() -> None:
    if not SUMMARY_CSV.exists():
        raise SystemExit(
            "results/summary_scores.csv bulunamadi. Once `python -m src.score` calistir."
        )

    data = _load_summary(SUMMARY_CSV)
    models = sorted(data.keys())
    if not models:
        raise SystemExit("summary_scores.csv bos gorunuyor.")

    variants = [v for v in VARIANT_ORDER if any(v in data[m] for m in models)]
    x_positions = list(range(len(variants)))
    n_models = len(models)
    bar_width = min(0.36, 0.78 / max(1, n_models))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    panels = [
        ("intent_acc", "Intent Accuracy (%)"),
        ("slot_f1", "Slot Micro F1 (%)"),
    ]

    for ax, (metric, title) in zip(axes, panels):
        for m_idx, model in enumerate(models):
            offset = (m_idx - (n_models - 1) / 2) * bar_width
            xs = [x + offset for x in x_positions]
            ys = [data[model].get(v, {}).get(metric, 0.0) for v in variants]
            bars = ax.bar(
                xs,
                ys,
                width=bar_width,
                color=COLORS[m_idx % len(COLORS)],
                label=_short_label(model, data[model]),
                edgecolor="white",
                linewidth=0.6,
            )
            for bar, val in zip(bars, ys):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.5,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1F2937",
                )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(variants, fontsize=10)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (%)", fontsize=10)
    fig.suptitle(
        "TR-NoisyBench V1 — Performance Across Turkish Noise Types",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(3, n_models), frameon=False, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=(0, 0.08, 1, 0.93))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Grafik kaydedildi: {OUT_PNG}")


if __name__ == "__main__":
    main()