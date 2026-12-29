import pytest

from src.plot import wilson_ci_95
from src.stats import analyze_model, apply_holm_correction, mcnemar_exact_p


def test_mcnemar_exact_p_cases() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(5, 5) == 1.0
    assert mcnemar_exact_p(6, 0) == pytest.approx(2.0 / 64.0)
    assert mcnemar_exact_p(0, 6) == pytest.approx(2.0 / 64.0)


def test_apply_holm_correction_basic_and_monotonic() -> None:
    rows = [{"p_raw": 0.01}, {"p_raw": 0.04}, {"p_raw": 0.20}]
    apply_holm_correction(rows)
    assert [r["p_holm"] for r in rows] == [0.03, 0.08, 0.2]
    assert [r["significant_005"] for r in rows] == [True, False, False]

    # Monotonicity: smaller later adjusted value must stay >= running max
    mono_rows = [{"p_raw": 0.02}, {"p_raw": 0.025}]
    apply_holm_correction(mono_rows)
    assert mono_rows[0]["p_holm"] == 0.04
    assert mono_rows[1]["p_holm"] == 0.04


def test_analyze_model_pairs_clean_vs_noisy() -> None:
    records = {
        (1, "clean"): {
            "parsed_ok": True,
            "gold_intent": "alarm_set",
            "pred_intent": "alarm_set",
            "gold_slots": {},
            "pred_slots": {},
        },
        (1, "typo"): {
            "parsed_ok": True,
            "gold_intent": "alarm_set",
            "pred_intent": "alarm_query",
            "gold_slots": {},
            "pred_slots": {},
        },
        (2, "clean"): {
            "parsed_ok": True,
            "gold_intent": "calendar_set",
            "pred_intent": "calendar_set",
            "gold_slots": {"date": ["yarın"]},
            "pred_slots": {"date": ["yarın"]},
        },
        (2, "typo"): {
            "parsed_ok": True,
            "gold_intent": "calendar_set",
            "pred_intent": "calendar_set",
            "gold_slots": {"date": ["yarın"]},
            "pred_slots": {"date": ["bugün"]},
        },
    }

    rows = analyze_model("demo_model", records)
    by_metric = {(r["metric"], r["variant"]): r for r in rows}

    intent_typo = by_metric[("intent_acc", "typo")]
    assert intent_typo["pairs_n"] == 2
    assert intent_typo["clean_pct"] == 100.0
    assert intent_typo["noisy_pct"] == 50.0
    assert intent_typo["delta_pp"] == -50.0
    assert intent_typo["clean_only_ok"] == 1
    assert intent_typo["noisy_only_ok"] == 0
    assert intent_typo["p_value"] == 1.0

    slot_typo = by_metric[("slot_exact", "typo")]
    assert slot_typo["pairs_n"] == 2
    assert slot_typo["clean_pct"] == 100.0
    assert slot_typo["noisy_pct"] == 50.0
    assert slot_typo["delta_pp"] == -50.0
    assert slot_typo["clean_only_ok"] == 1
    assert slot_typo["noisy_only_ok"] == 0


def test_wilson_ci_95_bounds_and_symmetry() -> None:
    assert wilson_ci_95(0, 0) == (0.0, 0.0, 0.0)

    val_full, low_full, high_full = wilson_ci_95(10, 10)
    assert val_full == 100.0
    assert high_full == 0.0
    assert low_full > 0.0

    val_zero, low_zero, high_zero = wilson_ci_95(0, 10)
    assert val_zero == 0.0
    assert low_zero == 0.0
    assert high_zero > 0.0

    val_half, low_half, high_half = wilson_ci_95(50, 100)
    assert val_half == 50.0
    assert low_half == pytest.approx(high_half, abs=1e-6)