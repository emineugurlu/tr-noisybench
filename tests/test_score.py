import json
from collections import Counter
from pathlib import Path

from src.score import (
    compute_prf,
    load_model_records,
    normalize_slots,
    normalize_text,
    score_rows,
    slots_to_counter,
)


def test_normalize_text_turkish_and_spaces() -> None:
    assert normalize_text("  İSTANBUL   IĞDIR\tŞişli  ") == "istanbul ığdır şişli"
    assert normalize_text("  İSTANBUL   IĞDIR\tŞişli  ", ascii_fold=True) == "istanbul igdir sisli"


def test_normalize_slots_sorting_scalar_and_empty() -> None:
    assert normalize_slots(None) == {}
    assert normalize_slots({"date": "  Yarın  ", "empty": ["", "   "]}) == {"date": ["yarın"]}
    assert normalize_slots({"b": ["iki", "bir"], "a": ["Üç"]}) == {
        "a": ["üç"],
        "b": ["bir", "iki"],
    }
    assert normalize_slots({"tarih": ["Şişli"]}, ascii_fold=True) == {"tarih": ["sisli"]}


def test_slots_to_counter_keeps_duplicates() -> None:
    bag = slots_to_counter({"person": ["ali", "ali"], "date": ["yarın"]})
    assert bag == Counter({("person", "ali"): 2, ("date", "yarın"): 1})


def test_compute_prf_cases() -> None:
    assert compute_prf(0, 0, 0) == (0.0, 0.0, 0.0)
    assert compute_prf(2, 1, 1) == (66.7, 66.7, 66.7)
    assert compute_prf(1, 0, 1) == (100.0, 50.0, 66.7)


def test_load_model_records_dedup_and_api_errors(tmp_path: Path) -> None:
    log_file = tmp_path / "sample.jsonl"
    lines = [
        {"id": 1, "variant": "clean", "error": "429 rate limit"},
        {"id": 1, "variant": "clean", "error": None, "pred_intent": "alarm_set"},
        {"id": 2, "variant": "typo", "error": "timeout"},
        {"id": 3, "variant": "ascii", "error": None, "pred_intent": "old"},
        {"id": 3, "variant": "ascii", "error": None, "pred_intent": "new"},
    ]
    log_file.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in lines) + "\n\n",
        encoding="utf-8",
    )

    good, api_errors = load_model_records(log_file)

    assert set(good.keys()) == {(1, "clean"), (3, "ascii")}
    assert good[(1, "clean")]["pred_intent"] == "alarm_set"
    assert good[(3, "ascii")]["pred_intent"] == "new"
    assert api_errors["clean"] == 0
    assert api_errors["typo"] == 1


def test_score_rows_empty_returns_empty_dict() -> None:
    assert score_rows([]) == {}


def test_score_rows_mixed_metrics() -> None:
    rows = [
        # 1) Boş slotlu, her şey doğru
        {
            "parsed_ok": True,
            "changed": False,
            "gold_intent": "general_joke",
            "pred_intent": "general_joke",
            "gold_slots": {},
            "pred_slots": {},
            "prompt_tokens": 100,
            "completion_tokens": 20,
        },
        # 2) Dolu slotlu; Türkçe karakter farkı (yarın vs yarin) var
        {
            "parsed_ok": True,
            "changed": True,
            "gold_intent": "calendar_set",
            "pred_intent": "calendar_set",
            "gold_slots": {"date": ["yarın"]},
            "pred_slots": {"date": ["yarin"]},
            "prompt_tokens": 100,
            "completion_tokens": 40,
        },
        # 3) Bozuk JSON; pred_slots dolu bile olsa yok sayılmalı
        {
            "parsed_ok": False,
            "changed": True,
            "gold_intent": "alarm_set",
            "pred_intent": "alarm_set",
            "gold_slots": {"time": ["beşte"]},
            "pred_slots": {"time": ["beşte"]},
            "prompt_tokens": None,
            "completion_tokens": None,
        },
    ]

    stats = score_rows(rows, api_err_n=2)

    assert stats["n"] == 3
    assert stats["api_err_n"] == 2
    assert stats["intent_acc"] == 66.7
    assert stats["slot_exact"] == 33.3
    assert stats["slot_ascii"] == 66.7
    assert stats["non_empty_n"] == 2
    assert stats["non_empty_exact"] == 0.0
    assert stats["slot_p"] == 0.0
    assert stats["slot_r"] == 0.0
    assert stats["slot_f1"] == 0.0
    assert stats["slot_f1_ascii"] == 66.7
    assert stats["bad_json"] == 33.3
    assert stats["changed_n"] == 2
    assert stats["changed_intent_acc"] == 50.0
    assert stats["avg_tokens"] == 130.0