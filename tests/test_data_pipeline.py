import json
from collections import defaultdict
from pathlib import Path

import pytest

from src.build_dataset import NOISE_CONFIGS
from src.sample import is_clean_sentence, parse_slots

CLEAN_PATH = Path("data/processed/clean_300.jsonl")
NOISY_PATH = Path("data/processed/noisy_v1.jsonl")
EXPECTED_VARIANTS = {"clean", "ascii", "typo", "spacing", "casual"}


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_is_clean_sentence_filters_correctly() -> None:
    assert is_clean_sentence("") is False
    assert is_clean_sentence("   ") is False
    assert is_clean_sentence("iki kelime") is False
    assert is_clean_sentence("alarm ımı kur") is False
    assert is_clean_sentence("uçuş um iptal oldu") is False
    assert is_clean_sentence("bana bir bardak su getir") is True
    assert is_clean_sentence("yarın sabah da alarm kur") is True


def test_parse_slots_extracts_and_groups() -> None:
    assert parse_slots("") == {}
    assert parse_slots(None) == {}  # type: ignore[arg-type]
    assert parse_slots("yarın sabah alarm kur") == {}
    assert parse_slots("[date : yarın] [time : saat beşte] alarm kur") == {
        "date": ["yarın"],
        "time": ["saat beşte"],
    }
    assert parse_slots("[person : ali] ve [person : ayşe] ile görüş") == {
        "person": ["ali", "ayşe"],
    }


def test_noise_configs_match_v1_plan() -> None:
    pairs = [(name, ratio) for name, _, ratio in NOISE_CONFIGS]
    assert pairs == [
        ("ascii", 1.0),
        ("typo", 0.20),
        ("spacing", 0.20),
        ("casual", 0.20),
    ]


@pytest.mark.skipif(not CLEAN_PATH.exists(), reason="clean_300.jsonl henüz oluşturulmamış")
def test_clean_300_jsonl_integrity() -> None:
    rows = _read_jsonl(CLEAN_PATH)
    assert len(rows) == 300

    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 300

    required_keys = {"id", "intent", "scenario", "utt", "annot_utt", "slots"}
    for r in rows:
        assert required_keys.issubset(r.keys())
        assert is_clean_sentence(r["utt"])


@pytest.mark.skipif(not NOISY_PATH.exists(), reason="noisy_v1.jsonl henüz oluşturulmamış")
def test_noisy_v1_jsonl_integrity() -> None:
    rows = _read_jsonl(NOISY_PATH)
    assert len(rows) == 1500

    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        assert r["changed"] == (r["text"] != r["clean_text"])
        by_id[r["id"]].append(r)

    assert len(by_id) == 300
    for group in by_id.values():
        assert len(group) == 5
        assert {r["variant"] for r in group} == EXPECTED_VARIANTS

        clean_rows = [r for r in group if r["variant"] == "clean"]
        assert len(clean_rows) == 1
        clean_row = clean_rows[0]
        assert clean_row["text"] == clean_row["clean_text"]
        assert clean_row["changed"] is False
        assert clean_row["seed"] is None

        for r in group:
            assert r["clean_text"] == clean_row["clean_text"]
            assert r["intent"] == clean_row["intent"]
            assert r["slots"] == clean_row["slots"]