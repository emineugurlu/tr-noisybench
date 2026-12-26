"""Unit tests for all 11 TR-NoisyBench noise functions in src/noise.py."""


from __future__ import annotations

import random

import pytest

from src.noise import (
    CASUAL_MAP,
    KEYBOARD_NEIGHBORS,
    add_ascii_noise,
    add_case_noise,
    add_casual_noise,
    add_deletion_noise,
    add_duplication_noise,
    add_keyboard_noise,
    add_punctuation_noise,
    add_spacing_noise,
    add_transposition_noise,
    add_turkish_char_noise,
    add_typo_noise,
    
)

ALL_FUNCTIONS = [
    add_ascii_noise,
    add_typo_noise,
    add_spacing_noise,
    add_casual_noise,
    add_keyboard_noise,
    add_deletion_noise,
    add_duplication_noise,
    add_transposition_noise,
    add_punctuation_noise,
    add_case_noise,
    add_turkish_char_noise,
]

NORMAL_TEXT = "Lütfen yarın sabah saat beşte İstanbul için alarm kur, teşekkürler!"
TR_TEXT = "Çiğdem öğretmene İstanbul'dan ışıklı şemsiye götür."
SINGLE_WORD = "merhaba"


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_empty_and_whitespace(fn):
    assert fn("") == ""
    assert fn("   ") == "   "


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_ratio_zero_returns_unchanged(fn):
    assert fn(NORMAL_TEXT, ratio=0.0, seed=42) == NORMAL_TEXT
    assert fn(TR_TEXT, ratio=0.0, seed=42) == TR_TEXT
    assert fn(SINGLE_WORD, ratio=0.0, seed=42) == SINGLE_WORD


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_ratio_one_changes_normal_text(fn):
    noisy = fn(NORMAL_TEXT, ratio=1.0, seed=42)
    assert isinstance(noisy, str)
    assert noisy != NORMAL_TEXT


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_single_word_is_safe(fn):
    result = fn(SINGLE_WORD, ratio=1.0, seed=42)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_seed_reproducibility(fn):
    out1 = fn(NORMAL_TEXT, ratio=0.5, seed=123)
    out2 = fn(NORMAL_TEXT, ratio=0.5, seed=123)
    assert out1 == out2


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_shared_rng_reproducibility(fn):
    out1 = fn(NORMAL_TEXT, ratio=0.5, rng=random.Random(99))
    out2 = fn(NORMAL_TEXT, ratio=0.5, rng=random.Random(99))
    assert out1 == out2


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_invalid_ratio_raises(fn):
    with pytest.raises(ValueError):
        fn(NORMAL_TEXT, ratio=-0.1)
    with pytest.raises(ValueError):
        fn(NORMAL_TEXT, ratio=1.5)


def test_turkish_ascii_folding():
    assert add_ascii_noise("İstanbul'da ışıkları kapat", ratio=1.0) == "Istanbul'da isiklari kapat"
    assert add_ascii_noise("ÇİĞDEM ÖŞÜ", ratio=1.0) == "CIGDEM OSU"


def test_turkish_char_noise_bidirectional():
    assert add_turkish_char_noise("ğşçöüıİ", ratio=1.0, seed=1) == "gscouiI"
    assert add_turkish_char_noise("gscouiI", ratio=1.0, seed=1) == "ğşçöüıİ"


def test_case_noise_preserves_turkish_i_rules():
    noisy = add_case_noise("İstanbul ve ışık", ratio=1.0, seed=7)
    assert "\u0307" not in noisy


def test_casual_noise_known_abbreviations():
    out = add_casual_noise("merhaba lütfen tamam teşekkürler", ratio=1.0, seed=1)
    assert out == "mrb ltfn tmm tşk"


def test_deletion_noise_shortens_words():
    out = add_deletion_noise("merhaba dünya", ratio=1.0, seed=1)
    assert len(out) == len("merhaba dünya") - 2


def test_duplication_noise_lengthens_words():
    out = add_duplication_noise("merhaba dünya", ratio=1.0, seed=1)
    assert len(out) == len("merhaba dünya") + 2


def test_transposition_noise_preserves_length():
    out = add_transposition_noise("merhaba dünya", ratio=1.0, seed=1)
    assert len(out) == len("merhaba dünya")
    assert out != "merhaba dünya"


def test_spacing_noise_handles_single_word_and_multi_word():
    single = add_spacing_noise("istanbul", ratio=1.0, seed=3)
    assert " " in single
    multi = add_spacing_noise("yarın sabah erken kalk", ratio=1.0, seed=3)
    assert isinstance(multi, str)
    assert multi != "yarın sabah erken kalk"


def test_punctuation_noise_on_plain_text():
    out = add_punctuation_noise("yarın sabah gel", ratio=1.0, seed=5)
    assert any(ch in out for ch in ".,!?;:")


def test_punctuation_noise_preserves_turkish_letters():
    out = add_punctuation_noise(TR_TEXT, ratio=1.0, seed=5)
    assert "Çiğdem" in out
    assert "şemsiye" in out
WS_TEXT = "  merhaba   dünya\nsabah\tgel  "


@pytest.mark.parametrize("fn", ALL_FUNCTIONS)
def test_preserves_whitespace_newlines_and_tabs(fn):
    out = fn(WS_TEXT, ratio=0.5, seed=42)
    assert out.startswith("  ") and out.endswith("  ")
    assert "\n" in out and "\t" in out
    if fn is not add_spacing_noise:
        assert "   " in out


def test_spacing_noise_does_not_merge_across_newline_or_tab():
    out = add_spacing_noise(WS_TEXT, ratio=1.0, seed=42)
    assert out.startswith("  ") and out.endswith("  ")
    assert "\n" in out and "\t" in out

@pytest.mark.parametrize(
    "fn",
    [
        add_typo_noise,
        add_keyboard_noise,
        add_deletion_noise,
        add_duplication_noise,
        add_transposition_noise,
        add_case_noise,
    ],
)
def test_ratio_uses_eligible_words_not_all_tokens(fn):
    text = "1 2 3 4 5 6 7 8 merhaba dünya"
    out = fn(text, ratio=0.20, seed=42)
    orig_words = text.split()[-2:]
    out_words = out.split()[-2:]
    changed = sum(o != n for o, n in zip(orig_words, out_words))
    assert changed == 1

def test_punctuation_noise_treats_ellipsis_as_one_unit():
    for seed in range(20):
        out = add_punctuation_noise("tamam... yarın gelirim", ratio=1.0, seed=seed)
        assert not any(bad in out for bad in ("..?", "..!", "..,", "..;"))


def test_punctuation_noise_plain_text_uses_only_commas_mid_sentence():
    out = add_punctuation_noise("yarın sabah erken gel", ratio=1.0, seed=5)
    # Remove the final punctuation mark and check middle words.
    middle = out[:-1]
    assert "." not in middle
    assert ";" not in middle
    assert out[-1] in ".!?"

def test_casual_fallback_drops_inner_vowel_without_elongation():
    for seed in range(20):
        out = add_casual_noise("kapat", ratio=1.0, seed=seed)
        assert len(out) < len("kapat")
        assert "aaa" not in out
        assert "ttt" not in out

def test_delete_and_transpose_keep_digits_and_apostrophe():
    for seed in range(20):
        deleted = add_deletion_noise("7'de", ratio=1.0, seed=seed)
        transposed = add_transposition_noise("7'de", ratio=1.0, seed=seed)
        assert deleted.startswith("7'")
        assert transposed.startswith("7'")


def test_case_toggle_always_changes_letter_on_mixed_token():
    for seed in range(20):
        out = add_case_noise("7'De", ratio=1.0, seed=seed)
        assert out != "7'De"
        assert out.startswith("7'")
def test_keyboard_neighbors_is_symmetric():
    for key, nbs in KEYBOARD_NEIGHBORS.items():
        for nb in nbs:
            assert key in KEYBOARD_NEIGHBORS[nb], f"{key} <-> {nb} simetrik degil"


def test_casual_map_cleaned_entries():
    assert "çünkü" not in CASUAL_MAP
    assert "beni" not in CASUAL_MAP
    assert "fiyatı" not in CASUAL_MAP
    assert "haftasonu" not in CASUAL_MAP
    assert CASUAL_MAP["şimdi"].startswith("ş")