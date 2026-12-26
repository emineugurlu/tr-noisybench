"""TR-NoisyBench noise generators for Turkish text robustness evaluation.

Provides 11 deterministic, seed-reproducible noise functions covering Turkish
character folding, keyboard typos, spacing errors, casual abbreviations,
punctuation perturbations, and Turkish-aware casing errors.
"""

from __future__ import annotations

import random
import re
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# Turkish character tables and constants
# ---------------------------------------------------------------------------

TR_TO_ASCII: dict[str, str] = {
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
}
_TR_TO_ASCII_TABLE = str.maketrans(TR_TO_ASCII)

ASCII_TO_TR: dict[str, str] = {
    "c": "ç", "C": "Ç",
    "g": "ğ", "G": "Ğ",
    "i": "ı", "I": "İ",
    "o": "ö", "O": "Ö",
    "s": "ş", "S": "Ş",
    "u": "ü", "U": "Ü",
}

# Bidirectional Turkish <-> ASCII swap pairs for add_turkish_char_noise.
TR_CHAR_SWAPS: dict[str, str] = {**TR_TO_ASCII, **ASCII_TO_TR}

# Turkish-aware lowercase / uppercase maps (avoids Python's locale bugs on İ/I/ı/i).
_TR_LOWER_MAP = str.maketrans({"İ": "i", "I": "ı"})
_TR_UPPER_MAP = str.maketrans({"i": "İ", "ı": "I"})

# Turkish Q keyboard neighbor keys (lowercase).
KEYBOARD_NEIGHBORS: dict[str, str] = {
    "a": "sq", "b": "vn", "c": "xv", "ç": "ö", "d": "sf",
    "e": "wr", "f": "dg", "g": "fh", "ğ": "ü", "h": "gj",
    "ı": "uo", "i": "şo", "j": "hk", "k": "jl", "l": "kş",
    "m": "n",  "n": "bm", "o": "ıp", "ö": "mç", "p": "oğ",
    "r": "et", "s": "ad", "ş": "li", "t": "ry", "u": "yı",
    "ü": "ğp", "v": "cb", "y": "tu", "z": "x",
}

CASUAL_MAP: dict[str, str] = {
    "bir": "bi",
    "değil": "diil",
    "tamam": "tmm",
    "teşekkür": "tşk",
    "teşekkürler": "tşk",
    "lütfen": "ltfn",
    "merhaba": "mrb",
    "selam": "slm",
    "haber": "hbr",
    "nerede": "nerde",
    "burada": "burda",
    "orada": "orda",
    "sonra": "snra",
    "şimdi": "smd",
    "yarın": "yrn",
    "hafta": "hft",
    "haftasonu": "hftsonu",
    "mesaj": "msj",
    "nasıl": "nsl",
    "çünkü": "cnku",
    "beni": "bn",
    "bana": "bna",
    "fiyatı": "fyt",
}

VOWELS: frozenset[str] = frozenset("aeıioöuüAEIİOÖUÜ")
PUNCT_CHARS: tuple[str, ...] = (".", ",", "!", "?", ";", ":")
_WORD_PUNCT_RE = re.compile(r"^([^\w]*)([\w']+)([^\w]*)$", re.UNICODE)
_SENTENCE_END_PUNCT = frozenset(".!?")
_WS_SPLIT_RE = re.compile(r"(\s+)")
_PUNCT_SPAN_RE = re.compile(r"[.,!?;:]+")


# ---------------------------------------------------------------------------
# Shared helper utilities
# ---------------------------------------------------------------------------

def _get_rng(
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> random.Random:
    """Return a shared Random instance; prefers an explicit `rng` over `seed`."""
    if rng is not None:
        return rng
    return random.Random(seed)


def _validate_ratio(ratio: float) -> float:
    """Validate that `ratio` is within [0.0, 1.0]."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio 0.0 ile 1.0 arasinda olmali, verilen: {ratio}")
    return ratio


def _tr_lower(text: str) -> str:
    """Convert text to lowercase using Turkish İ/i and I/ı rules."""
    return text.translate(_TR_LOWER_MAP).lower()


def _tr_upper(text: str) -> str:
    """Convert text to uppercase using Turkish i/İ and ı/I rules."""
    return text.translate(_TR_UPPER_MAP).upper()


def _match_case(original: str, replacement: str) -> str:
    """Preserve uppercase/titlecase styling of `original` on `replacement`."""
    if original.isupper():
        return _tr_upper(replacement)
    if len(original) > 0 and original[0].isupper() and original[1:].islower():
        return _tr_upper(replacement[0]) + _tr_lower(replacement[1:])
    return replacement


def _split_word_punct(token: str) -> tuple[str, str, str]:
    """Split a token into (leading_punct, core_word, trailing_punct)."""
    match = _WORD_PUNCT_RE.match(token)
    if not match:
        return ("", token, "")
    return match.group(1), match.group(2), match.group(3)


def _select_indices(
    eligible: list[int],
    total_count: int,
    ratio: float,
    rng: random.Random,
) -> list[int]:
    """Pick indices to perturb based on `ratio`.

    - ratio == 0 -> empty list
    - ratio == 1 -> all eligible indices
    - 0 < ratio < 1 -> at least 1 index (if eligible is non-empty)
    """
    if ratio <= 0.0 or not eligible:
        return []
    if ratio >= 1.0:
        return list(eligible)
    count = max(1, round(total_count * ratio))
    return rng.sample(eligible, k=min(count, len(eligible)))
def _split_tokens_and_ws(text: str) -> tuple[list[str], list[int]]:
    """Split text into alternating token and whitespace chunks.

    Returns (parts, token_indices) so every original space, tab, and newline
    can be preserved verbatim while transforms only touch word tokens.
    """
    parts = _WS_SPLIT_RE.split(text)
    token_indices = [i for i, p in enumerate(parts) if p and not p.isspace()]
    return parts, token_indices

def _apply_to_words(
    text: str,
    ratio: float,
    rng: random.Random,
    is_eligible: Callable[[str], bool],
    transform: Callable[[str, random.Random], str],
) -> str:
    """Apply a word-level noise transform to a ratio-controlled subset of tokens."""
    _validate_ratio(ratio)
    if not text or not text.strip() or ratio == 0.0:
        return text

    parts, token_indices = _split_tokens_and_ws(text)
    tokens = [parts[i] for i in token_indices]
    parsed = [_split_word_punct(tok) for tok in tokens]
    eligible = [i for i, (_, core, _) in enumerate(parsed) if is_eligible(core)]
    chosen = _select_indices(eligible, len(eligible), ratio, rng)

    for i in chosen:
        lead, core, trail = parsed[i]
        parts[token_indices[i]] = f"{lead}{transform(core, rng)}{trail}"

    return "".join(parts)
    parsed = [_split_word_punct(tok) for tok in tokens]
    eligible = [i for i, (_, core, _) in enumerate(parsed) if is_eligible(core)]
    chosen = _select_indices(eligible, len(tokens), ratio, rng)

    for i in chosen:
        lead, core, trail = parsed[i]
        tokens[i] = f"{lead}{transform(core, rng)}{trail}"

    return " ".join(tokens)


def _apply_to_char_indices(
    text: str,
    ratio: float,
    rng: random.Random,
    eligible: list[int],
    transform: Callable[[str], str],
) -> str:
    """Replace selected character positions in `text` using `transform`."""
    chosen = set(_select_indices(eligible, len(eligible), ratio, rng))
    if not chosen:
        return text
    return "".join(transform(ch) if i in chosen else ch for i, ch in enumerate(text))


# ---------------------------------------------------------------------------
# Existing core functions (preserved API + unified ratio/seed/rng)
# ---------------------------------------------------------------------------

def add_ascii_noise(
    text: str,
    ratio: float = 1.0,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Fold Turkish special characters (ç, ğ, ı, İ, ö, ş, ü) to ASCII equivalents.

    Parameters:
        text: Input string.
        ratio: Fraction of Turkish special characters to fold (0.0 to 1.0).
            Defaults to 1.0 for backward compatibility.
        seed: Optional random seed for reproducibility.
        rng: Optional pre-seeded ``random.Random`` instance.
    """
    _validate_ratio(ratio)
    if not text or ratio == 0.0:
        return text
    if ratio >= 1.0:
        return text.translate(_TR_TO_ASCII_TABLE)

    gen = _get_rng(seed, rng)
    eligible = [i for i, ch in enumerate(text) if ch in TR_TO_ASCII]
    return _apply_to_char_indices(text, ratio, gen, eligible, lambda ch: TR_TO_ASCII[ch])


def _keyboard_substitute(word: str, rng: random.Random) -> str:
    """Replace one character with a Turkish Q keyboard neighbor."""
    candidates = [i for i, ch in enumerate(word) if _tr_lower(ch) in KEYBOARD_NEIGHBORS]
    if not candidates:
        return word
    idx = rng.choice(candidates)
    ch = word[idx]
    rep = rng.choice(KEYBOARD_NEIGHBORS[_tr_lower(ch)])
    return word[:idx] + (_tr_upper(rep) if ch.isupper() else rep) + word[idx + 1:]


def _delete_char(word: str, rng: random.Random) -> str:
    """Delete one character from a word of length >= 2."""
    if len(word) < 2:
        return word
    idx = rng.randrange(len(word))
    return word[:idx] + word[idx + 1:]


def _duplicate_char(word: str, rng: random.Random) -> str:
    """Duplicate one alphabetic character in a word."""
    candidates = [i for i, ch in enumerate(word) if ch.isalpha()]
    if not candidates:
        return word
    idx = rng.choice(candidates)
    return word[:idx] + word[idx] * 2 + word[idx + 1:]


def _transpose_chars(word: str, rng: random.Random) -> str:
    """Swap two adjacent characters inside a word of length >= 2."""
    if len(word) < 2:
        return word
    diff_positions = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
    swap_idx = rng.choice(diff_positions) if diff_positions else rng.randrange(len(word) - 1)
    return word[:swap_idx] + word[swap_idx + 1] + word[swap_idx] + word[swap_idx + 2:]


def _corrupt_word_typo(word: str, rng: random.Random) -> str:
    """Apply one random typo operation (keyboard, deletion, or transposition)."""
    op = rng.choice(["keyboard", "delete", "transpose"])
    if op == "keyboard":
        result = _keyboard_substitute(word, rng)
        return result if result != word else _delete_char(word, rng)
    if op == "delete":
        return _delete_char(word, rng)
    return _transpose_chars(word, rng)


def add_typo_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Introduce mixed keyboard/deletion/transposition typos into words.

    Parameters:
        text: Input string.
        ratio: Fraction of words to corrupt (0.0 to 1.0).
        seed: Optional random seed for reproducibility.
        rng: Optional pre-seeded ``random.Random`` instance.
    """
    gen = _get_rng(seed, rng)
    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: len(w) >= 3 and any(ch.isalpha() for ch in w),
        transform=_corrupt_word_typo,
    )


def add_spacing_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Merge adjacent words or split long words at random positions.

    Parameters:
        text: Input string.
        ratio: Fraction of spacing operations relative to word count (0.0 to 1.0).
        seed: Optional random seed for reproducibility.
        rng: Optional pre-seeded ``random.Random`` instance.
    """
    _validate_ratio(ratio)
    if not text or not text.strip() or ratio == 0.0:
        return text

    gen = _get_rng(seed, rng)
    parts, token_indices = _split_tokens_and_ws(text)
    if not token_indices:
        return text

    # Single-word input can only be split if it is long enough.
    if len(token_indices) == 1:
        idx = token_indices[0]
        word = parts[idx]
        if len(word) >= 4:
            cut = gen.randrange(2, len(word) - 1)
            parts[idx] = f"{word[:cut]} {word[cut:]}"
            return "".join(parts)
        return text

    ops_count = len(token_indices) if ratio >= 1.0 else max(1, round(len(token_indices) * ratio))

    for _ in range(ops_count):
        # Only merge adjacent words separated by plain spaces (never across \n or \t).
        mergeable = [
            k for k in range(len(token_indices) - 1)
            if "\n" not in "".join(parts[token_indices[k] + 1 : token_indices[k + 1]])
            and "\t" not in "".join(parts[token_indices[k] + 1 : token_indices[k + 1]])
        ]
        long_enough = [k for k, idx in enumerate(token_indices) if len(parts[idx]) >= 5]

        if long_enough and mergeable:
            op = gen.choice(["merge", "split"])
        elif long_enough:
            op = "split"
        elif mergeable:
            op = "merge"
        else:
            break

        if op == "merge":
            k = gen.choice(mergeable)
            left_idx = token_indices[k]
            right_idx = token_indices[k + 1]
            parts[left_idx] = parts[left_idx] + parts[right_idx]
            del parts[left_idx + 1 : right_idx + 1]
            token_indices = [i for i, p in enumerate(parts) if p and not p.isspace()]
        else:
            k = gen.choice(long_enough)
            idx = token_indices[k]
            word = parts[idx]
            cut = gen.randrange(2, len(word) - 2)
            parts[idx : idx + 1] = [word[:cut], " ", word[cut:]]
            token_indices = [i for i, p in enumerate(parts) if p and not p.isspace()]

    return "".join(parts)


def _casual_fallback(word: str, rng: random.Random) -> str:
    """Shorten a word by dropping one inner vowel or elongating its last vowel."""
    inner_vowels = [
        j for j, ch in enumerate(word)
        if 0 < j < len(word) - 1 and ch in VOWELS
    ]
    if inner_vowels and rng.random() < 0.6:
        j = rng.choice(inner_vowels)
        return word[:j] + word[j + 1:]

    all_vowels = [j for j, ch in enumerate(word) if ch in VOWELS]
    if all_vowels:
        last_v = all_vowels[-1]
        return word[:last_v] + word[last_v] * 3 + word[last_v + 1:]
    return word + word[-1] * 2


def add_casual_noise(
    text: str,
    ratio: float = 1.0,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Apply Turkish informal chat abbreviations; falls back to vowel drop/elongation.

    Parameters:
        text: Input string.
        ratio: Fraction of eligible words to transform (0.0 to 1.0).
            Defaults to 1.0 so existing calls transform all matching casual words.
        seed: Optional random seed for reproducibility.
        rng: Optional pre-seeded ``random.Random`` instance.
    """
    _validate_ratio(ratio)
    if not text or not text.strip() or ratio == 0.0:
        return text

    gen = _get_rng(seed, rng)
    parts, token_indices = _split_tokens_and_ws(text)
    tokens = [parts[i] for i in token_indices]
    parsed = [_split_word_punct(tok) for tok in tokens]

    map_eligible = [i for i, (_, core, _) in enumerate(parsed) if _tr_lower(core) in CASUAL_MAP]
    if map_eligible:
        chosen = _select_indices(map_eligible, len(map_eligible), ratio, gen)
        for i in chosen:
            lead, core, trail = parsed[i]
            replacement = _match_case(core, CASUAL_MAP[_tr_lower(core)])
            parts[token_indices[i]] = f"{lead}{replacement}{trail}"
        return "".join(parts)

    # Fallback when no dictionary abbreviation matches.
    long_eligible = [
        i for i, (_, core, _) in enumerate(parsed)
        if len(core) >= 4 and any(ch.isalpha() for ch in core)
    ]
    if not long_eligible:
        return text

    chosen = long_eligible if ratio >= 1.0 else _select_indices(long_eligible, len(tokens), ratio, gen)

    for i in chosen:
        lead, core, trail = parsed[i]
        parts[token_indices[i]] = f"{lead}{_casual_fallback(core, gen)}{trail}"
    return "".join(parts)
    parsed = [_split_word_punct(tok) for tok in tokens]

    map_eligible = [i for i, (_, core, _) in enumerate(parsed) if _tr_lower(core) in CASUAL_MAP]
    if map_eligible:
        chosen = _select_indices(map_eligible, len(map_eligible), ratio, gen)
        for i in chosen:
            lead, core, trail = parsed[i]
            replacement = _match_case(core, CASUAL_MAP[_tr_lower(core)])
            tokens[i] = f"{lead}{replacement}{trail}"
        return " ".join(tokens)

    # Fallback when no dictionary abbreviation matches.
    long_eligible = [
        i for i, (_, core, _) in enumerate(parsed)
        if len(core) >= 4 and any(ch.isalpha() for ch in core)
    ]
    if not long_eligible:
        return text

    chosen = long_eligible if ratio >= 1.0 else _select_indices(long_eligible, len(long_eligible), ratio, gen)

    for i in chosen:
        lead, core, trail = parsed[i]
        tokens[i] = f"{lead}{_casual_fallback(core, gen)}{trail}"
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# New fine-grained noise functions
# ---------------------------------------------------------------------------

def add_keyboard_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Replace characters with neighboring keys on a Turkish Q keyboard."""
    gen = _get_rng(seed, rng)
    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: len(w) >= 2 and any(_tr_lower(ch) in KEYBOARD_NEIGHBORS for ch in w),
        transform=_keyboard_substitute,
    )


def add_deletion_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Delete a single character from selected words."""
    gen = _get_rng(seed, rng)
    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: len(w) >= 2 and any(ch.isalpha() for ch in w),
        transform=_delete_char,
    )


def add_duplication_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Duplicate a single alphabetic character inside selected words."""
    gen = _get_rng(seed, rng)
    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: len(w) >= 2 and any(ch.isalpha() for ch in w),
        transform=_duplicate_char,
    )


def add_transposition_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Swap two adjacent characters inside selected words."""
    gen = _get_rng(seed, rng)
    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: len(w) >= 2 and len(set(w)) >= 2,
        transform=_transpose_chars,
    )


def add_punctuation_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Randomly remove, replace, or duplicate punctuation marks (or append one)."""
    _validate_ratio(ratio)
    if not text or not text.strip() or ratio == 0.0:
        return text

    gen = _get_rng(seed, rng)
    spans = list(_PUNCT_SPAN_RE.finditer(text))

    if spans:
        chosen = set(_select_indices(list(range(len(spans))), len(spans), ratio, gen))
        out: list[str] = []
        cursor = 0
        for idx, match in enumerate(spans):
            start, end = match.span()
            out.append(text[cursor:start])
            span_text = match.group(0)
            if idx not in chosen:
                out.append(span_text)
            else:
                op = gen.choice(["drop", "replace", "repeat"])
                if op == "drop":
                    pass
                elif op == "replace":
                    alts = [p for p in PUNCT_CHARS if p != span_text[-1]]
                    out.append(gen.choice(alts))
                else:
                    out.append(span_text + span_text[-1])
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    # No existing punctuation: add punctuation after selected words.
    parts, token_indices = _split_tokens_and_ws(text)
    tokens = [parts[i] for i in token_indices]
    chosen_words = set(_select_indices(list(range(len(tokens))), len(tokens), ratio, gen))
    if not chosen_words:
        return text

    for i in chosen_words:
        if i == len(tokens) - 1:
            parts[token_indices[i]] = tokens[i] + gen.choice(list(_SENTENCE_END_PUNCT))
        else:
            parts[token_indices[i]] = tokens[i] + ","
    return "".join(parts)
    chosen_words = set(_select_indices(list(range(len(tokens))), len(tokens), ratio, gen))
    if not chosen_words:
        return text

    for i in chosen_words:
        if i == len(tokens) - 1:
            tokens[i] = tokens[i] + gen.choice(list(_SENTENCE_END_PUNCT))
        else:
            tokens[i] = tokens[i] + gen.choice([",", ";", "."])
    return " ".join(tokens)


def add_case_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Perturb letter casing using Turkish-aware rules (i/İ and ı/I safe)."""
    _validate_ratio(ratio)
    if not text or not text.strip() or ratio == 0.0:
        return text

    gen = _get_rng(seed, rng)

    def _corrupt_case(word: str, r: random.Random) -> str:
        mode = r.choice(["upper", "lower", "toggle"])
        if mode == "upper":
            return _tr_upper(word)
        if mode == "lower":
            return _tr_lower(word)
        chars = list(word)
        idx = r.randrange(len(chars))
        ch = chars[idx]
        chars[idx] = _tr_lower(ch) if ch.isupper() else _tr_upper(ch)
        return "".join(chars)

    return _apply_to_words(
        text,
        ratio,
        gen,
        is_eligible=lambda w: any(ch.isalpha() for ch in w),
        transform=_corrupt_case,
    )


def add_turkish_char_noise(
    text: str,
    ratio: float = 0.20,
    seed: Optional[int] = 42,
    rng: Optional[random.Random] = None,
) -> str:
    """Swap Turkish diacritic characters bidirectionally (ç<->c, ğ<->g, ı<->i, etc.)."""
    _validate_ratio(ratio)
    if not text or ratio == 0.0:
        return text

    gen = _get_rng(seed, rng)
    eligible = [i for i, ch in enumerate(text) if ch in TR_CHAR_SWAPS]
    return _apply_to_char_indices(text, ratio, gen, eligible, lambda ch: TR_CHAR_SWAPS[ch])


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_parquet("data/raw/massive_tr_test.parquet")
    samples = df["utt"].sample(3, random_state=7).tolist()

    for i, s in enumerate(samples):
        seed = 42 + i
        print(f"Temiz       : {s}")
        print(f"ASCII       : {add_ascii_noise(s)}")
        print(f"Typo        : {add_typo_noise(s, ratio=0.20, seed=seed)}")
        print(f"Spacing     : {add_spacing_noise(s, ratio=0.20, seed=seed)}")
        print(f"Casual      : {add_casual_noise(s, ratio=0.50, seed=seed)}")
        print(f"Keyboard    : {add_keyboard_noise(s, ratio=0.20, seed=seed)}")
        print(f"Deletion    : {add_deletion_noise(s, ratio=0.20, seed=seed)}")
        print(f"Duplication : {add_duplication_noise(s, ratio=0.20, seed=seed)}")
        print(f"Transpose   : {add_transposition_noise(s, ratio=0.20, seed=seed)}")
        print(f"Punctuation : {add_punctuation_noise(s, ratio=0.20, seed=seed)}")
        print(f"Case        : {add_case_noise(s, ratio=0.20, seed=seed)}")
        print(f"TR Char     : {add_turkish_char_noise(s, ratio=0.20, seed=seed)}\n")