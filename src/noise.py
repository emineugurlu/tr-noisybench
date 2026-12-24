import random

TR_TO_ASCII = str.maketrans({
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
})

# Türkçe Q klavyede sık karıştırılan komşu tuşlar (kısa ve okunur alt küme)
KEYBOARD_NEIGHBORS = {
    "a": "sq", "b": "vn", "c": "xv", "ç": "ö", "d": "sf",
    "e": "wr", "f": "dg", "g": "fh", "ğ": "ü", "h": "gj",
    "ı": "uo", "i": "şo", "j": "hk", "k": "jl", "l": "kş",
    "m": "n",  "n": "bm", "o": "ıp", "ö": "mç", "p": "oğ",
    "r": "et", "s": "ad", "ş": "li", "t": "ry", "u": "yı",
    "ü": "ğp", "v": "cb", "y": "tu", "z": "x",
}


def add_ascii_noise(text: str) -> str:
    """Türkçe özel karakterleri İngilizce (ASCII) karşılıklarına çevirir."""
    return text.translate(TR_TO_ASCII)


def _corrupt_word(word: str, rng: random.Random) -> str:
    """Tek bir kelimeye 3 hata türünden birini (komşu tuş, silme, yer değiştirme) uygular."""
    if len(word) < 3:
        return word

    op = rng.choice(["neighbor", "delete", "swap"])
    idx = rng.randrange(len(word))
    ch = word[idx]

    if op == "neighbor" and ch.lower() in KEYBOARD_NEIGHBORS:
        rep = rng.choice(KEYBOARD_NEIGHBORS[ch.lower()])
        return word[:idx] + (rep.upper() if ch.isupper() else rep) + word[idx + 1:]
    if op == "delete":
        return word[:idx] + word[idx + 1:]
    # swap (yan yana iki harfin yerini değiştir)
    swap_idx = idx if idx < len(word) - 1 else idx - 1
    return (
        word[:swap_idx]
        + word[swap_idx + 1]
        + word[swap_idx]
        + word[swap_idx + 2:]
    )


def add_typo_noise(text: str, ratio: float = 0.20, seed: int = 42) -> str:
    """Kelimelerin yaklaşık %ratio kadarına klavye/yazım hatası ekler."""
    rng = random.Random(seed)
    words = text.split()
    eligible = [i for i, w in enumerate(words) if len(w) >= 3]
    if not eligible:
        return text

    count = max(1, round(len(words) * ratio))
    chosen = rng.sample(eligible, k=min(count, len(eligible)))

    for i in chosen:
        words[i] = _corrupt_word(words[i], rng)

    return " ".join(words)

def add_spacing_noise(text: str, ratio: float = 0.20, seed: int = 42) -> str:
    """Kelimelerin bir kismini bitisik yazar ya da ortadan boler."""
    rng = random.Random(seed)
    words = text.split()
    if len(words) < 2:
        return text

    count = max(1, round(len(words) * ratio))
    for _ in range(count):
        long_enough = [i for i, w in enumerate(words) if len(w) >= 5]
        op = rng.choice(["merge", "split"]) if long_enough else "merge"

        if op == "merge" and len(words) >= 2:
            i = rng.randrange(len(words) - 1)
            words[i] = words[i] + words[i + 1]
            del words[i + 1]
        elif op == "split" and long_enough:
            i = rng.choice(long_enough)
            cut = rng.randrange(2, len(words[i]) - 2)
            words[i] = words[i][:cut] + " " + words[i][cut:]

    return " ".join(words)

CASUAL_MAP = {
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
    "nedir": "ne dir",
    "beni": "bn",
    "bana": "bna",
    "fiyatı": "fyt",
}

VOWELS = set("aeıioöuüAEIİOÖUÜ")


def add_casual_noise(text: str, seed: int = 42) -> str:
    """Günlük mesaj kısaltmaları ekler; eşleşme yoksa tek bir kelimede harf yutar veya uzatır."""
    rng = random.Random(seed)
    words = text.split()
    changed = False

    for i, w in enumerate(words):
        key = w.lower()
        if key in CASUAL_MAP:
            words[i] = CASUAL_MAP[key]
            changed = True

    if not changed:
        long_words = [i for i, w in enumerate(words) if len(w) >= 4]
        if long_words:
            i = rng.choice(long_words)
            word = words[i]
            vowel_idxs = [j for j, ch in enumerate(word) if 0 < j < len(word) - 1 and ch in VOWELS]
            if vowel_idxs and rng.random() < 0.6:
                j = rng.choice(vowel_idxs)
                words[i] = word[:j] + word[j + 1:]
            else:
                words[i] = word + word[-1] * 2

    return " ".join(words)

if __name__ == "__main__":
    import pandas as pd

    df = pd.read_parquet("data/raw/massive_tr_test.parquet")
    samples = df["utt"].sample(5, random_state=7).tolist()

    for i, s in enumerate(samples):
        print(f"Temiz  : {s}")
        print(f"ASCII  : {add_ascii_noise(s)}")
        print(f"Typo   : {add_typo_noise(s, ratio=0.20, seed=42 + i)}")
        print(f"Space  : {add_spacing_noise(s, ratio=0.20, seed=42 + i)}")
        print(f"Casual : {add_casual_noise(s, seed=42 + i)}\n")