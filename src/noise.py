TR_TO_ASCII = str.maketrans({
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
})


def add_ascii_noise(text: str) -> str:
    """Türkçe özel karakterleri İngilizce (ASCII) karşılıklarına çevirir."""
    return text.translate(TR_TO_ASCII)


if __name__ == "__main__":
    samples = [
        "bu hafta beni sabah beşte uyandır",
        "İstanbul'da ışıkları kapat",
        "Çiğdem öğretmene şemsiye götür",
    ]
    for s in samples:
        print(f"Temiz : {s}")
        print(f"Bozuk : {add_ascii_noise(s)}\n")