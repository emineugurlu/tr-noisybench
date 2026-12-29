import json
from pathlib import Path
from urllib.request import urlopen, urlretrieve

API_URL = "https://datasets-server.huggingface.co/parquet?dataset=AmazonScience/massive&config=tr-TR"
OUT_PATH = Path("data/raw/massive_tr_test.parquet")


def main():
    if OUT_PATH.exists():
        print(f"Already exists: {OUT_PATH}")
        return

    with urlopen(API_URL, timeout=30) as resp:
        data = json.load(resp)

    matches = [
        f["url"]
        for f in data.get("parquet_files", [])
        if f.get("config") == "tr-TR" and f.get("split") == "test"
    ]
    if not matches:
        raise SystemExit("Could not find the tr-TR test parquet file in Hugging Face response.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(matches[0], OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()