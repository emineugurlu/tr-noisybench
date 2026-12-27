"""Run TR-NoisyBench evaluation on Groq or Gemini (free-tier friendly, resumable)."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
import random
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

DATA_PATH = Path("data/processed/noisy_v1.jsonl")
RESULTS_DIR = Path("results")

PROVIDERS = {
    "groq": {
        "env_key": "GROQ_API_KEY",
        "url": "https://api.groq.com/openai/v1/chat/completions",
    },
    "gemini": {
        "env_key": "GEMINI_API_KEY",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    },
}

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_system_prompt(intents: list[str], slot_names: list[str]) -> str:
    """Create a deterministic Turkish prompt matching TR-NoisyBench V1 slot rules."""
    intent_list = ", ".join(intents)
    slot_list = ", ".join(slot_names)
    return (
        "Sen bir Türkçe niyet sınıflandırma ve bilgi çıkarma (slot extraction) asistanısın.\n"
        "Verilen Türkçe cümleyi analiz et ve YALNIZCA geçerli bir JSON nesnesi döndür.\n"
        "Açıklama, selamlama veya markdown kod bloğu (```) yazma.\n\n"
        "JSON formatı:\n"
        '{"intent": "<niyet_adi>", "slots": {"<slot_adi>": ["<deger>"]}}\n\n'
        "Kurallar:\n"
        f"- intent yalnızca şu listeden biri olmalı: {intent_list}\n"
        f"- slots anahtarları yalnızca şu listeden biri olmalı: {slot_list}\n"
        "- Çıkarılacak bilgi yoksa slots değeri {} olsun.\n"
        "- Slot değerlerini çıkarırken:\n"
        "  1) Türkçe karakter hatalarını düzelt (ör. yarin -> yarın).\n"
        "  2) Yazım hatalarını düzelt (ör. bşte -> beşte).\n"
        "  3) Bozulmuş kelime boşluklarını düzelt (ör. saatbeşte -> saat beşte).\n"
        "  4) Tarihleri ve saatleri başka formata (ISO, 05:00 vb.) dönüştürme.\n"
        "  5) Yazıyla verilen sayıları rakama çevirme (ör. beş -> beş).\n"
        "  6) Türkçe ekleri atma.\n"
        "  7) Slotun anlamını değiştirme."
    )


def parse_model_json(raw_text: str) -> tuple[bool, str | None, dict[str, list[str]]]:
    """Safely parse the model's raw response into (parsed_ok, pred_intent, pred_slots)."""
    if not raw_text:
        return False, None, {}
    match = JSON_BLOCK_RE.search(raw_text.strip())
    if not match:
        return False, None, {}
    try:
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            return False, None, {}
        intent = data.get("intent")
        slots = data.get("slots", {})
        if not isinstance(intent, str) or not isinstance(slots, dict):
            return False, None, {}
        clean_slots: dict[str, list[str]] = {}
        for k, v in slots.items():
            if isinstance(v, list):
                clean_slots[str(k)] = [str(item) for item in v]
            elif v is not None:
                clean_slots[str(k)] = [str(v)]
        return True, intent.strip(), clean_slots
    except json.JSONDecodeError:
        return False, None, {}


def call_model(
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    max_retries: int = 3,
) -> dict:
    """Call an OpenAI-compatible chat completion endpoint with simple 429 retry."""
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Mozilla/5.0",
    }

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < max_retries - 1:
                retry_after = e.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_s = float(retry_after) + 1.0
                    except ValueError:
                        wait_s = 10 * (attempt + 1)
                else:
                    wait_s = 10 * (attempt + 1)
                print(f"  [429 limit] {wait_s:.1f} sn beklenip tekrar denenecek...")
                time.sleep(wait_s)
                continue
                if wait_s > 60:
                    raise RuntimeError(
                        f"HTTP 429: Gunluk/uzun limit ({wait_s:.0f} sn bekleme istendi)."
                    )
                print(f"  [429 limit] {wait_s:.1f} sn beklenip tekrar denenecek...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body[:300]}") from e
    raise RuntimeError("Maksimum tekrar sayisina ulasildi.")


def load_done_keys(out_path: Path) -> set[tuple[int, str]]:
    """Read already-saved (id, variant) pairs so runs can resume cleanly."""
    if not out_path.exists():
        return set()
    done: set[tuple[int, str]] = set()
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add((int(rec["id"]), str(rec["variant"])))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="TR-NoisyBench LLM evaluator")
    parser.add_argument("--provider", choices=list(PROVIDERS.keys()), required=True)
    parser.add_argument("--model", required=True, help="Exact model ID on provider")
    parser.add_argument("--limit", type=int, default=0, help="0 = all rows, else pilot limit")
    parser.add_argument("--delay", type=float, default=2.2, help="Seconds between API calls")
    args = parser.parse_args()

    load_dotenv()
    cfg = PROVIDERS[args.provider]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise SystemExit(f".env icinde {cfg['env_key']} bulunamadi!")

    rows = [
        json.loads(line)
        for line in DATA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    intents = sorted({r["intent"] for r in rows})
    slot_names = sorted({k for r in rows for k in r.get("slots", {}).keys()})
    system_prompt = build_system_prompt(intents, slot_names)

    if args.limit > 0:
        if args.limit % 5 != 0:
            raise SystemExit(
                f"--limit 5'in katı olmalı (ör. 5, 10, 20). Girilen: {args.limit}"
            )
        all_ids = sorted({int(r["id"]) for r in rows})
        random.Random(42).shuffle(all_ids)
        n_groups = args.limit // 5
        chosen_ids = set(all_ids[:n_groups])
        rows = [r for r in rows if int(r["id"]) in chosen_ids]

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.provider}_{safe_model}.jsonl"
    done = load_done_keys(out_path)

    print(f"Provider : {args.provider}")
    print(f"Model    : {args.model}")
    print(f"Hedef    : {len(rows)} satir (zaten bitmis: {len(done)})")
    print(f"Cikti    : {out_path}\n")

    processed = 0
    with out_path.open("a", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            key = (int(row["id"]), str(row["variant"]))
            if key in done:
                continue

            try:
                resp = call_model(
                    url=cfg["url"],
                    api_key=api_key,
                    model=args.model,
                    system_prompt=system_prompt,
                    user_text=row["text"],
                )
                raw_output = resp["choices"][0]["message"]["content"]
                usage = resp.get("usage", {})
                parsed_ok, pred_intent, pred_slots = parse_model_json(raw_output)
                err = None
            except Exception as e:
                raw_output = ""
                usage = {}
                parsed_ok, pred_intent, pred_slots = False, None, {}
                err = str(e)

            record = {
                "id": row["id"],
                "variant": row["variant"],
                "changed": row["changed"],
                "gold_intent": row["intent"],
                "gold_slots": row["slots"],
                "text": row["text"],
                "provider": args.provider,
                "model": args.model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "parsed_ok": parsed_ok,
                "pred_intent": pred_intent,
                "pred_slots": pred_slots,
                "raw_output": raw_output,
                "error": err,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            processed += 1

            status = "OK" if (err is None and parsed_ok) else ("BAD_JSON" if err is None else "ERR")
            print(f"[{idx}/{len(rows)}] {row['variant']:<7} | {status:<8} | gold={row['intent']} -> pred={pred_intent}")

            if err is not None:
                print(f"  Hata: {err}")
                if "HTTP 429" in err:
                    print("  Gunluk/dakikalik limit doldu; simdilik durduruluyor. Daha sonra tekrar calistirinca kaldigi yerden devam eder.")
                    break

            time.sleep(args.delay)

    print(f"\nBu calismada islenen satir: {processed}")


if __name__ == "__main__":
    main()