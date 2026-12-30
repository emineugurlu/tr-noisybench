# Adding a model

If you want to run TR-NoisyBench V1 on another model and share the results:

1. Use the existing `data/processed/noisy_v1.jsonl` (don't regenerate or edit the prompt).
2. Add your provider's OpenAI-compatible endpoint in `src/run_eval.py` if it isn't already there, and put your API key in `.env`.
3. Run the full 1,500-row eval:
   ```bash
   python -m src.run_eval --provider <provider> --model <model_name> --limit 0

4. Run python -m pytest to make sure nothing broke.

5. Open a PR with your output file (`results/<provider>_<model>.jsonl`) and a short note about any errors or rate-limit quirks you hit.

6. Please keep temperature=0 and don't commit .env or API keys.