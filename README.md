# EvalDesk Lite

EvalDesk Lite is a minimal, easy-to-read human-evaluation tool for comparing pairs of AI-generated answers (**Answer A**: concise vs **Answer B**: detailed). Built with Python, FastAPI, SQLite (`sqlite3`), plain HTML + vanilla JS, and the official Google GenAI SDK (`google-genai`).

## Features

- **CSV Task Upload (`POST /upload`)**: Upload prompts with optional gold checks (`is_gold`, `gold_answer`) and automatically generate Answer A and Answer B using Google AI Studio's free-tier Gemini API—or deterministic offline mock answers (`MOCK=1`).
- **Blind Annotation Queue (`GET /next`)**: Serves the next unvoted task for a given annotator without ever exposing `is_gold` or `gold_answer`.
- **Validated Voting (`POST /vote`)**: Captures preference (`A`, `B`, `tie`), rubric score (`1`–`5`), and time spent (`seconds_spent`), rejecting invalid inputs (`422`) and duplicate votes (`409`).
- **Metrics & Agreement (`GET /stats`)**: Computes overall A vs B win rates, per-annotator vote counts, gold accuracy, average seconds per vote, a `"too fast"` flag (`< 3.0s`), and pairwise percent agreement on shared tasks.
  - Note: A `"tie"` vote on a gold task counts as incorrect toward gold accuracy.
- **JSONL Export (`GET /export`)**: Exports non-gold tasks with prompt, answers, vote counts, and majority preference.

## How to Run Locally

1. **Create and activate a virtual environment (optional but recommended):**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**

   Copy `.env.example` to `.env`:
   - For **offline mock mode** (no API key needed): set `MOCK=1`.
   - For **live Gemini free tier**: get a free key from [Google AI Studio](https://aistudio.google.com/), set `GEMINI_API_KEY=...`, set `GEMINI_MODEL=gemini-2.5-flash` (or another free-tier model), and set `MOCK=0`.

4. **Start the server:**

   ```bash
   uvicorn main:app --reload
   ```

   Open `http://127.0.0.1:8000/` to upload a CSV and vote, and `http://127.0.0.1:8000/stats` to view the stats tables.

5. **Run the offline test suite:**

   ```bash
   pytest -v
   ```

## API List

| Method & Path | Purpose |
| --- | --- |
| `GET /` | Plain HTML/JS voting page with live task timer and CSV uploader. |
| `POST /upload` | Accepts a UTF-8 CSV (`prompt,is_gold,gold_answer`) and generates A/B answers. |
| `GET /next?annotator=NAME` | Returns the next unvoted task for `NAME` (never includes gold fields), or `404` when done. |
| `POST /vote` | Records `{annotator, task_id, preference, rubric_score, seconds_spent}` (`409` on duplicate, `422` on invalid values). |
| `GET /stats` | Returns JSON stats for API clients (`Accept: */*` or `?format=json`), or the HTML table page for browsers (`Accept: text/html`). |
| `GET /api/stats` | Always returns JSON stats (`overall`, `annotators`, `pairwise_agreement`). |
| `GET /export` | Downloads JSONL (`application/x-ndjson`), one non-gold task per line with vote counts and majority preference. |

## Optional Free Deployment (Render Free Web Service)

If you want to share it online at $0 cost:
- Push this folder to GitHub, create a **Render Free Web Service**, set build command `pip install -r requirements.txt`, start command `uvicorn main:app --host 0.0.0.0 --port $PORT`, and add your `GEMINI_API_KEY` / `GEMINI_MODEL` / `MOCK` env vars in Render.
- Note: Render's free tier spins down when idle and resets local files (including `evaldesk.db`) on redeploy or restart.

## Limitations

- **Single user per name**: Annotators are identified only by the plain text name they type; two people typing the same name share one vote history.
- **No login or authentication**: Anyone who can reach the URL can upload CSVs, vote under any name, view `/stats`, and download `/export`.
- **SQLite storage**: Designed for small teams and local evaluation; heavy concurrent writes from many annotators at once can hit SQLite write-lock contention.
