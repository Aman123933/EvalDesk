"""FastAPI web application for EvalDesk Lite."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from db import (
    get_all_tasks,
    get_all_votes,
    get_next_task_for_annotator,
    init_db,
    insert_task,
    insert_vote,
)
from generator import generate_answer_pair, is_mock_mode
from stats import build_export_lines, compute_stats

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure SQLite tables exist before serving requests."""
    init_db()
    yield


app = FastAPI(title="EvalDesk Lite", version="1.0.0", lifespan=lifespan)


class VoteRequest(BaseModel):
    """Request body for submitting a single human evaluation vote."""

    annotator: str = Field(..., min_length=1, max_length=100)
    task_id: int = Field(..., ge=1)
    preference: Literal["A", "B", "tie"]
    rubric_score: int = Field(..., ge=1, le=5)
    seconds_spent: float = Field(..., ge=0.0)

    @field_validator("annotator")
    @classmethod
    def validate_annotator_not_blank(cls, value: str) -> str:
        """Strip whitespace and reject blank annotator names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("annotator must not be empty")
        return cleaned


@app.get("/", response_class=FileResponse)
def serve_vote_page() -> FileResponse:
    """Serve the HTML/JS evaluation voting page."""
    return FileResponse(STATIC_DIR / "vote.html")


@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a CSV of prompts, generate A/B answers, and save tasks to SQLite."""
    raw_bytes = await file.read()
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded.",
        ) from exc

    reader = csv.DictReader(io.StringIO(decoded))
    expected_cols = {"prompt", "is_gold", "gold_answer"}
    if not reader.fieldnames or not expected_cols.issubset(set(reader.fieldnames)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV must include columns: prompt, is_gold, gold_answer.",
        )

    parsed_rows: list[tuple[str, int, str | None]] = []
    for row_num, row in enumerate(reader, start=2):
        prompt = (row.get("prompt") or "").strip()
        raw_is_gold = (row.get("is_gold") or "0").strip()
        raw_gold_answer = (row.get("gold_answer") or "").strip().upper()

        if not prompt:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Row {row_num}: 'prompt' cannot be empty.",
            )
        if raw_is_gold not in ("0", "1"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Row {row_num}: 'is_gold' must be 0 or 1.",
            )
        is_gold = int(raw_is_gold)

        if is_gold == 1:
            if raw_gold_answer not in ("A", "B"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Row {row_num}: gold task must have gold_answer 'A' or 'B'.",
                )
            gold_answer: str | None = raw_gold_answer
        else:
            if raw_gold_answer not in ("", "A", "B"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Row {row_num}: gold_answer must be 'A', 'B', or empty.",
                )
            gold_answer = None

        parsed_rows.append((prompt, is_gold, gold_answer))

    if not parsed_rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV contains no data rows.",
        )

    created_ids: list[int] = []
    for prompt, is_gold, gold_answer in parsed_rows:
        try:
            answer_a, answer_b = generate_answer_pair(prompt)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Answer generation failed: {exc}",
            ) from exc

        task_id = insert_task(
            prompt=prompt,
            answer_a=answer_a,
            answer_b=answer_b,
            is_gold=is_gold,
            gold_answer=gold_answer,
        )
        created_ids.append(task_id)

    return {
        "created_count": len(created_ids),
        "task_ids": created_ids,
        "mock_mode": is_mock_mode(),
    }


@app.get("/next")
def get_next_task(annotator: str = Query(..., min_length=1)) -> dict[str, Any]:
    """Return the next unvoted task for an annotator, excluding gold columns."""
    clean_name = annotator.strip()
    if not clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="annotator query parameter must not be empty.",
        )

    task = get_next_task_for_annotator(clean_name)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No remaining tasks for this annotator.",
        )
    return task


@app.post("/vote", status_code=status.HTTP_201_CREATED)
def submit_vote(payload: VoteRequest) -> dict[str, Any]:
    """Validate and record a vote for a task by an annotator."""
    try:
        vote_id = insert_vote(
            annotator=payload.annotator,
            task_id=payload.task_id,
            preference=payload.preference,
            rubric_score=payload.rubric_score,
            seconds_spent=payload.seconds_spent,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return {"vote_id": vote_id, "status": "recorded"}


@app.get("/api/stats")
def get_stats_json() -> dict[str, Any]:
    """Return evaluation summary statistics as JSON."""
    return compute_stats(get_all_tasks(), get_all_votes())


@app.get("/stats")
def get_stats_or_page(request: Request, format: str | None = None) -> Response:
    """Serve the stats HTML table to browsers, or JSON stats to API clients."""
    accept = request.headers.get("accept", "")
    wants_html = "text/html" in accept and format != "json"
    if wants_html:
        return FileResponse(STATIC_DIR / "stats.html")
    return JSONResponse(content=compute_stats(get_all_tasks(), get_all_votes()))


@app.get("/export")
def export_jsonl() -> Response:
    """Export non-gold tasks and aggregated vote summaries as JSONL."""
    lines = build_export_lines(get_all_tasks(), get_all_votes())
    body = "\n".join(lines) + ("\n" if lines else "")
    return Response(content=body, media_type="application/x-ndjson")
