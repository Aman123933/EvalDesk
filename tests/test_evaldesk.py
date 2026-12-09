"""Offline pytest suite for EvalDesk Lite (runs in MOCK mode with temp SQLite DB)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db import get_all_tasks, init_db, insert_task  # noqa: E402
from generator import _call_gemini_with_retry, generate_answer_pair  # noqa: E402
import main as main_module  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a FastAPI TestClient backed by an isolated temp SQLite database in MOCK mode."""
    db_file = tmp_path / "test_evaldesk.db"
    monkeypatch.setenv("EVALDESK_DB_PATH", str(db_file))
    monkeypatch.setenv("MOCK", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    init_db(str(db_file))
    with TestClient(app) as test_client:
        yield test_client


def _upload_sample_csv(client: TestClient, csv_text: str) -> dict:
    """Helper to POST an in-memory CSV file to /upload."""
    response = client.post(
        "/upload",
        files={"file": ("tasks.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_mock_mode_works_and_is_deterministic(client: TestClient) -> None:
    """Uploading prompts in MOCK=1 mode creates deterministic fake A/B answers offline."""
    csv_text = "prompt,is_gold,gold_answer\nWhat is HTTP?,0,\n"
    payload = _upload_sample_csv(client, csv_text)
    assert payload["created_count"] == 1
    assert payload["mock_mode"] is True

    first_pair = generate_answer_pair("What is HTTP?")
    second_pair = generate_answer_pair("What is HTTP?")
    assert first_pair == second_pair
    assert first_pair[0] != first_pair[1]


def test_upload_rejects_invalid_csv_and_missing_gold_answer(client: TestClient) -> None:
    """CSV missing required columns or gold rows lacking A/B must fail with 400."""
    bad_header = client.post(
        "/upload",
        files={"file": ("bad.csv", b"question,gold\nHi,0\n", "text/csv")},
    )
    assert bad_header.status_code == 400

    missing_gold_answer = client.post(
        "/upload",
        files={"file": ("bad_gold.csv", b"prompt,is_gold,gold_answer\nTest?,1,\n", "text/csv")},
    )
    assert missing_gold_answer.status_code == 400


def test_next_never_leaks_gold_fields(client: TestClient) -> None:
    """GET /next must omit is_gold and gold_answer even for gold tasks."""
    _upload_sample_csv(
        client,
        "prompt,is_gold,gold_answer\nGold question?,1,A\n",
    )
    response = client.get("/next?annotator=alice")
    assert response.status_code == 200
    data = response.json()
    assert "is_gold" not in data
    assert "gold_answer" not in data
    assert data["prompt"] == "Gold question?"


def test_next_skips_voted_tasks_and_returns_404_when_done(client: TestClient) -> None:
    """Annotators only see unvoted tasks and receive 404 once all tasks are rated."""
    _upload_sample_csv(
        client,
        "prompt,is_gold,gold_answer\nPrompt 1,0,\nPrompt 2,0,\n",
    )
    first = client.get("/next?annotator=alice").json()
    assert first["prompt"] == "Prompt 1"

    vote_resp = client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": first["task_id"],
            "preference": "A",
            "rubric_score": 4,
            "seconds_spent": 5.2,
        },
    )
    assert vote_resp.status_code == 201

    second = client.get("/next?annotator=alice").json()
    assert second["prompt"] == "Prompt 2"

    # Bob has not voted on Prompt 1 yet, so he should still receive it.
    bob_first = client.get("/next?annotator=bob").json()
    assert bob_first["prompt"] == "Prompt 1"

    # Alice votes on Prompt 2 and then has no tasks left.
    client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": second["task_id"],
            "preference": "B",
            "rubric_score": 5,
            "seconds_spent": 4.0,
        },
    )
    done = client.get("/next?annotator=alice")
    assert done.status_code == 404


def test_invalid_vote_rejected(client: TestClient) -> None:
    """Invalid preference, rubric score, seconds_spent, blank annotator, or unknown task fails."""
    task_id = insert_task("Sample prompt", "Ans A", "Ans B")

    bad_pref = client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": task_id,
            "preference": "C",
            "rubric_score": 3,
            "seconds_spent": 5.0,
        },
    )
    assert bad_pref.status_code == 422

    bad_score = client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": task_id,
            "preference": "A",
            "rubric_score": 6,
            "seconds_spent": 5.0,
        },
    )
    assert bad_score.status_code == 422

    bad_time = client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": task_id,
            "preference": "A",
            "rubric_score": 4,
            "seconds_spent": -1.0,
        },
    )
    assert bad_time.status_code == 422

    blank_annotator = client.post(
        "/vote",
        json={
            "annotator": "   ",
            "task_id": task_id,
            "preference": "A",
            "rubric_score": 4,
            "seconds_spent": 4.0,
        },
    )
    assert blank_annotator.status_code == 422

    missing_task = client.post(
        "/vote",
        json={
            "annotator": "alice",
            "task_id": 9999,
            "preference": "A",
            "rubric_score": 4,
            "seconds_spent": 4.0,
        },
    )
    assert missing_task.status_code == 404


def test_duplicate_vote_rejected(client: TestClient) -> None:
    """Submitting a second vote from the same annotator on the same task returns 409."""
    task_id = insert_task("Duplicate test", "Ans A", "Ans B")
    vote_body = {
        "annotator": "alice",
        "task_id": task_id,
        "preference": "A",
        "rubric_score": 5,
        "seconds_spent": 6.0,
    }
    first = client.post("/vote", json=vote_body)
    assert first.status_code == 201

    duplicate = client.post("/vote", json=vote_body)
    assert duplicate.status_code == 409


def test_stats_win_rate_and_gold_accuracy_on_known_data(client: TestClient) -> None:
    """GET /stats computes exact A vs B win rates and per-annotator gold accuracy."""
    g1 = insert_task("Gold 1", "A1", "B1", is_gold=1, gold_answer="A")
    g2 = insert_task("Gold 2", "A2", "B2", is_gold=1, gold_answer="B")
    reg = insert_task("Regular 1", "A3", "B3", is_gold=0, gold_answer=None)

    # Alice: 2/2 gold correct; non-gold vote: A
    client.post("/vote", json={"annotator": "alice", "task_id": g1, "preference": "A", "rubric_score": 5, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "alice", "task_id": g2, "preference": "B", "rubric_score": 4, "seconds_spent": 5.0})
    client.post("/vote", json={"annotator": "alice", "task_id": reg, "preference": "A", "rubric_score": 4, "seconds_spent": 6.0})

    # Bob: 1/2 gold correct; non-gold vote: tie
    client.post("/vote", json={"annotator": "bob", "task_id": g1, "preference": "B", "rubric_score": 3, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": g2, "preference": "B", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": reg, "preference": "tie", "rubric_score": 3, "seconds_spent": 4.0})

    stats = client.get("/stats").json()
    overall = stats["overall"]
    assert overall["total_votes"] == 6
    assert overall["a_wins"] == 1
    assert overall["b_wins"] == 0
    assert overall["ties"] == 1
    assert overall["a_win_rate_pct"] == 100.0
    assert overall["b_win_rate_pct"] == 0.0
    assert overall["tie_rate_pct"] == 50.0

    by_ann = {a["annotator"]: a for a in stats["annotators"]}
    assert by_ann["alice"]["votes_count"] == 3
    assert by_ann["alice"]["gold_accuracy_pct"] == 100.0
    assert by_ann["bob"]["votes_count"] == 3
    assert by_ann["bob"]["gold_accuracy_pct"] == 50.0


def test_stats_too_fast_flag(client: TestClient) -> None:
    """Annotators averaging strictly under 3.0 seconds per vote get too_fast=True."""
    t1 = insert_task("Q1", "A1", "B1")
    t2 = insert_task("Q2", "A2", "B2")

    # Speedster: avg = (1.5 + 2.5) / 2 = 2.0s -> too_fast=True
    client.post("/vote", json={"annotator": "speedster", "task_id": t1, "preference": "A", "rubric_score": 3, "seconds_spent": 1.5})
    client.post("/vote", json={"annotator": "speedster", "task_id": t2, "preference": "B", "rubric_score": 3, "seconds_spent": 2.5})

    # Careful: avg = (3.0 + 5.0) / 2 = 4.0s -> too_fast=False
    client.post("/vote", json={"annotator": "careful", "task_id": t1, "preference": "A", "rubric_score": 4, "seconds_spent": 3.0})
    client.post("/vote", json={"annotator": "careful", "task_id": t2, "preference": "A", "rubric_score": 4, "seconds_spent": 5.0})

    stats = client.get("/stats").json()
    by_ann = {a["annotator"]: a for a in stats["annotators"]}
    assert by_ann["speedster"]["avg_seconds"] == 2.0
    assert by_ann["speedster"]["too_fast"] is True
    assert by_ann["careful"]["avg_seconds"] == 4.0
    assert by_ann["careful"]["too_fast"] is False


def test_stats_agreement_calculation_on_known_data(client: TestClient) -> None:
    """Pairwise agreement measures percent agreement only across shared non-gold tasks."""
    g1 = insert_task("Shared gold", "GA", "GB", is_gold=1, gold_answer="A")
    t1 = insert_task("Shared 1", "A1", "B1")
    t2 = insert_task("Shared 2", "A2", "B2")
    t3 = insert_task("Shared 3", "A3", "B3")
    t4 = insert_task("Alice only", "A4", "B4")

    # Both agree on g1, but gold tasks must be excluded from pairwise agreement
    client.post("/vote", json={"annotator": "alice", "task_id": g1, "preference": "A", "rubric_score": 5, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": g1, "preference": "A", "rubric_score": 5, "seconds_spent": 4.0})

    # Alice & Bob share non-gold t1, t2, t3: agree on t1 (A) and t3 (tie), disagree on t2 -> 2/3 = 66.7%
    client.post("/vote", json={"annotator": "alice", "task_id": t1, "preference": "A", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "alice", "task_id": t2, "preference": "A", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "alice", "task_id": t3, "preference": "tie", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "alice", "task_id": t4, "preference": "B", "rubric_score": 4, "seconds_spent": 4.0})

    client.post("/vote", json={"annotator": "bob", "task_id": t1, "preference": "A", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": t2, "preference": "B", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": t3, "preference": "tie", "rubric_score": 4, "seconds_spent": 4.0})

    stats = client.get("/stats").json()
    assert len(stats["pairwise_agreement"]) == 1
    pair = stats["pairwise_agreement"][0]
    assert pair["annotator_a"] == "alice"
    assert pair["annotator_b"] == "bob"
    assert pair["shared_tasks"] == 3
    assert pair["agreements"] == 2
    assert pair["agreement_pct"] == 66.7


def test_export_jsonl_format_and_excludes_gold(client: TestClient) -> None:
    """GET /export returns valid JSONL for non-gold tasks with counts and majority preference."""
    gold_id = insert_task("Hidden gold", "GA", "GB", is_gold=1, gold_answer="A")
    t1 = insert_task("Explain SQL", "Short SQL", "Long SQL", is_gold=0)
    t2 = insert_task("Explain DNS", "Short DNS", "Long DNS", is_gold=0)

    # Gold vote should not show up in export
    client.post("/vote", json={"annotator": "alice", "task_id": gold_id, "preference": "A", "rubric_score": 5, "seconds_spent": 4.0})

    # t1 has 2 B votes, 1 A vote -> majority B
    client.post("/vote", json={"annotator": "alice", "task_id": t1, "preference": "B", "rubric_score": 5, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": t1, "preference": "B", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "carol", "task_id": t1, "preference": "A", "rubric_score": 4, "seconds_spent": 4.0})

    # t2 has 1 A, 1 B -> majority "tie"
    client.post("/vote", json={"annotator": "alice", "task_id": t2, "preference": "A", "rubric_score": 4, "seconds_spent": 4.0})
    client.post("/vote", json={"annotator": "bob", "task_id": t2, "preference": "B", "rubric_score": 4, "seconds_spent": 4.0})

    resp = client.get("/export")
    assert resp.status_code == 200
    lines = [line for line in resp.text.splitlines() if line.strip()]
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    assert all(r["task_id"] != gold_id for r in records)

    assert records[0]["prompt"] == "Explain SQL"
    assert records[0]["vote_counts"] == {"A": 1, "B": 2, "tie": 0, "total": 3}
    assert records[0]["majority_preference"] == "B"

    assert records[1]["prompt"] == "Explain DNS"
    assert records[1]["majority_preference"] == "tie"


def test_html_pages_served(client: TestClient) -> None:
    """GET / and GET /stats (with text/html Accept) return the HTML pages."""
    vote_page = client.get("/")
    assert vote_page.status_code == 200
    assert "text/html" in vote_page.headers["content-type"]
    assert "EvalDesk Lite" in vote_page.text

    stats_page = client.get("/stats", headers={"Accept": "text/html"})
    assert stats_page.status_code == 200
    assert "text/html" in stats_page.headers["content-type"]
    assert "Pairwise Agreement" in stats_page.text


def test_gemini_429_retries_once_without_network() -> None:
    """Rate-limit 429 triggers one retry and succeeds if the second call returns text."""
    mock_client = MagicMock()
    rate_limit_error = errors.APIError(429, {"error": {"message": "Rate limit"}})
    ok_response = MagicMock(text="Concise mocked Gemini response.")
    mock_client.models.generate_content.side_effect = [rate_limit_error, ok_response]

    result = _call_gemini_with_retry(
        client=mock_client,
        model="gemini-2.5-flash",
        prompt="What is Python?",
        system_instruction="Be concise.",
        request_delay=0.0,
        retry_delay=0.0,
    )
    assert result == "Concise mocked Gemini response."
    assert mock_client.models.generate_content.call_count == 2


def test_upload_saves_nothing_if_generation_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If answer generation fails on a later row, no tasks from the CSV are saved."""
    calls = 0

    def fake_generate(prompt: str) -> tuple[str, str]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated Gemini outage")
        return ("Ans A", "Ans B")

    monkeypatch.setattr(main_module, "generate_answer_pair", fake_generate)

    csv_text = "prompt,is_gold,gold_answer\nFirst prompt,0,\nSecond prompt,0,\n"
    response = client.post(
        "/upload",
        files={"file": ("tasks.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert response.status_code == 502
    assert get_all_tasks() == []
