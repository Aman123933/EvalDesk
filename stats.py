"""Statistics, inter-annotator agreement, and JSONL export helpers."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from typing import Any

TOO_FAST_THRESHOLD_SECONDS = 3.0


def compute_stats(
    tasks: list[dict[str, Any]],
    votes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate win rates, per-annotator metrics, and pairwise agreement."""
    tasks_by_id = {task["id"]: task for task in tasks}

    a_wins = 0
    b_wins = 0
    ties = 0

    votes_by_annotator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    annotator_task_prefs: dict[str, dict[int, str]] = defaultdict(dict)

    for vote in votes:
        pref = vote["preference"]
        task = tasks_by_id.get(vote["task_id"])
        is_gold = bool(task and task["is_gold"] == 1)

        annotator = vote["annotator"]
        votes_by_annotator[annotator].append(vote)

        if not is_gold:
            if pref == "A":
                a_wins += 1
            elif pref == "B":
                b_wins += 1
            elif pref == "tie":
                ties += 1
            annotator_task_prefs[annotator][vote["task_id"]] = pref

    total_votes = len(votes)
    non_gold_votes = a_wins + b_wins + ties
    decisive_votes = a_wins + b_wins
    a_win_rate_pct = round((a_wins / decisive_votes) * 100, 1) if decisive_votes else 0.0
    b_win_rate_pct = round((b_wins / decisive_votes) * 100, 1) if decisive_votes else 0.0
    tie_rate_pct = round((ties / non_gold_votes) * 100, 1) if non_gold_votes else 0.0

    annotator_stats: list[dict[str, Any]] = []
    for annotator in sorted(votes_by_annotator.keys()):
        ann_votes = votes_by_annotator[annotator]
        count = len(ann_votes)
        total_seconds = sum(float(v["seconds_spent"]) for v in ann_votes)
        avg_seconds = round(total_seconds / count, 2) if count else 0.0

        gold_total = 0
        gold_correct = 0
        for v in ann_votes:
            task = tasks_by_id.get(v["task_id"])
            if task and task["is_gold"] == 1:
                gold_total += 1
                if v["preference"] == task["gold_answer"]:
                    gold_correct += 1

        gold_accuracy_pct = (
            round((gold_correct / gold_total) * 100, 1) if gold_total > 0 else None
        )

        annotator_stats.append(
            {
                "annotator": annotator,
                "votes_count": count,
                "gold_total": gold_total,
                "gold_correct": gold_correct,
                "gold_accuracy_pct": gold_accuracy_pct,
                "avg_seconds": avg_seconds,
                "too_fast": count > 0 and avg_seconds < TOO_FAST_THRESHOLD_SECONDS,
            }
        )

    pairwise_agreement: list[dict[str, Any]] = []
    for ann_a, ann_b in combinations(sorted(annotator_task_prefs.keys()), 2):
        prefs_a = annotator_task_prefs[ann_a]
        prefs_b = annotator_task_prefs[ann_b]
        shared_ids = sorted(set(prefs_a.keys()) & set(prefs_b.keys()))
        if not shared_ids:
            continue

        agreements = sum(1 for tid in shared_ids if prefs_a[tid] == prefs_b[tid])
        agreement_pct = round((agreements / len(shared_ids)) * 100, 1)
        pairwise_agreement.append(
            {
                "annotator_a": ann_a,
                "annotator_b": ann_b,
                "shared_tasks": len(shared_ids),
                "agreements": agreements,
                "agreement_pct": agreement_pct,
            }
        )

    return {
        "overall": {
            "total_tasks": len(tasks),
            "gold_tasks": sum(1 for t in tasks if t["is_gold"] == 1),
            "total_votes": total_votes,
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "a_win_rate_pct": a_win_rate_pct,
            "b_win_rate_pct": b_win_rate_pct,
            "tie_rate_pct": tie_rate_pct,
        },
        "annotators": annotator_stats,
        "pairwise_agreement": pairwise_agreement,
    }


def _majority_preference(counts: dict[str, int]) -> str | None:
    """Return 'A', 'B', 'tie', or None when there are no votes."""
    total = counts["A"] + counts["B"] + counts["tie"]
    if total == 0:
        return None
    if counts["A"] > counts["B"] and counts["A"] > counts["tie"]:
        return "A"
    if counts["B"] > counts["A"] and counts["B"] > counts["tie"]:
        return "B"
    return "tie"


def build_export_lines(
    tasks: list[dict[str, Any]],
    votes: list[dict[str, Any]],
) -> list[str]:
    """Build JSONL lines for non-gold tasks with prompt, answers, counts, and majority."""
    counts_by_task: dict[int, dict[str, int]] = defaultdict(
        lambda: {"A": 0, "B": 0, "tie": 0}
    )
    for vote in votes:
        pref = vote["preference"]
        if pref in ("A", "B", "tie"):
            counts_by_task[vote["task_id"]][pref] += 1

    lines: list[str] = []
    for task in tasks:
        if task["is_gold"] == 1:
            continue

        task_counts = counts_by_task[task["id"]]
        total = task_counts["A"] + task_counts["B"] + task_counts["tie"]
        record = {
            "task_id": task["id"],
            "prompt": task["prompt"],
            "answer_a": task["answer_a"],
            "answer_b": task["answer_b"],
            "vote_counts": {
                "A": task_counts["A"],
                "B": task_counts["B"],
                "tie": task_counts["tie"],
                "total": total,
            },
            "majority_preference": _majority_preference(task_counts),
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    return lines
