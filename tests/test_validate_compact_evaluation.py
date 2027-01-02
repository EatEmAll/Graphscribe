from __future__ import annotations

from scripts.validate_compact_evaluation import compare_evaluations


def _report(score: int, *, unsupported: int = 0) -> dict:
    rows = []
    for question_id, category in (("F1", "factual"), ("G1", "entity_bridge")):
        answers = {"hybrid": {"answer": "supported [S1]", "citations": [{"id": "S1"}]}}
        rows.append(
            {
                "question_id": question_id,
                "question": f"Question {question_id}",
                "category": category,
                "reserve": False,
                "answers": answers,
                "citation_validity": {"hybrid": 1.0},
                "judgments": {
                    mode: {"total_score": score, "unsupported_claim_count": unsupported}
                    for mode in answers
                },
            }
        )
    return {"questions": rows}


def test_compact_evaluation_passes_all_gates() -> None:
    result = compare_evaluations(_report(20), _report(19))

    assert result["quality_ratio"] == 0.95
    assert result["passed"] is True


def test_compact_evaluation_fails_the_quality_gate() -> None:
    result = compare_evaluations(_report(20), _report(18))

    assert result["gates"]["quality"] is False
    assert result["passed"] is False


def test_an_older_report_is_compared_on_its_hybrid_judgments_only() -> None:
    baseline = _report(20, unsupported=2)
    for row in baseline["questions"]:
        row["judgments"]["graph_hybrid"] = {"total_score": 5, "unsupported_claim_count": 2}

    result = compare_evaluations(baseline, _report(20, unsupported=4))

    assert result["quality_ratio"] == 1.0
    assert result["gates"]["unsupported_claims"] is False
