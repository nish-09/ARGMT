"""Tests for separated QA answer, retrieval, and faithfulness metrics."""

from memory_system.evaluation.argmt_metrics import ARGMTEvaluator, retrieval_f1_at_k
from memory_system.evaluation.qa_metrics import (
    aggregate_qa_records,
    answer_token_metrics,
    compute_faithfulness,
    exact_match_score,
    f1_score,
    normalize_answer,
    retrieval_metrics_single,
)


def test_normalize_answer_official_hotpotqa():
    assert normalize_answer("The Eiffel Tower, Paris!") == "eiffel tower paris"
    assert normalize_answer("An apple a day") == "apple day"


def test_answer_yes_no_special_cases():
    assert answer_token_metrics("yes indeed", "yes") == (0.0, 0.0, 0.0)
    assert answer_token_metrics("Yes.", "yes") == (1.0, 1.0, 1.0)
    assert exact_match_score("The Answer", "answer") == 1.0


def test_answer_f1_token_overlap():
    f1, p, r = answer_token_metrics("Barack Obama", "Barack Hussein Obama")
    assert round(p, 4) == 1.0
    assert round(r, 4) == round(2 / 3, 4)
    assert round(f1, 4) == round(2 * 1.0 * (2 / 3) / (1 + 2 / 3), 4)


def test_retrieval_metrics_dedup_and_f1():
    # Duplicate chunks from doc_a should count once in precision@k
    m = retrieval_metrics_single(
        retrieved_ids=["doc_a", "doc_a", "doc_b", "doc_c"],
        gold_ids=["doc_a", "doc_d"],
        k=3,
    )
    # unique[:3] = ["doc_a", "doc_b", "doc_c"] -> 1 hit out of 3 retrieved, 2 gold
    assert round(m["retrieval_precision"], 4) == round(1 / 3, 4)
    assert round(m["retrieval_recall"], 4) == 0.5
    expected_f1 = 2 * (1 / 3) * 0.5 / ((1 / 3) + 0.5)
    assert round(m["retrieval_f1"], 4) == round(expected_f1, 4)
    assert m["support_em"] == 0.0
    assert m["hit"] == 1.0


def test_argmt_evaluator_includes_f1():
    ev = ARGMTEvaluator()
    res = ev.evaluate_retrieval(
        retrieved_ids=[["d1", "d2", "d3"]],
        relevant_ids=[["d2", "d4"]],
        k=3,
    )
    assert res["precision@3"] == round(1 / 3, 4)
    assert res["recall@3"] == 0.5
    assert res["f1@3"] == retrieval_f1_at_k(["d1", "d2", "d3"], ["d2", "d4"], 3)


def test_faithfulness_grounded_vs_hallucinated():
    ctx = "Alice Johnson founded Project Phoenix in 2024 in Berlin."
    grounded = compute_faithfulness(
        answer="Alice Johnson founded Project Phoenix in Berlin in 2024.",
        context_text=ctx,
    )
    assert grounded["faithfulness_score"] >= 0.8
    assert grounded["hallucinated"] == 0.0

    hallucinated = compute_faithfulness(
        answer="Bob Smith launched Project Omega in Tokyo in 1999.",
        context_text=ctx,
    )
    assert hallucinated["faithfulness_score"] < 0.5
    assert hallucinated["hallucinated"] == 1.0

    abstained = compute_faithfulness(answer="I don't know.", context_text=ctx)
    assert abstained["abstained"] == 1.0
    assert abstained["hallucinated"] == 0.0


def test_aggregate_qa_records():
    agg = aggregate_qa_records([{"em": 1.0, "f1": 1.0}, {"em": 0.0, "f1": 0.5}])
    assert agg["n"] == 2.0
    assert agg["em"] == 0.5
    assert agg["f1"] == 0.75
