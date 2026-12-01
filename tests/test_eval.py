from fastapi.testclient import TestClient

from app.main import app
from app.metrics import compare_runs, drift_score, failed_cases, score_bands, summarize
from app.runner import load_golden, run_evaluation
import os

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset.jsonl")


def test_golden_dataset_evaluates():
    report = run_evaluation(load_golden(GOLDEN))
    assert report["count"] == 6
    assert report["mean"] > 0.3
    assert report["judge_mode"] == "heuristic"


def test_regression_comparison_flags_drop():
    base = {"mean": 0.9, "per_case": {"a": 0.9, "b": 0.8}}
    cand = {"mean": 0.6, "per_case": {"a": 0.5, "b": 0.8}}
    out = compare_runs(base, cand)
    assert out["regressed"] is True
    assert out["regressed_cases"] == ["a"]


def test_drift_low_for_similar_high_for_shifted():
    assert drift_score([0.8, 0.85, 0.9, 0.82], [0.81, 0.86, 0.88, 0.83]) < 0.2
    assert drift_score([0.9, 0.92, 0.88, 0.91], [0.1, 0.2, 0.15, 0.05]) > 0.2


def test_summarize_distribution_and_failed_cases():
    s = summarize([0.2, 0.8, 1.0])
    assert s["median"] == 0.8 and s["stddev"] > 0
    assert summarize([0.9])["stddev"] == 0.0
    # weakest first, passing cases excluded
    assert failed_cases({"a": 0.9, "b": 0.2, "c": 0.5}) == ["b", "c"]
    report = run_evaluation(load_golden(GOLDEN))
    assert "failed_cases" in report


def test_percentiles_and_score_bands():
    s = summarize([0.0, 0.5, 1.0])
    assert s["p25"] == 0.25 and s["p90"] == 0.9
    assert summarize([0.7])["p25"] == 0.7 and summarize([0.7])["p90"] == 0.7
    assert summarize([])["p25"] == 0.0 and summarize([])["p90"] == 0.0
    assert score_bands([0.9, 0.7, 0.5, 0.2, 0.85]) == {
        "excellent": 2, "good": 1, "weak": 1, "poor": 1}
    assert score_bands([]) == {"excellent": 0, "good": 0, "weak": 0, "poor": 0}
    report = run_evaluation(load_golden(GOLDEN))
    assert sum(report["score_bands"].values()) == report["count"]


def test_api_evaluate():
    client = TestClient(app)
    cases = load_golden(GOLDEN)[:2]
    resp = client.post("/evaluate", json={"cases": cases})
    assert resp.status_code == 200 and resp.json()["count"] == 2
    assert summarize([])["count"] == 0
