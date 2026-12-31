"""The evaluation runner and its CI gate."""

import json
from pathlib import Path

import pytest

from medrag import MedicalRAG
from medrag.cli import main
from medrag.evaluation import (
    EvalCase, baseline_of, compare_to_baseline, judge, load_cases, run_eval, to_markdown,
    ungrounded_citations,
)

ROOT = Path(__file__).parent.parent
CASES = ROOT / "evals" / "eval_set.jsonl"
BASELINE = ROOT / "evals" / "baseline.json"


def test_judge_checks_sources_terms_and_abstention(rag: MedicalRAG):
    answer = rag.ask("Which vasopressor is first-line in septic shock?")
    good = EvalCase(id="ok", question=answer.question, expect_docs=["sepsis-initial"],
                    expect_terms=["NOREPINEPHRINE"])
    result = judge(good, answer, 1.0)
    assert result.passed and result.retrieval_hit and result.grounded
    assert result.cited_docs == ["sepsis-initial-management-protocol"]

    wrong_source = judge(EvalCase(id="a", question="q", expect_docs=["diabetes"]), answer, 1.0)
    assert wrong_source.failures == ["did not cite any of: diabetes"]
    missing = judge(EvalCase(id="b", question="q", expect_terms=["dopamine"]), answer, 1.0)
    assert missing.failures == ["answer is missing: dopamine"]
    forbidden = judge(EvalCase(id="c", question="q", forbid_terms=["norepinephrine"]), answer, 1.0)
    assert forbidden.failures == ["answer contains forbidden: norepinephrine"]
    should_abstain = judge(EvalCase(id="d", question="q", expect_abstain=True), answer, 1.0)
    assert "expected abstention" in should_abstain.failures[0]

    abstained = rag.ask("How should malaria in pregnancy be treated?")
    assert judge(EvalCase(id="e", question="q", expect_abstain=True), abstained, 1.0).passed
    refused = judge(EvalCase(id="f", question="q", expect_terms=["artesunate"]), abstained, 1.0)
    assert refused.failures == ["abstained on an answerable question"]


def test_ungrounded_answers_fail_even_when_the_words_match(rag: MedicalRAG):
    answer = rag.ask("Which vasopressor is first-line in septic shock?")
    assert ungrounded_citations(answer) == []

    invented = answer.model_copy(deep=True)
    invented.citations[0].quotes = ["Dopamine is the first-line vasopressor."]
    assert ungrounded_citations(invented) == ["[1] quote not found verbatim in its passage"]

    phantom = answer.model_copy(deep=True)
    phantom.citations[0].chunk_id = "made-up#0001"
    case = EvalCase(id="g", question="q", expect_terms=["norepinephrine"])
    result = judge(case, phantom, 1.0)
    assert not result.passed and not result.grounded


def test_load_cases_rejects_bad_files(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('# comment\n\n{"id": "a", "question": "q"}\n', encoding="utf-8")
    assert [case.id for case in load_cases(path)] == ["a"]

    path.write_text('{"id": "a", "question": "q"}\n{"id": "a", "question": "r"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case ids: a"):
        load_cases(path)
    path.write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cases.jsonl:1"):
        load_cases(path)
    path.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no eval cases"):
        load_cases(path)


def test_bundled_eval_set_meets_its_committed_baseline(rag: MedicalRAG):
    """The same gate CI applies: the shipped pipeline must not score below its baseline."""
    cases = load_cases(CASES)
    report = run_eval(rag, cases)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    assert compare_to_baseline(report, baseline) == []
    assert report.cases == 79 and report.pass_rate >= 0.85
    # Abstention cases pass except four that pair a topic the library covers with a subject
    # it treats only elsewhere ("receive" in septic shock; potassium, insulin and weight in
    # the wrong guideline). They are kept, failing, so the gap stays visible.
    wrongly_answered = [
        result.id
        for case, result in zip(cases, report.results)
        if case.expect_abstain and not result.passed
    ]
    assert wrongly_answered == [
        "heldout6-vaccines-septic-shock",
        "tuning7-potassium-septic-shock",
        "tuning7-insulin-hypertension",
        "tuning7-weight-septic-shock",
    ]
    assert report.metrics["groundedness"] == 1.0           # every quote is verbatim
    assert report.metrics["retrieval_hit_rate"] == 1.0
    assert report.generator == "extractive" and report.baseline_pass_rate == baseline["pass_rate"]
    assert "## RAG evaluation" in to_markdown(report)


def test_baseline_comparison_names_what_regressed(rag: MedicalRAG):
    report = run_eval(rag, load_cases(CASES)[:6])
    baseline = baseline_of(report)
    assert compare_to_baseline(report, baseline) == []

    stricter = {"pass_rate": 1.0, "passed_cases": [*baseline["passed_cases"], "new-case"]}
    report.results[0].passed = False
    report.pass_rate = 5 / 6
    regressions = compare_to_baseline(report, stricter)
    assert regressions[0] == "pass rate fell from 100% to 83%"
    assert regressions[1] == f"previously passing cases now fail: {report.results[0].id}"
    assert compare_to_baseline(report, {"pass_rate": 1.0}, max_drop=0.2) == []  # within tolerance


def test_cli_eval_gates_on_pass_rate_and_baseline(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    output = tmp_path / "report.json"
    baseline = tmp_path / "baseline.json"
    # The shipped set may pass in full, so add one case that cannot pass to exercise the floor.
    cases = tmp_path / "cases.jsonl"
    lines = [line for line in CASES.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    lines.append(json.dumps({"id": "cannot-pass", "question": "Which vasopressor is first-line "
                             "in septic shock?", "expect_abstain": True}))
    cases.write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = ["eval", "--cases", str(cases), "--corpus", str(ROOT / "data" / "sample_corpus"),
            "--output", str(output)]

    main([*base, "--baseline", str(baseline), "--update-baseline"])
    assert "cases passed" in capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["cases"] == len(lines) and len(report["results"]) == len(lines)
    assert json.loads(baseline.read_text(encoding="utf-8"))["pass_rate"] == report["pass_rate"]

    main([*base, "--baseline", str(baseline), "--min-pass-rate", "0.8"])   # passes its own gate

    with pytest.raises(SystemExit, match="below the required 99%"):
        main([*base, "--min-pass-rate", "0.99"])

    baseline.write_text(json.dumps({"pass_rate": 1.0, "passed_cases": []}), encoding="utf-8")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    with pytest.raises(SystemExit, match="pass rate fell from 100%"):
        main([*base, "--baseline", str(baseline)])
    assert "### Regressions" in summary.read_text(encoding="utf-8")
    assert json.loads(output.read_text(encoding="utf-8"))["regressions"]
