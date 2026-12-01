"""B.4.2 Executer prompt and decision schema."""

from __future__ import annotations

import mlz_prompts as prompts
from mlz_agent import _executer_decide, _harness_notes
from mlz_data import TaskSpec
from mlz_runner import RunResult


def test_executer_prompt_asks_finish_or_fix():
    text = prompts.executer_prompt(
        task_description="predict y",
        data_prompt="train.csv",
        code="print('DONE')",
        stdout="DONE\n",
        stderr="",
        harness_notes="- harness: PASS",
    )
    assert "FINISH" in text and "FIX" in text
    assert "DONE" in text


def test_executer_decision_schema():
    ok = prompts.ExecuterDecision(decision="FINISH", error_summary="None")
    bad = prompts.ExecuterDecision(decision="FIX", error_summary="wrong columns")
    assert ok.decision == "FINISH"
    assert bad.decision == "FIX"


def test_harness_notes_mark_pass_and_score():
    result = RunResult(exit_code=0, timed_out=False, duration_sec=12.0, stdout="ok", stderr="")
    spec = TaskSpec(target="y", id_column="id", problem_type="regression", metric="rmse", submission_columns=["id", "y"])
    notes = _harness_notes(result, None, 0.42, spec)
    assert "PASS" in notes and "rmse=0.420000" in notes


def test_executer_without_llm_follows_harness():
    class _State:
        llm = None
        task_description = ""
        data_prompt = ""
        spec = TaskSpec(
            target="y",
            id_column=None,
            problem_type="binary",
            metric="roc_auc",
            submission_columns=["p"],
            positive_class="1",
            classes=["0", "1"],
        )

    result = RunResult(exit_code=0, timed_out=False, duration_sec=1.0, stdout="", stderr="")
    assert _executer_decide(_State(), code="x", result=result, technical_problem=None, holdout_score=0.9)[0] == "FINISH"
    assert _executer_decide(_State(), code="x", result=result, technical_problem="boom", holdout_score=None)[0] == "FIX"
