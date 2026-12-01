"""Hybrid task reading: rules collect facts, the LLM decides, the code checks (mlz_agent._agree_spec)."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import mlz_agent
import mlz_data as d
import mlz_prompts as p
from mlz_config import Settings

TASK_MD = """# Attack types
Predict `attack_cat`.

Основная метрика — **Macro F1**.
Дополнительно рассчитываются **Accuracy** и **Weighted F1**.
"""


class FakeLLM:
    """Returns prepared replies per schema; records what was asked."""

    model = "fake"

    def __init__(self, info: dict | None, clarification: list[dict] | None = None):
        self.info, self.clarification, self.asked = info, clarification, []

    def ask_json(self, prompt, schema, *, agent):
        self.asked.append(agent)
        if schema is p.TaskInfo:
            if self.info is None:
                raise mlz_agent.LLMError("down")
            return p.TaskInfo.model_validate(self.info)
        if schema is p.ClarificationReply:
            return p.ClarificationReply.model_validate({"answers": self.clarification})
        raise AssertionError(schema)


def _task(tmp_path: Path, sample_cols=("id", "attack_cat"), task_md=TASK_MD) -> d.Task:
    rng = np.random.default_rng(0)
    n = 60
    train = pd.DataFrame({"id": range(n), "x": rng.normal(size=n), "attack_cat": [["a", "b", "c"][i % 3] for i in range(n)]})
    test = pd.DataFrame({"id": range(100, 110), "x": rng.normal(size=10)})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    if sample_cols:
        pd.DataFrame({sample_cols[0]: test["id"], sample_cols[1]: "a"}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "task.md").write_text(task_md, encoding="utf-8")
    return d.load_task(tmp_path / "task.md")


def _state(tmp_path: Path, task: d.Task, llm) -> mlz_agent.State:
    work = tmp_path / "work"
    work.mkdir()
    return mlz_agent.State(task=task, settings=Settings(), work=work, deadline=time.monotonic() + 3600, llm=llm)


def _info(**overrides) -> dict:
    base = {
        "target_column": "attack_cat",
        "id_column": "id",
        "problem_type": "multiclass",
        "metric": "f1_macro",
        "evidence": {"metric": "Основная метрика — Macro F1"},
    }
    return base | overrides


def _journal(state) -> list[dict]:
    return [json.loads(line) for line in (state.work / "journal.jsonl").read_text(encoding="utf-8").splitlines()]


def test_metric_mentions_keep_line_context():
    mentions = d.metric_mentions(TASK_MD)
    assert [m[0] for m in mentions] == ["f1_macro", "accuracy", "f1_weighted"]
    assert mentions[0][1] == 4 and "Macro F1" in mentions[0][2]
    assert d.metric_from_text(TASK_MD) == "f1_macro"


def test_agreement_needs_no_clarification(tmp_path):
    llm = FakeLLM(_info())
    state = _state(tmp_path, _task(tmp_path), llm)
    spec = mlz_agent._agree_spec(state)
    assert (spec.target, spec.metric, spec.problem_type) == ("attack_cat", "f1_macro", "multiclass")
    assert llm.asked == ["task_descriptor"]


def test_conflict_resolved_by_clarification_with_real_quote(tmp_path):
    llm = FakeLLM(
        _info(metric="accuracy"),
        [{"field": "metric", "value": "f1_macro", "quote": "Основная метрика — **Macro F1**.", "reason": "main"}],
    )
    state = _state(tmp_path, _task(tmp_path), llm)
    spec = mlz_agent._agree_spec(state)
    assert spec.metric == "f1_macro"
    assert llm.asked == ["task_descriptor", "spec_clarify"]
    final = [e for e in _journal(state) if e["event"] == "spec_final"][0]
    assert "metric<-LLM after clarification" in final["text"]


def test_llm_may_keep_its_answer_when_the_quote_backs_it(tmp_path):
    llm = FakeLLM(
        _info(metric="accuracy"),
        [{"field": "metric", "value": "accuracy", "quote": "Дополнительно рассчитываются **Accuracy**", "reason": "x"}],
    )
    spec = mlz_agent._agree_spec(_state(tmp_path, _task(tmp_path), llm))
    assert spec.metric == "accuracy"  # the LLM is the judge when its quote is real


def test_invented_quote_falls_back_to_rules(tmp_path):
    llm = FakeLLM(
        _info(metric="accuracy"),
        [{"field": "metric", "value": "accuracy", "quote": "The metric is accuracy", "reason": "x"}],
    )
    spec = mlz_agent._agree_spec(_state(tmp_path, _task(tmp_path), llm))
    assert spec.metric == "f1_macro"


def test_nonexistent_target_from_llm_is_rejected(tmp_path):
    llm = FakeLLM(
        _info(target_column="label"),
        [{"field": "target_column", "value": "label", "quote": "x", "reason": "x"}],
    )
    state = _state(tmp_path, _task(tmp_path), llm)
    spec = mlz_agent._agree_spec(state)
    assert spec.target == "attack_cat"
    assert any(e["event"] == "spec_check" and "label" in e["text"] for e in _journal(state))


def test_llm_down_uses_rules(tmp_path):
    spec = mlz_agent._agree_spec(_state(tmp_path, _task(tmp_path), FakeLLM(None)))
    assert (spec.target, spec.id_column, spec.metric) == ("attack_cat", "id", "f1_macro")


def test_no_llm_at_all_keeps_rules_id_and_emergency_works(tmp_path):
    task = _task(tmp_path)
    spec = mlz_agent._agree_spec(_state(tmp_path, task, None))
    assert spec.id_column == "id"
    task.spec = spec
    out = tmp_path / "submission.csv"
    d.emergency_submission(task, out)
    assert d.check_predictions(out, task.test, spec)[1] == "ok"


def test_llm_finds_target_the_rules_cannot(tmp_path):
    # sample_submission names the prediction column differently, and train has two extra columns
    task = _task(tmp_path, sample_cols=("id", "prediction"))
    task.train["noise"] = 1
    task.rules = d.rule_findings(task.train, task.test, task.sample, task.task_md)
    assert task.rules["target_column"]["value"] is None
    llm = FakeLLM(_info())
    spec = mlz_agent._agree_spec(_state(tmp_path, task, llm))
    assert spec.target == "attack_cat"
    assert spec.submission_columns == ["id", "prediction"]
    # predictions live in the sample's column; checks and the metric must look there
    assert spec.value_column == "prediction"
    pred = pd.DataFrame({"id": task.test["id"], "prediction": "b"})
    pred.to_csv(tmp_path / "p.csv", index=False)
    assert d.check_predictions(tmp_path / "p.csv", task.test, spec)[1] == "ok"
    assert d.score(pd.DataFrame({"prediction": ["a", "b"]}), pd.Series(["a", "b"]), spec) == 1.0


def test_no_target_anywhere_returns_none(tmp_path):
    task = _task(tmp_path, sample_cols=("id", "prediction"))
    task.train["noise"] = 1
    task.rules = d.rule_findings(task.train, task.test, task.sample, task.task_md)
    assert mlz_agent._agree_spec(_state(tmp_path, task, FakeLLM(None))) is None
    assert d.copy_sample_submission(tmp_path / "task.md")
    assert (tmp_path / "submission.csv").read_bytes() == (tmp_path / "sample_submission.csv").read_bytes()
