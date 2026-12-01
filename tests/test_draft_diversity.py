"""AIDE-style draft diversity plans + mocked end-to-end promote path."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import mlz_agent as core
import mlz_prompts as prompts
import mlz_research
from mlz_config import Settings
from mlz_data import Split, TaskSpec, finalize_spec, load_task
from mlz_research import _tool_of, diversity_plans, run_draft_diversity


@dataclass
class _Best:
    name: str
    score: float = 0.5


@dataclass
class _Spec:
    metric: str = "rmse"


@dataclass
class _State:
    best: _Best
    tools: list[str]
    spec: _Spec = None

    def __post_init__(self):
        if self.spec is None:
            self.spec = _Spec()


def test_tool_of_parses_candidate_name():
    tools = ["autogluon.tabular", "flaml", "machine learning"]
    assert _tool_of("iter0_autogluon.tabular", tools) == "autogluon.tabular"
    assert _tool_of("draft1_flaml_fix0", tools) == "flaml"
    assert _tool_of("iter2_machine_learning", tools) == "machine learning"


def test_diversity_plans_prefer_other_libraries():
    state = _State(best=_Best("iter0_autogluon.tabular"), tools=["autogluon.tabular", "flaml", "machine learning"])
    plans = diversity_plans(state, 2)
    assert len(plans) == 2
    assert [t for t, _ in plans] == ["flaml", "machine learning"]
    assert "autogluon.tabular" in plans[0][1] and "flaml" in plans[0][1]


def test_diversity_plans_same_tool_when_alone():
    state = _State(best=_Best("iter0_flaml"), tools=["flaml"])
    plans = diversity_plans(state, 2)
    assert len(plans) == 2
    assert all(t == "flaml" for t, _ in plans)
    assert "different modeling" in plans[0][1].lower() or "different" in plans[0][1].lower()


def test_diversity_note_in_coder_prompt():
    text = prompts.coder_prompt(
        tool="flaml",
        tips="tip",
        task_description="t",
        data_prompt="d",
        spec_summary="s",
        errors="",
        previous_code=None,
        tutorials="",
        cpu_count=4,
        diversity_note="Try a different root with flaml.",
    )
    assert "Alternative draft" in text and "flaml" in text


class _FakeLLM:
    model = "fake"

    def ask_code(self, prompt, *, agent):
        assert "Alternative draft" in prompt or "Previous Code to Debug" in prompt
        # Distinct bodies so duplicate-detection does not fire across drafts.
        return f'print("DONE")  # {agent}\n'


def _reg_task(tmp_path: Path):
    rng = np.random.default_rng(0)
    n = 40
    train = pd.DataFrame({"id": range(n), "x": rng.normal(size=n), "y": rng.normal(size=n)})
    test = pd.DataFrame({"id": range(100, 110), "x": rng.normal(size=10)})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": test["id"], "y": 0.0}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "task.md").write_text("# Reg\nPredict y. Metric: RMSE.\n", encoding="utf-8")
    task = load_task(tmp_path / "task.md")
    spec = TaskSpec(target="y", id_column="id", problem_type="regression", metric="rmse", submission_columns=["id", "y"])
    task.spec = finalize_spec(spec, train)
    return task


def _write_preds(folder: Path, holdout: pd.DataFrame, test: pd.DataFrame, values: np.ndarray, spec: TaskSpec):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": holdout["id"].to_numpy(), "y": values}).to_csv(folder / "holdout_pred.csv", index=False)
    pd.DataFrame({"id": test["id"].to_numpy(), "y": np.zeros(len(test))}).to_csv(folder / "test_pred.csv", index=False)


def test_run_draft_diversity_promotes_better_root(tmp_path, monkeypatch):
    task = _reg_task(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "journal.md").write_text("# j\n", encoding="utf-8")
    (work / "journal.jsonl").write_text("", encoding="utf-8")

    holdout = task.train.iloc[30:].drop(columns=["y"]).reset_index(drop=True)
    holdout_y = task.train.iloc[30:]["y"].reset_index(drop=True)
    train = task.train.iloc[:30].reset_index(drop=True)
    split = Split(train=train, holdout=holdout, holdout_y=holdout_y, test=task.test)

    settings = Settings(MLZ_DRAFT_DIVERSITY=1, MLZ_EXP_TIME_LIMIT_SEC=60, MLZ_SIGNIFICANCE=0.9, MLZ_BOOTSTRAP_ROUNDS=200)
    state = core.State(
        task=task,
        settings=settings,
        work=work,
        deadline=time.monotonic() + 3600,
        split=split,
        llm=_FakeLLM(),
        tools=["autogluon.tabular", "flaml"],
        task_description="predict y",
        data_prompt="train has x,y",
    )

    best_folder = work / "candidates" / "iter0_autogluon.tabular"
    # Far-from-truth baseline so a closer draft wins bootstrap.
    far = holdout_y.to_numpy() + 3.0
    _write_preds(best_folder, holdout, task.test, far, task.spec)
    best = core.Candidate(name="iter0_autogluon.tabular", folder=best_folder, code='print("old")\n', score=10.0, status="ok")
    state.best = best
    state.candidates.append(best)

    monkeypatch.setattr(core, "_pick_tutorials", lambda *_a, **_k: "")
    monkeypatch.setattr(core, "_smoke_test", lambda *_a, **_k: None)
    monkeypatch.setattr(core, "_analyze_error", lambda *_a, **_k: "err")

    def fake_full_run(st, candidate, script, *, promote=True):
        close = holdout_y.to_numpy() + 0.01
        _write_preds(candidate.folder, holdout, task.test, close, task.spec)
        candidate.score = 0.01
        candidate.status = "ok"
        return None

    monkeypatch.setattr(core, "_full_run", fake_full_run)

    run_draft_diversity(state, until=time.monotonic() + 600)

    assert state.best.name.startswith("draft0_flaml")
    assert any(c.name.startswith("draft0_flaml") for c in state.candidates)
    journal = (work / "journal.md").read_text(encoding="utf-8")
    assert "drafts_start" in journal and "ACCEPTED" in journal


def test_run_draft_diversity_noop_when_disabled(tmp_path, monkeypatch):
    task = _reg_task(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "journal.md").write_text("# j\n", encoding="utf-8")
    (work / "journal.jsonl").write_text("", encoding="utf-8")
    settings = Settings(MLZ_DRAFT_DIVERSITY=0)
    state = core.State(
        task=task,
        settings=settings,
        work=work,
        deadline=time.monotonic() + 60,
        llm=_FakeLLM(),
        tools=["autogluon.tabular", "flaml"],
    )
    best = core.Candidate(name="iter0_autogluon.tabular", folder=work, code="x", score=1.0, status="ok")
    state.best = best
    called = []
    monkeypatch.setattr(core, "_pick_tutorials", lambda *a, **k: called.append("tutorials") or "")
    run_draft_diversity(state, until=time.monotonic() + 60)
    assert called == []
    assert state.best is best
