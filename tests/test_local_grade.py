"""Platform-style local grading (automl.pdf appendix 3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import local_grade as lg  # noqa: E402


def test_platform_points_rmse_formula():
    assert lg.platform_points(5.0, 10.0, higher_is_better=False) == pytest.approx(50.0)
    assert lg.platform_points(10.0, 10.0, higher_is_better=False) == pytest.approx(0.0)
    assert lg.platform_points(0.0, 10.0, higher_is_better=False) == pytest.approx(100.0)
    assert lg.platform_points(12.0, 10.0, higher_is_better=False) == pytest.approx(0.0)


def test_platform_points_macro_f1_formula():
    assert lg.platform_points(0.8, 0.6, higher_is_better=True) == pytest.approx(50.0)
    assert lg.platform_points(0.6, 0.6, higher_is_better=True) == pytest.approx(0.0)
    assert lg.platform_points(1.0, 0.6, higher_is_better=True) == pytest.approx(100.0)
    assert lg.platform_points(0.5, 0.6, higher_is_better=True) == pytest.approx(0.0)


def test_public_leaderboard_is_mean():
    assert lg.public_leaderboard_score([40.0, 60.0]) == pytest.approx(50.0)


def test_prepare_and_grade_regression(tmp_path: Path):
    src = ROOT / "hackaton_materials" / "Регрессия"
    if not (src / "task.md").is_file():
        pytest.skip("hackaton materials missing")
    task_dir = tmp_path / "task"
    grade_dir = tmp_path / "grade"
    spec = lg.prepare_gradeable(src, task_dir, grade_dir, test_fraction=0.2, seed=0, max_rows=800)
    assert spec.metric == "rmse"
    assert (grade_dir / "y_true.csv").is_file()
    # agent must not see labels in the task folder
    assert "site_eui" not in pd.read_csv(next(task_dir.rglob("test.csv"))).columns
    lg.fit_baseline_submission(task_dir, grade_dir)
    # grading the baseline against itself → 0 points
    result = lg.grade_submission(grade_dir / "baseline_submission.csv", grade_dir)
    assert result.points == pytest.approx(0.0, abs=1e-9)
    assert result.agent_metric == pytest.approx(result.baseline_metric)
    meta = json.loads((grade_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["n_test"] > 0


def test_prepare_and_grade_multiclass(tmp_path: Path):
    src = ROOT / "hackaton_materials" / "Многоклассовая классификация"
    if not (src / "task.md").is_file():
        pytest.skip("hackaton materials missing")
    task_dir = tmp_path / "task"
    grade_dir = tmp_path / "grade"
    spec = lg.prepare_gradeable(src, task_dir, grade_dir, test_fraction=0.2, seed=0, max_rows=800)
    assert spec.metric == "f1_macro"
    lg.fit_baseline_submission(task_dir, grade_dir)
    result = lg.grade_submission(grade_dir / "baseline_submission.csv", grade_dir)
    assert result.points == pytest.approx(0.0, abs=1e-9)
