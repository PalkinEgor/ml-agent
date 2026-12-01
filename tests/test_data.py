from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mlz_data as d

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "hackaton_materials"


def _task_md(name: str) -> str:
    matches = [p for p in MATERIALS.rglob("task.md") if p.parent.name == name]
    if not matches:
        pytest.skip("hackaton_materials not available")
    return matches[0].read_text(encoding="utf-8")


def _write_task(folder: Path, sub: str = ".", n: int = 60, classes=("a", "b", "c")) -> Path:
    data = folder / sub
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"id": range(n), "x": rng.normal(size=n), "cat": rng.choice(["u", "v"], n)})
    train["y"] = [classes[i % len(classes)] for i in range(n)]
    test = pd.DataFrame({"id": range(1000, 1020), "x": rng.normal(size=20), "cat": rng.choice(["u", "v"], 20)})
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    pd.DataFrame({"id": test["id"], "y": classes[0]}).to_csv(data / "sample_submission.csv", index=False)
    md = folder / "task.md"
    md.write_text(f"Predict y. Metric: Macro F1. Files: `{sub}/train.csv`, `{sub}/test.csv`\n", encoding="utf-8")
    return md


@pytest.mark.parametrize("sub", [".", "multiclass/participants"])
def test_load_task_finds_files_in_both_layouts(tmp_path, sub):
    task = d.load_task(_write_task(tmp_path, sub))
    assert task.spec.target == "y"
    assert task.spec.id_column == "id"
    assert task.spec.problem_type == "multiclass"
    assert task.spec.metric == "f1_macro"
    assert task.spec.submission_columns == ["id", "y"]
    assert task.spec.classes == ["a", "b", "c"]


def test_resolve_data_path_strips_missing_prefixes(tmp_path):
    """task.md may say nested paths while files sit next to task.md."""
    (tmp_path / "train.csv").write_text("id,y\n1,a\n", encoding="utf-8")
    path = d.resolve_data_path(tmp_path, "regression/participants/train.csv")
    assert path == (tmp_path / "train.csv").resolve()


def test_group_files_keeps_names_when_few_folders(tmp_path):
    paths = []
    for name in ("train.csv", "test.csv"):
        p = tmp_path / "multiclass" / "participants" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("a\n", encoding="utf-8")
        paths.append(p.resolve())
    groups = d.group_files(paths, tmp_path, delta=5)
    assert len(groups) == 1
    assert d.pattern_label(next(iter(groups))) == "multiclass/participants/.csv"


def test_group_files_abstracts_busy_folder_level(tmp_path):
    paths = []
    for i in range(6):
        p = tmp_path / "images" / f"cls{i}" / "a.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * (10 * (i + 1)))
        paths.append(p.resolve())
    groups = d.group_files(paths, tmp_path, delta=5)
    assert len(groups) == 1
    assert d.pattern_label(next(iter(groups))) == "images/*/.jpg"
    select = d.select_group_exemplars(next(iter(groups.values())), delta=5)
    assert len(select) == 5
    # size extremes are included among the diverse picks
    by_size = sorted(paths, key=lambda p: p.stat().st_size)
    assert by_size[0] in select and by_size[-1] in select


def test_list_perception_files_skips_work_dirs(tmp_path):
    (tmp_path / "train.csv").write_text("a\n", encoding="utf-8")
    work = tmp_path / "mlz_work" / "x"
    work.mkdir(parents=True)
    (work / "junk.csv").write_text("b\n", encoding="utf-8")
    assert [p.name for p in d.list_perception_files(tmp_path)] == ["train.csv"]


def test_task_inventory_splits_data_and_docs(tmp_path):
    (tmp_path / "task.md").write_text("# t\n", encoding="utf-8")
    data = tmp_path / "nested"
    data.mkdir()
    (data / "train.csv").write_text("a\n", encoding="utf-8")
    (data / "data_dictionary.csv").write_text("c\n", encoding="utf-8")
    inv = d.task_inventory(tmp_path)
    assert "nested/train.csv" in inv["data"]
    assert "task.md" in inv["docs"]
    assert "nested/data_dictionary.csv" in inv["docs"]


def test_metric_from_public_task_statements():
    assert d.metric_from_text(_task_md("Регрессия")) == "rmse"
    assert d.metric_from_text(_task_md("Многоклассовая классификация")) == "f1_macro"


def test_split_keeps_every_class_in_train_and_hides_target(tmp_path):
    task = d.load_task(_write_task(tmp_path))
    split = d.make_split(task, 0.2, seed=1)
    assert "y" not in split.holdout.columns
    assert set(split.train["y"]) == {"a", "b", "c"}
    assert len(split.train) + len(split.holdout) == len(task.train)
    smoke = d.make_smoke_split(split, task.spec, train_rows=9, eval_rows=5, seed=1)
    assert set(smoke.train["y"]) == {"a", "b", "c"}
    assert len(smoke.holdout) == 5


def test_check_predictions_rejects_bad_files(tmp_path):
    task = d.load_task(_write_task(tmp_path))
    good = pd.DataFrame({"id": task.test["id"], "y": "b"})
    path = tmp_path / "p.csv"
    good.to_csv(path, index=False)
    assert d.check_predictions(path, task.test, task.spec)[1] == "ok"

    good.iloc[::-1].to_csv(path, index=False)
    assert "order" in d.check_predictions(path, task.test, task.spec)[1]
    good.assign(y="zzz").to_csv(path, index=False)
    assert "labels not seen" in d.check_predictions(path, task.test, task.spec)[1]
    good.rename(columns={"y": "pred"}).to_csv(path, index=False)
    assert "columns" in d.check_predictions(path, task.test, task.spec)[1]
    good.head(5).to_csv(path, index=False)
    assert "rows" in d.check_predictions(path, task.test, task.spec)[1]


def test_scores_follow_metric_direction(tmp_path):
    task = d.load_task(_write_task(tmp_path))
    y = pd.Series(["a", "b", "c", "a"])
    perfect = pd.DataFrame({"y": ["a", "b", "c", "a"]})
    assert d.score(perfect, y, task.spec) == pytest.approx(1.0)
    reg = d.TaskSpec(target="t", id_column=None, problem_type="regression", metric="rmse", submission_columns=["t"])
    assert d.score(pd.DataFrame({"t": [1.0, 3.0]}), pd.Series([1.0, 1.0]), reg) == pytest.approx(np.sqrt(2))
    assert d.is_better(1.0, 2.0, reg) and not d.is_better(1.0, 2.0, task.spec)


def test_emergency_submission_is_valid(tmp_path):
    task = d.load_task(_write_task(tmp_path))
    out = tmp_path / "submission.csv"
    d.emergency_submission(task, out)
    assert d.check_predictions(out, task.test, task.spec)[1] == "ok"


def test_binary_roc_auc_needs_probabilities(tmp_path):
    md = _write_task(tmp_path, classes=(0, 1))
    md.write_text("Predict y. Metric: ROC-AUC.\n", encoding="utf-8")
    task = d.load_task(md)
    assert task.spec.problem_type == "binary" and task.spec.metric == "roc_auc"
    assert task.spec.needs_proba and task.spec.positive_class == 1
    pred = pd.DataFrame({"y": [0.9, 0.1, 0.8]})
    assert d.score(pred, pd.Series([1, 0, 1]), task.spec) == pytest.approx(1.0)
