import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

import mlz_eval
import mlz_features
from mlz_data import TaskSpec, finalize_spec


def _clf_spec(metric="f1_macro", classes=("a", "b", "c")):
    train = pd.DataFrame({"y": list(classes) * 5})
    spec = TaskSpec(target="y", id_column=None, problem_type="multiclass", metric=metric, submission_columns=["y"])
    return finalize_spec(spec, train)


@pytest.mark.parametrize("metric", ["f1_macro", "f1_weighted", "accuracy", "balanced_accuracy"])
def test_vectorized_label_metrics_match_sklearn(metric):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 4, 500))
    p[p == 3] = 2  # one class never predicted
    ours = mlz_eval._label_metric(metric, y, p, 4, None)
    ref = {
        "f1_macro": f1_score(y, p, average="macro"),
        "f1_weighted": f1_score(y, p, average="weighted"),
        "accuracy": float(np.mean(y == p)),
        "balanced_accuracy": balanced_accuracy_score(y, p),
    }[metric]
    assert ours == pytest.approx(ref)


def test_clearly_better_candidate_wins_and_identical_is_a_coin_flip():
    rng = np.random.default_rng(1)
    spec = _clf_spec()
    y = pd.Series(rng.choice(["a", "b", "c"], 2000))
    good = pd.DataFrame({"y": np.where(rng.random(2000) < 0.9, y, "a")})
    weak = pd.DataFrame({"y": np.where(rng.random(2000) < 0.6, y, "a")})
    better = mlz_eval.compare(spec, y, weak, good)
    assert better.win_rate > 0.99 and better.delta > 0
    same = mlz_eval.compare(spec, y, good, good)
    assert same.win_rate == pytest.approx(0.5) and same.delta == 0


def test_rmse_direction_lower_is_better():
    spec = TaskSpec(target="t", id_column=None, problem_type="regression", metric="rmse", submission_columns=["t"])
    rng = np.random.default_rng(2)
    y = pd.Series(rng.normal(size=1000))
    close = pd.DataFrame({"t": y + rng.normal(scale=0.1, size=1000)})
    far = pd.DataFrame({"t": y + rng.normal(scale=1.0, size=1000)})
    cmp = mlz_eval.compare(spec, y, far, close)
    assert cmp.new < cmp.old and cmp.delta > 0 and cmp.win_rate > 0.99


def _run(tmp_path, script: str, config: dict) -> subprocess.CompletedProcess:
    (tmp_path / "s.py").write_text(script, encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps(config), encoding="utf-8")
    return subprocess.run([sys.executable, str(tmp_path / "s.py"), str(tmp_path / "c.json")], capture_output=True, text=True)


def _data(tmp_path):
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({"id": range(n), "a": rng.normal(size=n), "b": rng.uniform(1, 2, n), "cat": rng.choice(["u", "v"], n)})
    df["y"] = np.where(df["a"] / df["b"] > 0, "pos", "neg")
    df.loc[:2, "y"] = "rare"  # a class that some folds will not see in training
    df.to_csv(tmp_path / "train.csv", index=False)
    df.drop(columns=["y"]).to_csv(tmp_path / "holdout.csv", index=False)
    return df


def test_feature_eval_script_gives_oof_and_rejects_bad_code(tmp_path):
    _data(tmp_path)
    good = tmp_path / "good.py"
    good.write_text('def add_feature(df):\n    """ratio: a/b"""\n    df["ratio"] = df["a"] / df["b"]\n    return df\n')
    bad = tmp_path / "bad.py"
    bad.write_text("def add_feature(df):\n    return df\n")
    base_cfg = {
        "train_path": str(tmp_path / "train.csv"), "check_paths": [str(tmp_path / "holdout.csv")],
        "target": "y", "id_column": "id", "problem_type": "multiclass", "needs_proba": False,
        "positive_class": None, "value_columns": ["y"], "folds": 3, "max_rows": 1000, "seed": 0,
    }
    ok = _run(tmp_path, mlz_features.EVAL_SCRIPT, base_cfg | {"feature_path": str(good), "output": str(tmp_path / "oof.csv")})
    assert ok.returncode == 0, ok.stderr
    oof = pd.read_csv(tmp_path / "oof.csv")
    assert list(oof.columns) == ["__y", "y"] and len(oof) == 400
    failed = _run(tmp_path, mlz_features.EVAL_SCRIPT, base_cfg | {"feature_path": str(bad), "output": str(tmp_path / "x.csv")})
    assert failed.returncode != 0 and "did not add or drop" in failed.stderr


def test_apply_script_keeps_id_and_target(tmp_path):
    _data(tmp_path)
    f = tmp_path / "f.py"
    f.write_text('def add_feature(df):\n    df["ratio"] = df["a"] / df["b"]\n    return df\n')
    res = _run(tmp_path, mlz_features.APPLY_SCRIPT, {
        "feature_paths": [str(f)], "target": "y", "id_column": "id",
        "files": [[str(tmp_path / "train.csv"), str(tmp_path / "train_f.csv")],
                  [str(tmp_path / "holdout.csv"), str(tmp_path / "holdout_f.csv")]],
    })
    assert res.returncode == 0, res.stderr
    train, holdout = pd.read_csv(tmp_path / "train_f.csv"), pd.read_csv(tmp_path / "holdout_f.csv")
    assert train.columns[0] == "id" and "y" in train.columns and "ratio" in train.columns
    assert holdout.columns[0] == "id" and "y" not in holdout.columns and "ratio" in holdout.columns


def test_feature_with_pandas_annotation_and_local_imports_works(tmp_path):
    # Qwen writes `def add_feature(df: pd.DataFrame)` with the imports inside the function
    _data(tmp_path)
    code = (
        "def add_feature(df: pd.DataFrame) -> pd.DataFrame:\n"
        '    """ratio: a/b"""\n'
        "    import pandas as pd\n"
        '    df["ratio"] = df["a"] / df["b"]\n'
        "    return df\n"
    )
    f = tmp_path / "f.py"
    f.write_text(mlz_features.PREAMBLE + code)
    cfg = {
        "train_path": str(tmp_path / "train.csv"), "check_paths": [str(tmp_path / "holdout.csv")],
        "feature_path": str(f), "target": "y", "id_column": "id", "problem_type": "multiclass",
        "needs_proba": False, "positive_class": None, "value_columns": ["y"], "folds": 3,
        "max_rows": 1000, "seed": 0, "output": str(tmp_path / "oof.csv"),
    }
    res = _run(tmp_path, mlz_features.EVAL_SCRIPT, cfg)
    assert res.returncode == 0, res.stderr
