"""Local platform-style grading: labeled holdout + baseline-normalized points (automl.pdf pp. 18–19).

Public test.csv has no labels, so this carves a secret test set from train.csv, keeps the labels
outside the task folder (the agent must not see them), runs a fixed baseline to get B, then scores
submission.csv with the same point formulas as the leaderboard:

  lower-is-better:  S = 100 * max(0, 1 - M / B)
  higher-is-better: S = 100 * max(0, (M - B) / (1 - B))   # ideal = 1 (F1, accuracy, …)

    python scripts/run_local.py hackaton_materials/Регрессия --score --budget 900
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlz_data import (  # noqa: E402
    Task,
    TaskSpec,
    find_task_files,
    heuristic_spec,
    make_split,
    score,
)


@dataclass
class GradeResult:
    metric: str
    higher_is_better: bool
    agent_metric: float
    baseline_metric: float
    points: float
    n_test: int
    problem_type: str
    target: str

    def to_dict(self) -> dict:
        return asdict(self)


def platform_points(
    metric_value: float,
    baseline_value: float,
    *,
    higher_is_better: bool,
    ideal: float = 1.0,
) -> float:
    """Leaderboard points in [0, 100] relative to baseline B (automl.pdf appendix 3)."""
    if higher_is_better:
        denom = ideal - baseline_value
        if denom <= 1e-12:
            return 0.0 if metric_value <= baseline_value + 1e-12 else 100.0
        return float(100.0 * max(0.0, (metric_value - baseline_value) / denom))
    if baseline_value <= 1e-12:
        return 100.0 if metric_value <= 1e-12 else 0.0
    return float(100.0 * max(0.0, 1.0 - metric_value / baseline_value))


def public_leaderboard_score(points: list[float]) -> float:
    """Equal-weight mean of per-task points (public / private LB)."""
    if not points:
        return 0.0
    return float(sum(points) / len(points))


def prepare_gradeable(
    src: Path,
    task_dir: Path,
    grade_dir: Path,
    *,
    test_fraction: float = 0.2,
    seed: int = 42,
    max_rows: int | None = None,
) -> TaskSpec:
    """Build a task the agent can solve; ground truth lives only under grade_dir."""
    src = src.resolve()
    task_md_src = src / "task.md"
    if not task_md_src.is_file():
        raise FileNotFoundError(f"no task.md in {src}")
    task_text = task_md_src.read_text(encoding="utf-8")
    files = find_task_files(src, task_text)
    train = pd.read_csv(files["train"], low_memory=False)
    sample = pd.read_csv(files["sample_submission"]) if "sample_submission" in files else None

    # Official test has no labels — infer spec with a feature-only frame, then carve holdout from train.
    fake_test = _feature_frame(train, sample)
    spec = heuristic_spec(train, fake_test, sample, task_text)
    if spec is None:
        raise RuntimeError(f"cannot infer task spec from {src}")

    if max_rows is not None and len(train) > max_rows:
        train = train.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    task = Task(
        task_dir=src,
        task_md=task_text,
        files=files,
        train=train,
        test=train.drop(columns=[spec.target]),
        sample=sample,
        dictionary_text="",
        spec=spec,
        rules={},
    )
    split = make_split(task, test_fraction, seed)
    agent_train = split.train
    grade_x = split.holdout.reset_index(drop=True)
    grade_y = split.holdout_y.reset_index(drop=True)

    rel = {role: path.relative_to(src) for role, path in files.items()}
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True)
    grade_dir.mkdir(parents=True, exist_ok=True)

    for rel_path in rel.values():
        (task_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)

    agent_train.to_csv(task_dir / rel["train"], index=False)
    grade_x.to_csv(task_dir / rel["test"], index=False)

    if "sample_submission" in rel:
        id_col = spec.id_column or (sample.columns[0] if sample is not None else None)
        cols = list(sample.columns) if sample is not None else [c for c in (id_col, spec.target) if c]
        out = pd.DataFrame()
        if id_col and id_col in grade_x.columns:
            out[id_col] = grade_x[id_col].to_numpy()
        value_cols = [c for c in cols if c != id_col]
        if spec.problem_type == "regression":
            for c in value_cols:
                out[c] = 0.0
        else:
            fill = str(spec.classes[0]) if spec.classes else "0"
            for c in value_cols:
                out[c] = fill
        out[cols].to_csv(task_dir / rel["sample_submission"], index=False)

    if "dictionary" in rel:
        shutil.copy(files["dictionary"], task_dir / rel["dictionary"])
    shutil.copy(task_md_src, task_dir / "task.md")

    y_true = pd.DataFrame()
    if spec.id_column and spec.id_column in grade_x.columns:
        y_true[spec.id_column] = grade_x[spec.id_column].to_numpy()
    y_true[spec.target] = grade_y.to_numpy()
    y_true.to_csv(grade_dir / "y_true.csv", index=False)

    meta = {
        "source": str(src),
        "metric": spec.metric,
        "higher_is_better": spec.higher_is_better,
        "problem_type": spec.problem_type,
        "target": spec.target,
        "id_column": spec.id_column,
        "submission_columns": spec.submission_columns,
        "n_train": len(agent_train),
        "n_test": len(grade_x),
        "test_fraction": test_fraction,
        "seed": seed,
        "classes": [str(c) for c in spec.classes[:50]],
        "positive_class": None if spec.positive_class is None else str(spec.positive_class),
    }
    (grade_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec


def _feature_frame(train: pd.DataFrame, sample: pd.DataFrame | None) -> pd.DataFrame:
    if sample is not None and len(sample.columns) >= 2:
        id_col = sample.columns[0]
        targets = [c for c in sample.columns if c != id_col and c in train.columns]
        if targets:
            return train.drop(columns=targets)
    only_trainish = [c for c in train.columns if c.lower() in ("target", "label", "y")]
    if len(only_trainish) == 1:
        return train.drop(columns=only_trainish)
    return train.copy()


def _spec_from_meta(meta: dict, y_true: pd.Series) -> TaskSpec:
    classes = list(meta.get("classes") or [])
    if not classes and meta["problem_type"] != "regression":
        classes = sorted({str(v) for v in y_true.tolist()})
    positive = meta.get("positive_class")
    if meta["problem_type"] == "binary" and positive is not None:
        # restore numeric 0/1 when possible
        if set(classes) <= {"0", "1"}:
            classes = [0, 1] if "0" in classes else classes
            positive = int(positive) if str(positive) in {"0", "1"} else positive
    return TaskSpec(
        target=meta["target"],
        id_column=meta.get("id_column"),
        problem_type=meta["problem_type"],
        metric=meta["metric"],
        submission_columns=list(meta["submission_columns"]),
        classes=classes,
        positive_class=positive,
    )


def fit_baseline_submission(task_dir: Path, grade_dir: Path) -> Path:
    """Deterministic HistGradientBoosting baseline; writes grade/baseline_submission.csv."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    meta = json.loads((grade_dir / "meta.json").read_text(encoding="utf-8"))
    task_md = (task_dir / "task.md").read_text(encoding="utf-8")
    files = find_task_files(task_dir, task_md)
    train = pd.read_csv(files["train"], low_memory=False)
    test = pd.read_csv(files["test"], low_memory=False)
    y_true = pd.read_csv(grade_dir / "y_true.csv")
    spec = _spec_from_meta(meta, y_true[meta["target"]])

    features = [c for c in test.columns if c in train.columns and c not in (spec.target, spec.id_column)]
    x_train = _encode(train[features], test[features])
    x_test = _encode(test[features], train[features])
    if spec.problem_type == "regression":
        model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(x_train, train[spec.target])
        values = model.predict(x_test)
    else:
        model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(
            x_train, train[spec.target].astype(str)
        )
        values = model.predict(x_test)

    frame = pd.DataFrame()
    if spec.id_column and spec.id_column in test.columns:
        frame[spec.id_column] = test[spec.id_column].to_numpy()
    value_cols = [c for c in spec.submission_columns if c != spec.id_column]
    frame[value_cols[0]] = values
    out = grade_dir / "baseline_submission.csv"
    frame[spec.submission_columns].to_csv(out, index=False)
    return out


def _encode(frame: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            cats = pd.Categorical(pd.concat([frame[col], other[col]]).astype(str)).categories
            out[col] = pd.Categorical(out[col].astype(str), categories=cats).codes
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.fillna(0)


def grade_submission(
    submission: Path,
    grade_dir: Path,
    *,
    baseline_submission: Path | None = None,
) -> GradeResult:
    meta = json.loads((grade_dir / "meta.json").read_text(encoding="utf-8"))
    y_true_df = pd.read_csv(grade_dir / "y_true.csv")
    pred = pd.read_csv(submission)
    spec = _spec_from_meta(meta, y_true_df[meta["target"]])
    id_col = spec.id_column

    if id_col and id_col in pred.columns and id_col in y_true_df.columns:
        order = y_true_df[id_col]
        pred = pred.set_index(id_col).loc[order].reset_index()
        y_true = y_true_df[spec.target]
    else:
        if len(pred) != len(y_true_df):
            raise ValueError(f"submission has {len(pred)} rows, grade set has {len(y_true_df)}")
        y_true = y_true_df[spec.target]

    agent_metric = score(pred, y_true, spec)

    base_path = baseline_submission or (grade_dir / "baseline_submission.csv")
    if not base_path.is_file():
        raise FileNotFoundError(f"baseline submission missing: {base_path}")
    base_pred = pd.read_csv(base_path)
    if id_col and id_col in base_pred.columns and id_col in y_true_df.columns:
        base_pred = base_pred.set_index(id_col).loc[y_true_df[id_col]].reset_index()
    baseline_metric = score(base_pred, y_true, spec)

    points = platform_points(agent_metric, baseline_metric, higher_is_better=spec.higher_is_better)
    return GradeResult(
        metric=spec.metric,
        higher_is_better=spec.higher_is_better,
        agent_metric=agent_metric,
        baseline_metric=baseline_metric,
        points=points,
        n_test=len(y_true),
        problem_type=spec.problem_type,
        target=spec.target,
    )
