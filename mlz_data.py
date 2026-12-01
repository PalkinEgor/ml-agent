"""Task files, deterministic task spec, harness-owned holdout, prediction checks and scoring.

Nothing here calls the LLM: these are the parts that must work even when the LLM does not.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Metric name -> (AutoGluon eval_metric, higher_is_better, needs probabilities)
METRICS: dict[str, tuple[str, bool, bool]] = {
    "rmse": ("root_mean_squared_error", False, False),
    "mse": ("mean_squared_error", False, False),
    "mae": ("mean_absolute_error", False, False),
    "r2": ("r2", True, False),
    "mape": ("mean_absolute_percentage_error", False, False),
    "accuracy": ("accuracy", True, False),
    "balanced_accuracy": ("balanced_accuracy", True, False),
    "f1": ("f1", True, False),
    "f1_macro": ("f1_macro", True, False),
    "f1_weighted": ("f1_weighted", True, False),
    "roc_auc": ("roc_auc", True, True),
    "log_loss": ("log_loss", False, True),
}
REGRESSION_METRICS = ("rmse", "mse", "mae", "r2", "mape")
CLASSIFICATION_METRICS = tuple(m for m in METRICS if m not in REGRESSION_METRICS)
PROBLEM_TYPES = ("binary", "multiclass", "regression")

DESCRIPTION_HINTS = ("dictionary", "description", "readme", "schema", "columns")


# ---------------------------------------------------------------- files


def _role(path: Path) -> str | None:
    name = path.name.lower().replace("-", "_").replace(" ", "_")
    if "sample" in name and "submission" in name:
        return "sample_submission"
    if any(hint in name for hint in DESCRIPTION_HINTS):
        return "dictionary"
    if "train" in name:
        return "train"
    if "test" in name:
        return "test"
    return None


def resolve_data_path(task_dir: Path, ref: str) -> Path | None:
    """Resolve a path declared in task.md (relative to the markdown file's directory).

    Tries the path as written, then strips leading components / basename search so nested paths
    in task.md still resolve when the on-disk layout differs slightly.
    """
    raw = (ref or "").strip().strip("`\"'").replace("\\", "/").lstrip("./")
    if not raw:
        return None
    parts = Path(raw).parts
    candidates: list[Path] = []
    for i in range(len(parts)):
        candidates.append(task_dir / Path(*parts[i:]))
    name = Path(raw).name
    if name:
        candidates.append(task_dir / name)
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file():
            return resolved
    if not name:
        return None
    hits = [
        p.resolve()
        for p in task_dir.rglob(name)
        if p.is_file() and "mlz_work" not in p.parts and "__pycache__" not in p.parts
    ]
    if not hits:
        return None
    return min(hits, key=lambda p: (len(p.relative_to(task_dir).parts), str(p)))


def find_task_files(task_dir: Path, task_md: str) -> dict[str, Path]:
    """Harness bootstrap: parse CSV paths from task.md, then fill gaps by filename heuristics.

    Used to load train/test into pandas for holdout scoring — not the paper's perception path.
    Perception discovers files via file_grouping (Appendix B.1.1).
    """
    found: dict[str, Path] = {}
    for ref in re.findall(r"[\w./\\-]+\.csv", task_md, flags=re.IGNORECASE):
        path = resolve_data_path(task_dir, ref)
        if path is None:
            continue
        role = _role(path) or _role(Path(ref))
        if role and role not in found:
            found[role] = path
    candidates = sorted(
        (p for p in task_dir.rglob("*.csv") if "mlz_work" not in p.parts and p.name != "submission.csv"),
        key=lambda p: (len(p.relative_to(task_dir).parts), str(p)),
    )
    for path in candidates:
        role = _role(path)
        if role and role not in found:
            found[role] = path.resolve()
    for role in ("train", "test"):
        if role not in found:
            raise FileNotFoundError(f"no {role} CSV found under {task_dir}")
    return found


# ---------------------------------------------------------------- perception (paper B.1.1)


_PERCEPTION_SKIP_DIRS = ("mlz_work", "__pycache__", "AutogluonModels", "catboost_info")
_PERCEPTION_SKIP_SUFFIXES = (".py", ".pyc", ".md", ".txt", ".tmp", ".log")
_PERCEPTION_SKIP_NAMES = {"submission.csv", "requirements.txt"}


def list_perception_files(task_dir: Path) -> list[Path]:
    """All data-like files under the task folder (input to Algorithm 1)."""
    files = []
    for p in sorted(task_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(task_dir).parts
        if any(part in _PERCEPTION_SKIP_DIRS or part.startswith(".") for part in rel_parts):
            continue
        if p.suffix.lower() in _PERCEPTION_SKIP_SUFFIXES or p.name in _PERCEPTION_SKIP_NAMES:
            continue
        files.append(p.resolve())
    return files


def group_files(files: list[Path], root: Path, delta: int = 5) -> dict[tuple[str, ...], list[Path]]:
    """MLZero Appendix B.1.1 Algorithm 1: group by folder pattern + extension.

    At each directory depth, keep the real folder name when there are ≤ delta unique names,
    otherwise abstract with '*'. Pattern ends with the file extension.
    """
    if delta < 1:
        delta = 1
    depth_folders: dict[int, set[str]] = {}
    rel_parts: list[tuple[Path, tuple[str, ...]]] = []
    for path in files:
        parts = path.relative_to(root).parts
        rel_parts.append((path, parts))
        for depth in range(len(parts) - 1):
            depth_folders.setdefault(depth, set()).add(parts[depth])

    groups: dict[tuple[str, ...], list[Path]] = {}
    for path, parts in rel_parts:
        pattern: list[str] = []
        for depth in range(len(parts) - 1):
            if len(depth_folders.get(depth, ())) <= delta:
                pattern.append(parts[depth])
            else:
                pattern.append("*")
        suffix = Path(parts[-1]).suffix.lower()
        pattern.append(suffix if suffix else parts[-1])
        key = tuple(pattern)
        groups.setdefault(key, []).append(path)
    return {k: sorted(v) for k, v in sorted(groups.items(), key=lambda kv: kv[0])}


def select_group_exemplars(group: list[Path], delta: int = 5) -> list[Path]:
    """B.1.1: all members when |group| ≤ delta, else up to delta diverse exemplars.

    Diversity: size extremes (small / median / large) plus name-spread paths so one huge file
    or one naming pattern does not dominate the data prompt.
    """
    group = sorted(group, key=lambda p: p.as_posix())
    if len(group) <= delta:
        return group
    if delta == 1:
        return [group[0]]

    by_size = sorted(group, key=lambda p: (p.stat().st_size if p.exists() else 0, p.as_posix()))
    n = len(by_size)
    size_picks = [by_size[0], by_size[n // 2], by_size[-1]]
    name_idxs = sorted({int(round(i * (n - 1) / (delta - 1))) for i in range(delta)})
    name_picks = [group[i] for i in name_idxs]

    ordered: list[Path] = []
    for path in size_picks + name_picks:
        if path not in ordered:
            ordered.append(path)
        if len(ordered) >= delta:
            break
    return ordered[:delta]


def pattern_label(pattern: tuple[str, ...]) -> str:
    return "/".join(pattern)


def list_description_candidates(task_dir: Path) -> list[str]:
    """Doc-like paths for B.1.2 (README / task.md / dictionary), aligned with perception skips."""
    hints = ("readme", "task", "dictionary", "description", "schema", "columns", "data_dict")
    found: list[str] = []
    for p in sorted(task_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(task_dir)
        if any(part in _PERCEPTION_SKIP_DIRS or part.startswith(".") for part in rel.parts):
            continue
        if p.name in _PERCEPTION_SKIP_NAMES or p.suffix.lower() in {".py", ".pyc"}:
            continue
        name = p.name.lower()
        if p.suffix.lower() in {".md", ".txt", ".rst"} or any(h in name for h in hints):
            found.append(rel.as_posix())
    found.sort(key=lambda s: (0 if s.lower().endswith("task.md") else 1, s))
    return found


def task_inventory(task_dir: Path) -> dict[str, list[str]]:
    """Shared listing for B.1.1/B.1.2: data files vs description candidates."""
    data = [p.relative_to(task_dir).as_posix() for p in list_perception_files(task_dir)]
    docs = list_description_candidates(task_dir)
    return {"data": data, "docs": docs}


# ---------------------------------------------------------------- task spec


@dataclass
class TaskSpec:
    target: str
    id_column: str | None
    problem_type: str  # binary | multiclass | regression
    metric: str  # key of METRICS
    submission_columns: list[str]
    classes: list = field(default_factory=list)  # sorted target values for classification
    positive_class: object = None  # binary only
    description: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def ag_metric(self) -> str:
        if self.metric == "roc_auc" and self.problem_type == "multiclass":
            return "roc_auc_ovr_macro"
        return METRICS[self.metric][0]

    @property
    def value_column(self) -> str:
        """Prediction column of the submission (sample_submission may name it differently from the target)."""
        cols = [c for c in self.submission_columns if c != self.id_column]
        return self.target if self.target in cols or not cols else cols[0]

    @property
    def higher_is_better(self) -> bool:
        return METRICS[self.metric][1]

    @property
    def needs_proba(self) -> bool:
        return METRICS[self.metric][2]

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "id_column": self.id_column,
            "problem_type": self.problem_type,
            "metric": self.metric,
            "eval_metric": self.ag_metric,
            "higher_is_better": self.higher_is_better,
            "needs_proba": self.needs_proba,
            "submission_columns": self.submission_columns,
            "classes": [_plain(c) for c in self.classes],
            "positive_class": _plain(self.positive_class),
        }


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


_METRIC_PATTERNS = [
    (r"macro[\s_-]*f1|f1[\s_-]*macro|average\s*=\s*[\"']macro", "f1_macro"),
    (r"weighted[\s_-]*f1|f1[\s_-]*weighted|average\s*=\s*[\"']weighted", "f1_weighted"),
    (r"\brmse\b|root mean squared error", "rmse"),
    (r"\bmae\b|mean absolute error", "mae"),
    (r"\bmape\b", "mape"),
    (r"\bmse\b", "mse"),
    (r"roc[\s_-]*auc|\bauc\b", "roc_auc"),
    (r"log[\s_-]*loss|cross[\s-]*entropy", "log_loss"),
    (r"balanced[\s_-]*accuracy", "balanced_accuracy"),
    (r"\bр2\b|\br2\b|r²|r\^2", "r2"),
    (r"\baccuracy\b", "accuracy"),
    (r"\bf1\b", "f1"),
]


def metric_mentions(text: str) -> list[tuple[str, int, str]]:
    """Every metric named in the text: (metric, line number, line). One hit per metric and line."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        lower = line.lower()
        spans: list[tuple[int, int, str]] = []
        for pattern, name in _METRIC_PATTERNS:
            for m in re.finditer(pattern, lower):
                # "f1" inside "macro f1" is the same mention, not a second metric
                if not any(s <= m.start() and m.end() <= e for s, e, _ in spans):
                    spans.append((m.start(), m.end(), name))
        for name in dict.fromkeys(name for _, _, name in sorted(spans)):
            found.append((name, number, line.strip()))
    return found


def metric_from_text(text: str) -> str | None:
    """The first metric named on a line that talks about "метрика/metric"; else the first anywhere."""
    mentions = metric_mentions(text)
    primary = [m for m in mentions if re.search(r"метрик|metric", m[2].lower())]
    chosen = (primary or mentions)[:1]
    return chosen[0][0] if chosen else None


def infer_problem_type(y: pd.Series) -> str:
    values = y.dropna()
    nunique = values.nunique()
    if nunique <= 2:
        return "binary"
    if not pd.api.types.is_numeric_dtype(values):
        return "multiclass"
    if pd.api.types.is_float_dtype(values) and not np.allclose(values, values.round()):
        return "regression"
    return "multiclass" if nunique <= max(20, int(0.01 * len(values))) else "regression"


def default_metric(problem_type: str) -> str:
    return {"binary": "roc_auc", "multiclass": "f1_macro", "regression": "rmse"}[problem_type]


SPEC_FIELDS = ("target_column", "id_column", "problem_type", "metric")


def rule_findings(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None, task_md: str) -> dict:
    """What the file rules conclude, field by field: {"value": ... or None, "evidence": "..."}.

    Never raises: a field the rules cannot decide stays None and is left to the LLM.
    """
    findings: dict[str, dict] = {}
    id_column, id_why = None, "no id-like column found"
    if sample is not None and len(sample.columns) >= 2 and sample.columns[0] in test.columns:
        id_column, id_why = str(sample.columns[0]), "first column of sample_submission, present in test"
    elif "id" in test.columns:
        id_column, id_why = "id", "test has a column named 'id'"
    findings["id_column"] = {"value": id_column, "evidence": id_why}

    target, target_why = None, "no single candidate"
    only_train = [str(c) for c in train.columns if c not in test.columns and c != id_column]
    if sample is not None:
        candidates = [str(c) for c in sample.columns if c != id_column and c in train.columns]
        if len(candidates) == 1:
            target, target_why = candidates[0], "the only sample_submission column (besides id) that is in train"
    if target is None and len(only_train) == 1:
        target, target_why = only_train[0], "the only column present in train but not in test"
    findings["target_column"] = {"value": target, "evidence": target_why}

    if target is not None:
        problem_type = infer_problem_type(train[target])
        y = train[target]
        type_why = f"target has {y.nunique()} distinct values, dtype {y.dtype}"
    else:
        problem_type, type_why = None, "unknown without a target"
    findings["problem_type"] = {"value": problem_type, "evidence": type_why}

    mentions = metric_mentions(task_md)
    metric = metric_from_text(task_md)
    if metric is not None and problem_type is not None:
        metric = coerce_metric(metric, problem_type)
    line = next((m for m in mentions if m[0] == metric), None)
    metric_why = f'line {line[1]}: "{line[2][:200]}"' if line else "no metric named in task.md"
    findings["metric"] = {"value": metric, "evidence": metric_why}
    findings["_mentions"] = mentions
    findings["_only_train"] = only_train
    return findings


def evidence_text(task_md: str, train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None, rules: dict) -> str:
    """Facts for the task descriptor: what the files show, without deciding for it."""
    lines = ["Metric names found in task.md:"]
    lines += [f'  - {name}: line {no}: "{text[:200]}"' for name, no, text in rules["_mentions"]] or ["  (none)"]
    lines.append(f"sample_submission columns: {list(sample.columns) if sample is not None else '(no sample_submission)'}")
    lines.append(f"Columns in train but not in test: {rules['_only_train']}")
    for col in rules["_only_train"][:3]:
        y = train[col]
        counts = y.value_counts()
        lines.append(
            f"Column {col}: dtype {y.dtype}, {y.nunique()} distinct values, "
            + (f"most/least frequent: {counts.index[0]}={counts.iloc[0]}, {counts.index[-1]}={counts.iloc[-1]}" if len(counts) else "empty")
        )
    lines.append("Rule-based reading of the files:")
    lines += [f"  - {f}: {rules[f]['value']} ({rules[f]['evidence']})" for f in SPEC_FIELDS]
    return "\n".join(lines)


def check_field(field: str, value, train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None, decided: dict) -> str | None:
    """None when `value` is consistent with the data (given fields decided earlier), else the reason."""
    if field == "target_column":
        if not isinstance(value, str) or value not in train.columns:
            return f"{value!r} is not a train column"
        if train[value].notna().sum() == 0:
            return f"{value!r} is empty in train"
        if value in test.columns and test[value].notna().any():
            return f"{value!r} is filled in test, so it is a feature, not the target"
        return None
    if field == "id_column":
        if value is None:
            return None
        if value not in test.columns:
            return f"{value!r} is not a test column"
        if test[value].duplicated().any():
            return f"{value!r} has duplicates in test"
        if value == decided.get("target_column"):
            return "id equals the target"
        return None
    if field == "problem_type":
        if value not in PROBLEM_TYPES:
            return f"{value!r} is not a problem type"
        y = train[decided["target_column"]].dropna()
        n = y.nunique()
        if value == "binary" and n != 2:
            return f"binary needs 2 target values, found {n}"
        if value == "multiclass" and n <= 2:
            return f"multiclass needs > 2 target values, found {n}"
        if value == "regression" and not pd.api.types.is_numeric_dtype(y):
            return "regression needs a numeric target"
        return None
    if field == "metric":
        if value not in METRICS:
            return f"{value!r} is not a supported metric"
        allowed = REGRESSION_METRICS if decided["problem_type"] == "regression" else CLASSIFICATION_METRICS
        if value not in allowed:
            return f"{value!r} does not fit {decided['problem_type']}"
        if value == "f1" and decided["problem_type"] == "multiclass":
            return "plain f1 is binary-only"
        return None
    raise KeyError(field)


def default_value(field: str, train: pd.DataFrame, decided: dict):
    if field == "id_column":
        return None
    if field == "problem_type":
        return infer_problem_type(train[decided["target_column"]])
    if field == "metric":
        return default_metric(decided["problem_type"])
    return None  # no default target


def build_spec(decided: dict, train: pd.DataFrame, sample: pd.DataFrame | None) -> TaskSpec:
    target, id_column = decided["target_column"], decided["id_column"]
    columns = [str(c) for c in sample.columns] if sample is not None else [c for c in (id_column, target) if c]
    return finalize_spec(
        TaskSpec(
            target=target,
            id_column=id_column,
            problem_type=decided["problem_type"],
            metric=decided["metric"],
            submission_columns=columns,
        ),
        train,
    )


def heuristic_spec(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None, task_md: str) -> TaskSpec | None:
    """Rules only (no LLM); None when the target cannot be found."""
    rules = rule_findings(train, test, sample, task_md)
    decided: dict = {}
    for name in SPEC_FIELDS:
        value = rules[name]["value"]
        if value is None or check_field(name, value, train, test, sample, decided):
            value = default_value(name, train, decided)
        if name == "target_column" and value is None:
            return None
        decided[name] = value
    return build_spec(decided, train, sample)


def coerce_metric(metric: str, problem_type: str) -> str:
    if problem_type == "regression" and metric not in REGRESSION_METRICS:
        return "rmse"
    if problem_type != "regression" and metric in REGRESSION_METRICS:
        return default_metric(problem_type)
    if problem_type == "multiclass" and metric == "f1":
        return "f1_macro"
    return metric


def finalize_spec(spec: TaskSpec, train: pd.DataFrame) -> TaskSpec:
    """Fill classes / positive class from the data."""
    if spec.problem_type == "regression":
        return replace(spec, classes=[], positive_class=None)
    classes = sorted(train[spec.target].dropna().unique().tolist(), key=lambda v: (str(type(v)), v))
    positive = None
    if spec.problem_type == "binary":
        positive = 1 if set(classes) == {0, 1} else classes[-1]
    return replace(spec, classes=classes, positive_class=positive)


# ---------------------------------------------------------------- task bundle


@dataclass
class Task:
    task_dir: Path
    task_md: str
    files: dict[str, Path]
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame | None
    dictionary_text: str
    spec: TaskSpec | None  # rules-only spec at load time; the agent replaces it with the agreed one
    rules: dict = field(default_factory=dict)


def load_task(task_md_path: Path, files: dict[str, Path] | None = None) -> Task:
    """Load CSVs for a task. `files` overrides discovery (used after the LLM locator)."""
    task_md_path = task_md_path.resolve()
    task_dir = task_md_path.parent
    task_md = task_md_path.read_text(encoding="utf-8") if task_md_path.is_file() else ""
    files = files if files is not None else find_task_files(task_dir, task_md)
    log.info("task files: %s", {k: str(v.relative_to(task_dir)) for k, v in files.items()})
    train = pd.read_csv(files["train"], low_memory=False)
    test = pd.read_csv(files["test"], low_memory=False)
    sample = pd.read_csv(files["sample_submission"], low_memory=False) if "sample_submission" in files else None
    dictionary_text = files["dictionary"].read_text(encoding="utf-8", errors="replace") if "dictionary" in files else ""
    rules = rule_findings(train, test, sample, task_md)
    spec = heuristic_spec(train, test, sample, task_md)
    log.info("rules spec: %s", spec.to_dict() | {"classes": len(spec.classes)} if spec else "target not found")
    return Task(task_dir, task_md, files, train, test, sample, dictionary_text, spec, rules)


def copy_sample_submission(task_md_path: Path) -> bool:
    """Last resort when nothing can be trained: a correctly shaped file beats a missing one."""
    task_dir = task_md_path.resolve().parent
    try:
        files = find_task_files(task_dir, task_md_path.read_text(encoding="utf-8"))
    except (OSError, FileNotFoundError):
        files = {}
    sample = files.get("sample_submission")
    if sample is None:
        return False
    shutil.copyfile(sample, task_dir / "submission.csv")
    log.warning("sample_submission copied to submission.csv as the last resort")
    return True


def profile_text(df: pd.DataFrame, target: str | None, max_columns: int = 80) -> str:
    """Compact per-column summary for prompts."""
    lines = [f"rows={len(df)}, columns={df.shape[1]}"]
    for col in list(df.columns)[:max_columns]:
        s = df[col]
        nunique = s.nunique(dropna=True)
        missing = s.isna().mean()
        if pd.api.types.is_numeric_dtype(s):
            desc = f"min={s.min():.4g}, median={s.median():.4g}, max={s.max():.4g}" if s.notna().any() else "all NaN"
        else:
            top = s.astype(str).value_counts().head(3).index.tolist()
            desc = f"top={top}"
        lines.append(f"- {col}: dtype={s.dtype}, nunique={nunique}, missing={missing:.1%}, {desc}")
    if df.shape[1] > max_columns:
        lines.append(f"... {df.shape[1] - max_columns} more columns")
    if target and target in df.columns:
        y = df[target]
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
            lines.append(f"target {target}: mean={y.mean():.4g}, std={y.std():.4g}, skew={y.skew():.3g}")
        else:
            counts = y.value_counts().head(15).to_dict()
            lines.append(f"target {target} counts: {counts}")
    return "\n".join(lines)


# ---------------------------------------------------------------- holdout and smoke data


@dataclass
class Split:
    train: pd.DataFrame  # with target
    holdout: pd.DataFrame  # without target
    holdout_y: pd.Series
    test: pd.DataFrame


def _stratified_holdout_mask(y: pd.Series, fraction: float, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros(len(y), dtype=bool)
    for _, idx in y.reset_index(drop=True).groupby(y.reset_index(drop=True), dropna=False).groups.items():
        idx = np.asarray(list(idx))
        if len(idx) < 2:
            continue  # a class seen once stays in train
        k = max(1, int(round(len(idx) * fraction)))
        k = min(k, len(idx) - 1)
        mask[rng.choice(idx, size=k, replace=False)] = True
    return mask


def make_split(task: Task, fraction: float, seed: int) -> Split:
    rng = np.random.default_rng(seed)
    train = task.train[task.train[task.spec.target].notna()].reset_index(drop=True)
    y = train[task.spec.target]
    if task.spec.problem_type == "regression":
        mask = np.zeros(len(train), dtype=bool)
        mask[rng.choice(len(train), size=max(1, int(len(train) * fraction)), replace=False)] = True
    else:
        mask = _stratified_holdout_mask(y, fraction, rng)
    holdout = train[mask].reset_index(drop=True)
    return Split(
        train=train[~mask].reset_index(drop=True),
        holdout=holdout.drop(columns=[task.spec.target]),
        holdout_y=holdout[task.spec.target],
        test=task.test,
    )


def make_smoke_split(split: Split, spec: TaskSpec, train_rows: int, eval_rows: int, seed: int) -> Split:
    """Small copy of the split so a generated script can be checked in about a minute."""
    rng = np.random.default_rng(seed + 1)
    train = split.train
    if len(train) > train_rows:
        if spec.problem_type == "regression":
            take = rng.choice(len(train), size=train_rows, replace=False)
        else:
            # keep every class present, at least a few rows each
            per_class = []
            y = train[spec.target]
            quota = max(5, train_rows // max(1, y.nunique()))
            for _, idx in y.groupby(y).groups.items():
                idx = np.asarray(list(idx))
                per_class.append(rng.choice(idx, size=min(len(idx), quota), replace=False))
            take = np.concatenate(per_class)
            if len(take) < train_rows:
                rest = np.setdiff1d(np.arange(len(train)), take)
                take = np.concatenate([take, rng.choice(rest, size=min(len(rest), train_rows - len(take)), replace=False)])
        train = train.iloc[np.sort(take)].reset_index(drop=True)
    h = rng.choice(len(split.holdout), size=min(eval_rows, len(split.holdout)), replace=False)
    h = np.sort(h)
    t = np.sort(rng.choice(len(split.test), size=min(eval_rows, len(split.test)), replace=False))
    return Split(
        train=train,
        holdout=split.holdout.iloc[h].reset_index(drop=True),
        holdout_y=split.holdout_y.iloc[h].reset_index(drop=True),
        test=split.test.iloc[t].reset_index(drop=True),
    )


def write_split(split: Split, folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "train_path": folder / "train.csv",
        "holdout_path": folder / "holdout.csv",
        "test_path": folder / "test.csv",
    }
    split.train.to_csv(paths["train_path"], index=False)
    split.holdout.to_csv(paths["holdout_path"], index=False)
    split.test.to_csv(paths["test_path"], index=False)
    return {k: str(v) for k, v in paths.items()}


# ---------------------------------------------------------------- prediction checks and scoring


def check_predictions(path: Path, inputs: pd.DataFrame, spec: TaskSpec) -> tuple[pd.DataFrame | None, str]:
    """(frame, "ok") when the file is a valid answer for `inputs`, else (None, reason)."""
    if not path.is_file():
        return None, f"file not written: {path.name}"
    try:
        pred = pd.read_csv(path, low_memory=False)
    except Exception as exc:  # noqa: BLE001
        return None, f"{path.name} is not a readable CSV: {exc}"
    if list(pred.columns) != spec.submission_columns:
        return None, f"{path.name} columns {list(pred.columns)} != required {spec.submission_columns}"
    if len(pred) != len(inputs):
        return None, f"{path.name} has {len(pred)} rows, expected {len(inputs)}"
    if spec.id_column and spec.id_column in inputs.columns:
        if not pred[spec.id_column].astype(str).equals(inputs[spec.id_column].astype(str).reset_index(drop=True)):
            return None, f"{path.name}: '{spec.id_column}' values or order differ from the input file"
        if pred[spec.id_column].duplicated().any():
            return None, f"{path.name}: duplicated ids"
    value_cols = [c for c in spec.submission_columns if c != spec.id_column]
    if pred[value_cols].isna().any().any():
        return None, f"{path.name}: empty values in {value_cols}"
    if spec.problem_type == "regression" or spec.needs_proba:
        values = pred[value_cols].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            return None, f"{path.name}: non-numeric or infinite values in {value_cols}"
        if spec.needs_proba and ((values < 0).any().any() or (values > 1).any().any()):
            return None, f"{path.name}: probabilities outside [0, 1]"
    elif len(value_cols) == 1:
        allowed = {_label_key(c) for c in spec.classes}
        bad = sorted({str(v) for v in pred[spec.value_column] if _label_key(v) not in allowed})
        if bad:
            return None, f"{path.name}: labels not seen in train: {bad[:10]}"
    return pred, "ok"


def _label_key(value) -> str:
    try:
        number = float(value)
        if math.isfinite(number) and number == int(number):
            return str(int(number))
        return repr(number)
    except (TypeError, ValueError):
        return str(value)


def score(pred: pd.DataFrame, y_true: pd.Series, spec: TaskSpec) -> float:
    from sklearn import metrics as skm

    m = spec.metric
    if spec.problem_type == "regression":
        y = y_true.astype(float).to_numpy()
        p = pred[spec.value_column].astype(float).to_numpy()
        if m == "rmse":
            return float(np.sqrt(skm.mean_squared_error(y, p)))
        if m == "mse":
            return float(skm.mean_squared_error(y, p))
        if m == "mae":
            return float(skm.mean_absolute_error(y, p))
        if m == "mape":
            return float(skm.mean_absolute_percentage_error(y, p))
        return float(skm.r2_score(y, p))

    if m == "roc_auc" and spec.problem_type == "binary":
        y = (y_true.map(_label_key) == _label_key(spec.positive_class)).astype(int)
        return float(skm.roc_auc_score(y, pred[spec.value_column].astype(float)))
    if m in ("log_loss", "roc_auc"):
        class_cols = [c for c in spec.submission_columns if c != spec.id_column]
        if len(class_cols) == 1:  # binary probability column
            y = (y_true.map(_label_key) == _label_key(spec.positive_class)).astype(int)
            p = pred[class_cols[0]].astype(float).clip(1e-15, 1 - 1e-15)
            return float(skm.log_loss(y, p) if m == "log_loss" else skm.roc_auc_score(y, p))
        proba = pred[class_cols].astype(float).to_numpy()
        labels = [_label_key(c) for c in class_cols]
        y = y_true.map(_label_key)
        if m == "log_loss":
            return float(skm.log_loss(y, np.clip(proba, 1e-15, 1), labels=labels))
        return float(skm.roc_auc_score(y, proba / proba.sum(axis=1, keepdims=True), labels=labels, multi_class="ovr"))

    y = y_true.map(_label_key)
    p = pred[spec.value_column].map(_label_key)
    if m == "accuracy":
        return float(skm.accuracy_score(y, p))
    if m == "balanced_accuracy":
        return float(skm.balanced_accuracy_score(y, p))
    if m == "f1":
        return float(skm.f1_score(y, p, pos_label=_label_key(spec.positive_class)))
    if m == "f1_weighted":
        return float(skm.f1_score(y, p, average="weighted"))
    return float(skm.f1_score(y, p, average="macro"))


def is_better(new: float, old: float | None, spec: TaskSpec) -> bool:
    if old is None:
        return True
    return new > old if spec.higher_is_better else new < old


# ---------------------------------------------------------------- last resort


def emergency_submission(task: Task, out_path: Path) -> None:
    """Never leave the task without submission.csv: quick in-process model, else a constant."""
    spec = task.spec
    test = task.test
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        features = [c for c in test.columns if c in task.train.columns and c not in (spec.target, spec.id_column)]
        train = task.train[task.train[spec.target].notna()]
        x_train = _encode(train[features], test[features])
        x_test = _encode(test[features], train[features])
        if spec.problem_type == "regression":
            model = HistGradientBoostingRegressor(max_iter=200).fit(x_train, train[spec.target])
            values = model.predict(x_test)
        else:
            model = HistGradientBoostingClassifier(max_iter=200).fit(x_train, train[spec.target].astype(str))
            values = _from_model(model, x_test, spec)
    except Exception as exc:  # noqa: BLE001
        log.error("emergency model failed (%s); writing a constant answer", exc)
        y = task.train[spec.target].dropna()
        values = None
        if spec.problem_type == "regression":
            values = np.full(len(test), float(y.mean()))
        elif not spec.needs_proba:
            values = np.full(len(test), y.mode().iloc[0], dtype=object)
    frame = _assemble(task, values)
    frame.to_csv(out_path, index=False)
    log.warning("emergency submission written to %s", out_path)


def _encode(frame: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            cats = pd.Categorical(pd.concat([frame[col], other[col]]).astype(str)).categories
            out[col] = pd.Categorical(out[col].astype(str), categories=cats).codes
    return out


def _from_model(model, x_test, spec: TaskSpec):
    if not spec.needs_proba:
        labels = model.predict(x_test)
        lookup = {str(c): c for c in spec.classes}
        return np.array([lookup.get(v, v) for v in labels], dtype=object)
    proba = pd.DataFrame(model.predict_proba(x_test), columns=model.classes_)
    class_cols = [c for c in spec.submission_columns if c != spec.id_column]
    if len(class_cols) == 1:
        return proba[str(spec.positive_class)].to_numpy()
    return proba[[str(c) for c in class_cols]].to_numpy()


def _assemble(task: Task, values) -> pd.DataFrame:
    spec = task.spec
    frame = pd.DataFrame()
    if spec.id_column:
        frame[spec.id_column] = task.test[spec.id_column].to_numpy()
    value_cols = [c for c in spec.submission_columns if c != spec.id_column]
    if values is None:  # probabilities without a model: uniform
        for col in value_cols:
            frame[col] = 1.0 / max(1, len(value_cols)) if len(value_cols) > 1 else 0.5
    elif np.ndim(values) == 2:
        for i, col in enumerate(value_cols):
            frame[col] = values[:, i]
    else:
        frame[value_cols[0]] = values
    return frame[spec.submission_columns]


def verify_submission(task_md_path: Path) -> str | None:
    """Final check before exit, independent of the agent's state: None when submission.csv is fine."""
    task_dir = task_md_path.resolve().parent
    path = task_dir / "submission.csv"
    if not path.is_file() or path.stat().st_size == 0:
        return "submission.csv is missing or empty"
    try:
        sub = pd.read_csv(path, low_memory=False)
        files = find_task_files(task_dir, task_md_path.read_text(encoding="utf-8") if task_md_path.is_file() else "")
        test = pd.read_csv(files["test"], low_memory=False)
        sample = pd.read_csv(files["sample_submission"], nrows=5) if "sample_submission" in files else None
    except Exception as exc:  # noqa: BLE001
        return f"cannot read submission or task files: {exc}"
    if len(sub) != len(test):
        return f"{len(sub)} rows, test has {len(test)}"
    if sample is not None:
        if list(sub.columns) != list(sample.columns):
            return f"columns {list(sub.columns)} != sample_submission {list(sample.columns)}"
        id_col = sample.columns[0]
        if len(sample.columns) >= 2 and id_col in test.columns:
            if not sub[id_col].astype(str).equals(test[id_col].astype(str)):
                return f"{id_col} values or order differ from test"
    if sub.isna().any().any():
        return "submission has empty values"
    return None
