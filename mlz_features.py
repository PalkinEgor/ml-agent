"""Phase 2: features one by one, after CAAFE (Hollmann et al., NeurIPS 2023).

The LLM proposes ONE feature as `add_feature(df)` pandas code. A fast evaluator (LightGBM, k-fold
CV on the harness train part, in a child process) gives out-of-fold predictions with and without
the feature; a paired bootstrap on those predictions decides. Accepted features accumulate. The
phase stops after MLZ_FEATURE_PATIENCE rejections in a row or when its time box ends.

Then the best script runs once on the data with all accepted features (same time limit and
holdout as every experiment); the feature set is kept only if that run is significantly better.
CAAFE scores candidates with TabPFN; pretrained models are not allowed here, hence LightGBM.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd

import mlz_agent as core
import mlz_prompts as prompts
import mlz_runner
from mlz_data import _plain
from mlz_eval import compare
from mlz_llm import LLMError, extract_code

log = logging.getLogger(__name__)

# Feature code often annotates `df: pd.DataFrame`, which needs pandas at definition time.
PREAMBLE = "import numpy as np\nimport pandas as pd\n\n"

# Out-of-fold predictions of a LightGBM model, with an optional extra feature function.
EVAL_SCRIPT = r'''"""Fast feature check: LightGBM k-fold CV, out-of-fold predictions."""
import importlib.util
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold


def load(path):
    spec = importlib.util.spec_from_file_location("feature_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.add_feature


def prepare(frame):
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for col in frame.columns:
        if frame[col].dtype == bool:
            frame[col] = frame[col].astype(int)
        elif not pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = frame[col].astype("category")
    return frame


def main():
    cfg = json.load(open(sys.argv[1]))
    target, id_col = cfg["target"], cfg["id_column"]
    df = pd.read_csv(cfg["train_path"], low_memory=False)
    if len(df) > cfg["max_rows"]:
        df = df.sample(n=cfg["max_rows"], random_state=cfg["seed"])
    df = df.reset_index(drop=True)
    y = df.pop(target)
    if id_col and id_col in df.columns:
        df = df.drop(columns=[id_col])
    if cfg.get("feature_path"):
        add_feature = load(cfg["feature_path"])
        before = list(df.columns)
        df = add_feature(df.copy())
        if not isinstance(df, pd.DataFrame) or len(df) != len(y):
            raise ValueError("add_feature must return a DataFrame with the same number of rows")
        if list(df.columns) == before:
            raise ValueError("add_feature did not add or drop any column")
        if target in df.columns:
            raise ValueError("add_feature must not create the target column")
        for check in cfg["check_paths"]:  # must also work on frames without the target
            other = pd.read_csv(check, low_memory=False, nrows=200)
            other = other.drop(columns=[c for c in (id_col,) if c and c in other.columns])
            out = add_feature(other.copy())
            if sorted(map(str, out.columns)) != sorted(map(str, df.columns)):
                raise ValueError(f"add_feature gives different columns on {os.path.basename(check)}")
    X = prepare(df)

    regression = cfg["problem_type"] == "regression"
    folds = (KFold if regression else StratifiedKFold)(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"])
    params = dict(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_jobs=os.cpu_count(), verbose=-1, random_state=cfg["seed"])
    classes = sorted(y.unique().tolist(), key=lambda v: (str(type(v)), v)) if not regression else None
    oof = np.zeros(len(y)) if regression else np.zeros((len(y), len(classes)))
    y_fit = y if regression else y.map({c: i for i, c in enumerate(classes)})
    for train_idx, valid_idx in folds.split(X, y_fit if not regression else None):
        model = (lgb.LGBMRegressor if regression else lgb.LGBMClassifier)(**params)
        model.fit(X.iloc[train_idx], y_fit.iloc[train_idx], eval_set=[(X.iloc[valid_idx], y_fit.iloc[valid_idx])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        if regression:
            oof[valid_idx] = model.predict(X.iloc[valid_idx])
        else:  # a rare class may be missing from this fold's training part
            proba = model.predict_proba(X.iloc[valid_idx])
            full = np.zeros((len(valid_idx), len(classes)))
            full[:, model.classes_] = proba
            oof[valid_idx] = full

    out = pd.DataFrame({"__y": y})
    value_cols = cfg["value_columns"]
    if regression:
        out[value_cols[0]] = oof
    elif cfg["needs_proba"]:
        if len(value_cols) == 1:
            out[value_cols[0]] = oof[:, classes.index(cfg["positive_class"])]
        else:
            lookup = {str(c): i for i, c in enumerate(classes)}
            for col in value_cols:
                out[col] = oof[:, lookup[str(col)]]
    else:
        out[value_cols[0]] = [classes[i] for i in oof.argmax(axis=1)]
    out.to_csv(cfg["output"], index=False)
    print("DONE", X.shape)


if __name__ == "__main__":
    main()
'''

# Applies the accepted features, in order, to every CSV of a data version.
APPLY_SCRIPT = r'''"""Apply accepted feature functions to train / holdout / test CSVs."""
import importlib.util
import json
import sys

import pandas as pd


def main():
    cfg = json.load(open(sys.argv[1]))
    functions = []
    for path in cfg["feature_paths"]:
        spec = importlib.util.spec_from_file_location(f"f{len(functions)}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        functions.append(module.add_feature)
    target, id_col = cfg["target"], cfg["id_column"]
    for src, dst in cfg["files"]:
        df = pd.read_csv(src, low_memory=False)
        keep = {c: df.pop(c) for c in (id_col, target) if c and c in df.columns}
        for add_feature in functions:
            df = add_feature(df.copy())
        if id_col in keep:
            df.insert(0, id_col, keep[id_col].values)
        if target in keep:
            df[target] = keep[target].values
        df.to_csv(dst, index=False)
    print("DONE")


if __name__ == "__main__":
    main()
'''


def run_feature_phase(state: core.State, until: float) -> None:
    """CAAFE loop until `until` (monotonic), then confirm the accepted set with AutoGluon."""
    settings = state.settings
    folder = state.work / "features"
    folder.mkdir(exist_ok=True)
    (folder / "eval_features.py").write_text(EVAL_SCRIPT, encoding="utf-8")
    state.journal("features_start", f"CAAFE: up to {settings.MLZ_FEATURE_MAX_PROPOSALS} proposals, "
                  f"stop after {settings.MLZ_FEATURE_PATIENCE} rejections in a row, {max(0, until - time.monotonic()) / 60:.0f} min")

    base = _evaluate(state, folder, "base", None)
    if isinstance(base, str):
        state.journal("features_end", f"baseline LightGBM evaluation FAILED ({base[-200:]}): phase skipped")
        return
    accepted: list[dict] = []  # {"path", "code", "doc", "gain"}
    tried: list[dict] = []
    rejections = 0
    for i in range(settings.MLZ_FEATURE_MAX_PROPOSALS):
        if rejections >= settings.MLZ_FEATURE_PATIENCE or time.monotonic() > until - 90:
            break
        try:
            reply = state.llm.chat(prompts.feature_prompt(
                task_description=state.task_description,
                data_prompt=state.data_prompt,
                dictionary=state.task.dictionary_text,
                target=state.spec.target,
                accepted=[f"{a['doc']} (gain {a['gain']})\n{a['code']}" for a in accepted],
                tried=[f"{t['doc']} -> {t['result']}" for t in tried[-10:]],
            ), agent=f"feature_{i}")
            code = extract_code(reply)
        except LLMError as exc:
            state.journal(f"feature{i}", f"LLM FAILED: {str(exc)[:200]}")
            rejections += 1
            continue
        doc = _doc(code)
        path = folder / f"feature_{i}.py"
        path.write_text(PREAMBLE + code, encoding="utf-8")
        oof = _evaluate(state, folder, f"f{i}", [a["path"] for a in accepted] + [path])
        if isinstance(oof, str):
            error = core._first_line(oof)
            tried.append({"doc": doc, "result": f"error: {error}"})
            state.journal(f"feature{i}", f"REJECTED (code error): {doc} | {error}")
            rejections += 1
            continue
        cmp = compare(state.spec, base["__y"], base, oof, rounds=settings.MLZ_BOOTSTRAP_ROUNDS, seed=i)
        if cmp.win_rate >= settings.MLZ_SIGNIFICANCE:
            accepted.append({"path": path, "code": code, "doc": doc, "gain": f"{cmp.delta:+.5f}"})
            base, rejections = oof, 0
            state.journal(f"feature{i}", f"ACCEPTED: {doc} | {cmp.text(state.spec.metric)}")
        else:
            rejections += 1
            tried.append({"doc": doc, "result": f"no significant gain ({cmp.delta:+.5f}, wins {cmp.win_rate:.0%})"})
            state.journal(f"feature{i}", f"rejected: {doc} | {cmp.text(state.spec.metric)}")

    if not accepted:
        state.journal("features_end", f"no feature accepted ({len(tried)} tried)")
        return
    _confirm(state, folder, accepted)


def _evaluate(state: core.State, folder: Path, name: str, feature_paths: list[Path] | None):
    """OOF frame for the current data plus the given features; error text when the code fails."""
    feature_path = None
    if feature_paths:
        # one module chaining all functions in order
        combined = folder / f"{name}_combined.py"
        parts = [p.read_text(encoding="utf-8").replace("def add_feature(", f"def _f{j}(") for j, p in enumerate(feature_paths)]
        chain = "\n\ndef add_feature(df):\n" + "".join(f"    df = _f{j}(df)\n" for j in range(len(parts))) + "    return df\n"
        combined.write_text(PREAMBLE + "\n\n".join(parts) + chain, encoding="utf-8")
        feature_path = str(combined)
    spec, settings = state.spec, state.settings
    config = {
        "train_path": state.data_paths["train_path"],
        "check_paths": [state.data_paths["holdout_path"], state.data_paths["test_path"]],
        "feature_path": feature_path,
        "target": spec.target,
        "id_column": spec.id_column,
        "problem_type": spec.problem_type,
        "needs_proba": spec.needs_proba,
        "positive_class": _plain(spec.positive_class),
        "value_columns": [c for c in spec.submission_columns if c != spec.id_column],
        "folds": settings.MLZ_FEATURE_FOLDS,
        "max_rows": settings.MLZ_FEATURE_EVAL_ROWS,
        "seed": settings.MLZ_SEED,
        "output": str(folder / f"{name}_oof.csv"),
    }
    cfg_path = folder / f"{name}_config.json"
    cfg_path.write_text(json.dumps(config, default=str), encoding="utf-8")
    result = mlz_runner.run(folder / "eval_features.py", [str(cfg_path)], folder, 240, f"eval_{name}")
    if not result.ok:
        return mlz_runner.tail(result.stderr, 600) or "timed out"
    return pd.read_csv(folder / f"{name}_oof.csv", low_memory=False)


def _confirm(state: core.State, folder: Path, accepted: list[dict]) -> None:
    """Apply the accepted features to all data and check them with one AutoGluon experiment."""
    version = state.work / f"data_features_{len(accepted)}"
    smoke_version = state.work / f"smoke_features_{len(accepted)}"
    files = []
    for paths, out_dir in ((state.data_paths, version), (state.smoke_paths, smoke_version)):
        out_dir.mkdir(exist_ok=True)
        files += [(paths[k], str(out_dir / Path(paths[k]).name)) for k in ("train_path", "holdout_path", "test_path")]
    (folder / "apply_features.py").write_text(APPLY_SCRIPT, encoding="utf-8")
    cfg_path = folder / "apply_config.json"
    cfg_path.write_text(json.dumps({
        "feature_paths": [str(a["path"]) for a in accepted],
        "target": state.spec.target,
        "id_column": state.spec.id_column,
        "files": files,
    }), encoding="utf-8")
    result = mlz_runner.run(folder / "apply_features.py", [str(cfg_path)], folder, 600, "apply")
    if not result.ok:
        state.journal("features_end", f"applying the accepted features FAILED: {core._first_line(result.stderr)}")
        return

    new_paths = {k: str(version / Path(state.data_paths[k]).name) for k in ("train_path", "holdout_path", "test_path")}
    new_smoke = {k: str(smoke_version / Path(state.smoke_paths[k]).name) for k in ("train_path", "holdout_path", "test_path")}
    old_paths, old_smoke = state.data_paths, state.smoke_paths
    state.data_paths, state.smoke_paths = new_paths, new_smoke
    base = state.best
    candidate = core.Candidate(name=f"features_{len(accepted)}", folder=state.work / "candidates" / f"features_{len(accepted)}", code=base.code)
    candidate.folder.mkdir(parents=True, exist_ok=True)
    state.candidates.append(candidate)
    script = candidate.folder / "solution_code.py"
    script.write_text(base.code, encoding="utf-8")
    problem = core._smoke_test(state, script, candidate.folder) or core._full_run(state, candidate, script, promote=False)
    if problem:
        candidate.status, candidate.detail = "failed", problem
        state.data_paths, state.smoke_paths = old_paths, old_smoke
        state.journal("features_end", f"best script FAILED on the new features ({core._first_line(problem)}): features dropped")
        return
    cmp = compare(state.spec, state.split.holdout_y, core.holdout_frame(state, base), core.holdout_frame(state, candidate),
                  rounds=state.settings.MLZ_BOOTSTRAP_ROUNDS)
    names = "; ".join(a["doc"] for a in accepted)
    need = state.settings.MLZ_FEATURE_CONFIRM_SIGNIFICANCE
    if cmp.win_rate >= need:
        state.features = [a["code"] for a in accepted]
        core._promote(state, candidate, f"features confirmed: {cmp.text(state.spec.metric)}")
        state.journal(
            "features_end",
            f"KEPT {len(accepted)} features ({names}) | {cmp.text(state.spec.metric)} "
            f"(confirm threshold {need:.0%})",
        )
    else:
        state.data_paths, state.smoke_paths = old_paths, old_smoke
        state.journal(
            "features_end",
            f"dropped: no significant gain with AutoGluon ({names}) | {cmp.text(state.spec.metric)} "
            f"(need wins>={need:.0%})",
        )


def _doc(code: str) -> str:
    """The feature's one-line description: its docstring or first comment."""
    for line in code.splitlines():
        text = line.strip().strip('"').strip("'").lstrip("#").strip()
        if text and not text.startswith(("def ", "import ", "from ", "return")):
            return text[:160]
    return "(no description)"
