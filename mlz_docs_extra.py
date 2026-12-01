"""Offline semantic-memory tutorials for FLAML and manual ML.

Hand-written for the hackathon stack (no internet on the platform). Kept separate from
mlz_docs.py so scripts/build_docs.py can regenerate AutoGluon tutorials without wiping these.
"""

from __future__ import annotations

# Harness metric / AutoGluon eval_metric -> FLAML metric name.
FLAML_METRIC_MAP: dict[str, str] = {
    # harness short names (CONFIG["metric"])
    "rmse": "rmse",
    "mse": "mse",
    "mae": "mae",
    "r2": "r2",
    "mape": "mape",
    "accuracy": "accuracy",
    "balanced_accuracy": "accuracy",  # no FLAML balanced_accuracy; accuracy is the stand-in
    "f1": "f1",
    "f1_macro": "macro_f1",
    "f1_weighted": "macro_f1",  # no weighted variant in FLAML; macro is safer than accuracy
    "roc_auc": "roc_auc",
    "log_loss": "log_loss",
    # AutoGluon eval_metric names (CONFIG["eval_metric"])
    "root_mean_squared_error": "rmse",
    "mean_absolute_error": "mae",
    "mean_squared_error": "mse",
    "mean_absolute_percentage_error": "mape",
}

FLAML_TUTORIALS: list[dict] = [
    {
        "id": "flaml-quick-start",
        "title": "FLAML AutoML Quickstart",
        "summary": (
            "Complete FLAML script for the harness contract: CONFIG, fit with time_budget, "
            "predict holdout/test, write submission_columns (id_column may be null)."
        ),
        "content": """# FLAML AutoML Quickstart

Full minimal script that satisfies the execution contract.

```python
import json, sys
import numpy as np
import pandas as pd
from flaml import AutoML

CONFIG = json.load(open(sys.argv[1]))
target = CONFIG["target"]
id_col = CONFIG["id_column"]  # may be None — then do not invent an id column
train = pd.read_csv(CONFIG["train_path"], low_memory=False)
holdout = pd.read_csv(CONFIG["holdout_path"], low_memory=False)
test = pd.read_csv(CONFIG["test_path"], low_memory=False)
train = train.dropna(subset=[target])

drop = {target, id_col}  # None in a set is fine; it simply matches nothing
feature_cols = [c for c in train.columns if c not in drop]
X, y = train[feature_cols], train[target]

task = "regression" if CONFIG["problem_type"] == "regression" else "classification"
metric_map = {
    "rmse": "rmse", "mse": "mse", "mae": "mae", "r2": "r2", "mape": "mape",
    "accuracy": "accuracy", "balanced_accuracy": "accuracy",
    "f1": "f1", "f1_macro": "macro_f1", "f1_weighted": "macro_f1",
    "roc_auc": "roc_auc", "log_loss": "log_loss",
    "root_mean_squared_error": "rmse", "mean_absolute_error": "mae",
    "mean_squared_error": "mse", "mean_absolute_percentage_error": "mape",
}
raw = CONFIG.get("eval_metric") or CONFIG.get("metric")
metric = metric_map.get(raw, "auto")

automl = AutoML()
automl.fit(
    X_train=X, y_train=y, task=task, metric=metric,
    time_budget=int(CONFIG["time_limit"]), n_jobs=-1, verbose=1,
)

value_cols = [c for c in CONFIG["submission_columns"] if c != id_col]

def predict_values(frame: pd.DataFrame):
    Xh = frame[feature_cols]
    if CONFIG.get("needs_proba"):
        proba = pd.DataFrame(automl.predict_proba(Xh), columns=list(automl.classes_))
        lookup = {str(c): c for c in proba.columns}
        if len(value_cols) == 1:
            return proba[lookup[str(CONFIG["positive_class"])]].to_numpy()
        return np.column_stack([proba[lookup[str(c)]].to_numpy() for c in value_cols])
    return np.asarray(automl.predict(Xh)).reshape(-1)

def write_preds(src_df: pd.DataFrame, dst: str):
    values = predict_values(src_df)
    out = pd.DataFrame()
    if id_col:  # only when CONFIG id_column is not null
        out[id_col] = src_df[id_col].to_numpy()
    if np.ndim(values) == 2:
        for i, col in enumerate(value_cols):
            out[col] = values[:, i]
    else:
        out[value_cols[0]] = values
    out = out[CONFIG["submission_columns"]]
    out.to_csv(dst, index=False)
    assert len(out) == len(src_df)
    assert list(out.columns) == CONFIG["submission_columns"]
    assert not out.isna().any().any()

write_preds(holdout, CONFIG["holdout_output"])
write_preds(test, CONFIG["test_output"])
print("DONE")
```

Key points:
- Features for fit are WITHOUT the target (unlike AutoGluon). y_train is separate.
- `id_column` may be null: never invent an id; copy it from the input frame only when present.
- Output columns must be exactly CONFIG["submission_columns"], same row order as input.
- Respect CONFIG["time_limit"] via time_budget. No pip / no internet.
- Do NOT call automl.save_model(...): that method does not exist on FLAML AutoML. Predict and write
  CSVs in the same process; optional automl.save(path) / joblib.dump only if you really need a file.
""",
    },
    {
        "id": "flaml-categoricals",
        "title": "FLAML Categorical Columns",
        "summary": (
            "How to convert object/string columns to pandas category dtype with a shared category "
            "vocabulary across train, holdout and test before AutoML.fit."
        ),
        "content": """# FLAML Categorical Columns

FLAML tree learners need categoricals as pandas `category`, not raw strings. Fit categories on
train only, then reuse the same vocabulary on holdout/test (unknown -> NaN).

```python
import pandas as pd

def cast_categoricals(train_X, *others):
    cat_cols = [c for c in train_X.columns if train_X[c].dtype == "object"
                or str(train_X[c].dtype) == "string"]
    train_X = train_X.copy()
    frames = [df.copy() for df in others]
    for c in cat_cols:
        cats = pd.Index(train_X[c].astype("string").dropna().unique())
        train_X[c] = pd.Categorical(train_X[c].astype("string"), categories=cats)
        for df in frames:
            df[c] = pd.Categorical(df[c].astype("string"), categories=cats)
    return train_X, *frames

# id_column may be null — feature_cols already exclude target and id when present
X, X_holdout, X_test = cast_categoricals(X, holdout[feature_cols], test[feature_cols])
automl.fit(X_train=X, y_train=y, task=task, metric=metric,
           time_budget=int(CONFIG["time_limit"]), n_jobs=-1)
```

Apply the same cast to every frame you pass to predict / predict_proba.
""",
    },
    {
        "id": "flaml-proba-metrics",
        "title": "FLAML Probabilities and Metrics",
        "summary": (
            "Choosing FLAML metrics and writing predict_proba outputs for binary/multiclass when "
            "CONFIG needs_proba is true; label predictions otherwise."
        ),
        "content": """# FLAML Probabilities and Metrics

Map both CONFIG["metric"] (harness) and CONFIG["eval_metric"] (AutoGluon name) into FLAML names
(rmse, mae, mse, r2, mape, accuracy, macro_f1, micro_f1, f1, roc_auc, roc_auc_ovr, log_loss).
Unknown -> "auto".

```python
preds = automl.predict(X_holdout)  # when needs_proba is false — labels as in training y

if CONFIG.get("needs_proba"):
    proba = pd.DataFrame(automl.predict_proba(X_holdout), columns=list(automl.classes_))
    value_cols = [c for c in CONFIG["submission_columns"] if c != CONFIG["id_column"]]
    lookup = {str(c): c for c in proba.columns}
    if len(value_cols) == 1:
        score = proba[lookup[str(CONFIG["positive_class"])]].to_numpy()
    else:
        score = np.column_stack([proba[lookup[str(c)]].to_numpy() for c in value_cols])
```

When assembling the output DataFrame: copy `id_column` from the input only if it is not null;
never invent an id. Columns must match CONFIG["submission_columns"] exactly.

Metric tips:
- Imbalanced multiclass: prefer macro_f1 over accuracy.
- Ranking / AUC: roc_auc (binary) or roc_auc_ovr (multiclass) with needs_proba outputs.
- Regression: rmse is the usual default for this harness.
""",
    },
]

ML_TUTORIALS: list[dict] = [
    {
        "id": "ml-boosting-tabular",
        "title": "Manual Boosting Tabular Baseline",
        "summary": (
            "CatBoost baseline under CONFIG time_limit: size iterations from the budget before fit, "
            "early stopping on an internal split, write holdout/test with optional id_column."
        ),
        "content": """# Manual Boosting Tabular Baseline

Prefer CatBoost for mixed categoricals; LightGBM/XGBoost need explicit encoding or category dtype.
Size the run from CONFIG["time_limit"] *before* fit — do not assert after training.

```python
import json, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

CONFIG = json.load(open(sys.argv[1]))
budget = max(30, int(CONFIG["time_limit"]))
# Rough iteration budget; early stopping usually finishes earlier. Leave headroom for predict/IO.
iterations = max(200, min(8000, budget * 15))

train = pd.read_csv(CONFIG["train_path"], low_memory=False).dropna(subset=[CONFIG["target"]])
holdout = pd.read_csv(CONFIG["holdout_path"], low_memory=False)
test = pd.read_csv(CONFIG["test_path"], low_memory=False)
target, id_col = CONFIG["target"], CONFIG["id_column"]  # id_col may be None
feats = [c for c in train.columns if c not in {target, id_col}]
cat_cols = [c for c in feats if train[c].dtype == "object" or str(train[c].dtype) == "string"]

X, y = train[feats], train[target]
stratify = y if CONFIG["problem_type"] != "regression" else None
try:
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=stratify,
    )
except ValueError:
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, random_state=42)

is_reg = CONFIG["problem_type"] == "regression"
Model = CatBoostRegressor if is_reg else CatBoostClassifier
loss = "RMSE" if is_reg else ("Logloss" if CONFIG["problem_type"] == "binary" else "MultiClass")
model = Model(
    loss_function=loss,
    iterations=iterations,
    learning_rate=0.05,
    random_seed=42,
    thread_count=-1,
    allow_writing_files=False,
)
model.fit(
    Pool(X_tr, y_tr, cat_features=cat_cols),
    eval_set=Pool(X_va, y_va, cat_features=cat_cols),
    early_stopping_rounds=100,
    verbose=100,
)

value_cols = [c for c in CONFIG["submission_columns"] if c != id_col]

def write_preds(src_df: pd.DataFrame, dst: str):
    Xh = src_df[feats]
    out = pd.DataFrame()
    if id_col:  # copy id only when present; never invent one
        out[id_col] = src_df[id_col].to_numpy()
    if CONFIG.get("needs_proba"):
        proba = pd.DataFrame(model.predict_proba(Xh), columns=list(model.classes_))
        lookup = {str(c): c for c in proba.columns}
        if len(value_cols) == 1:
            out[value_cols[0]] = proba[lookup[str(CONFIG["positive_class"])]].to_numpy()
        else:
            for col in value_cols:
                out[col] = proba[lookup[str(col)]].to_numpy()
    else:
        out[value_cols[0]] = np.asarray(model.predict(Xh)).reshape(-1)
    out[CONFIG["submission_columns"]].to_csv(dst, index=False)
    assert len(out) == len(src_df)

write_preds(holdout, CONFIG["holdout_output"])
write_preds(test, CONFIG["test_output"])
print("DONE")
```
""",
    },
    {
        "id": "ml-imbalance-proba",
        "title": "Class Imbalance and Probability Outputs",
        "summary": (
            "Class weights / AutoClassWeights for imbalanced classification and aligning "
            "predict_proba columns with CONFIG positive_class or classes; id_column may be null."
        ),
        "content": """# Class Imbalance and Probability Outputs

```python
from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

model = CatBoostClassifier(
    loss_function="Logloss" if CONFIG["problem_type"] == "binary" else "MultiClass",
    auto_class_weights="Balanced",  # or compute sample_weight from y value_counts
    iterations=3000,
    random_seed=42,
    allow_writing_files=False,
)

# After fit — assemble a row-aligned frame; id_column may be null
id_col = CONFIG["id_column"]
value_cols = [c for c in CONFIG["submission_columns"] if c != id_col]
out = pd.DataFrame()
if id_col:
    out[id_col] = holdout[id_col].to_numpy()

if CONFIG.get("needs_proba"):
    proba = pd.DataFrame(model.predict_proba(X_holdout), columns=list(model.classes_))
    lookup = {str(c): c for c in proba.columns}
    if len(value_cols) == 1:
        out[value_cols[0]] = proba[lookup[str(CONFIG["positive_class"])]].to_numpy()
    else:
        for col in value_cols:
            out[col] = proba[lookup[str(col)]].to_numpy()
else:
    out[value_cols[0]] = np.asarray(model.predict(X_holdout)).reshape(-1)

out = out[CONFIG["submission_columns"]]
```

Do not invent label strings: predictions must match values seen in the training target.
Never invent an id column when CONFIG["id_column"] is null.
""",
    },
]
