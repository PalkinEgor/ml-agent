"""Library registry: what the tool selector can pick and the coding tips for each choice.

Idea from MLZero's tools_registry; tips rewritten for the versions pinned in requirements.txt.
"""

from __future__ import annotations

import mlz_docs
import mlz_docs_extra

TOOLS: dict[str, dict] = {
    "autogluon.tabular": {
        "version": "1.3.1",
        "description": (
            "AutoGluon Tabular: AutoML for tabular data (classification and regression). Trains and "
            "stacks LightGBM, CatBoost, XGBoost, random forests, neural nets with internal validation. "
            "Strongest default for CSV tables with numeric and categorical columns."
        ),
        "special_features": [
            "best default for medium/large tabular CSV",
            "handles mixed numeric + categorical columns",
            "built-in class balancing (sample_weight=balance_weight)",
            "predict_proba for metrics that need probabilities",
            "time_limit-aware fit; internal validation (no manual holdout)",
            "heavier RAM/CPU than FLAML",
        ],
        "tips": [
            'Use presets="best_quality" (bagging + multi-layer stacking). Presets available in 1.3.1: '
            "best_quality, high_quality, good_quality, medium_quality. Do NOT use \"extreme\" or "
            '"experimental_quality": they need pretrained foundation models, which are not available.',
            "Pass the whole training file to fit(). Do NOT split a validation set yourself and do NOT "
            "pass tuning_data: AutoGluon validates internally, and the harness keeps its own holdout.",
            'Always pass label=CONFIG["target"], problem_type=CONFIG["problem_type"], '
            'eval_metric=CONFIG["eval_metric"], path=CONFIG["model_dir"] to TabularPredictor and '
            'time_limit=CONFIG["time_limit"] to fit().',
            "Drop the id column from the features before fit(); keep it to build the output files.",
            "IMPORTANT: the DataFrame passed to fit() MUST still contain the target column: "
            "TabularPredictor(label=...) finds the target inside it. Never drop the target before fit(). "
            "Drop it only from frames you pass to predict().",
            "Do not use hyperparameter_tune_kwargs, num_gpus or custom model classes.",
            'sample_weight="balance_weight" (class weights) is an argument of TabularPredictor(...), not of fit().',
            'If CONFIG["needs_proba"] is true, write probabilities from predictor.predict_proba(): for '
            'binary tasks the column for CONFIG["positive_class"], for multiclass one column per class.',
            "Feature engineering is optional. If you add features, apply the same function to train, "
            "holdout and test frames.",
        ],
        "docs": mlz_docs.TUTORIALS,
    },
    "flaml": {
        "version": "2.3.6",
        "description": (
            "FLAML AutoML: fast, budget-aware search over LightGBM, XGBoost, CatBoost, random forest, "
            "extra trees for classification and regression. Lighter than AutoGluon, no stacking."
        ),
        "special_features": [
            "strong when the wall-clock / LLM budget is tight",
            "lighter memory footprint than AutoGluon stacking",
            "explicit time_budget search over boosting trees",
            "needs manual categorical dtype handling",
            "no multi-layer stacking ensemble",
        ],
        "tips": [
            'from flaml import AutoML; automl = AutoML(); automl.fit(X_train=X, y_train=y, task=..., '
            'metric=..., time_budget=CONFIG["time_limit"], n_jobs=-1, verbose=1)',
            'task is "classification" or "regression". FLAML metric names: rmse, mae, mse, r2, mape, '
            "accuracy, macro_f1, micro_f1, f1, roc_auc, roc_auc_ovr, log_loss.",
            "Convert object (string) columns to pandas 'category' dtype in train, holdout and test with "
            "the same categories before fitting.",
            "Drop the id column from the features; keep it to build the output files.",
            "Do NOT call automl.save_model(...): AutoML has no such method (AttributeError). After fit, "
            "predict immediately and write the CSV outputs. Optional: automl.save(path) or joblib.dump, "
            "but saving is unnecessary for this harness.",
            "Do not leave model_dir empty on purpose beyond optional save; predictions must be written "
            "in the same process as fit.",
        ],
        "docs": mlz_docs_extra.FLAML_TUTORIALS,
    },
    "machine learning": {
        "version": "-",
        "description": (
            "General machine learning with scikit-learn, LightGBM, CatBoost, XGBoost written by hand. "
            "Use only if the AutoML libraries cannot handle the task."
        ),
        "special_features": [
            "full manual control (class weights, custom CV, leakage checks)",
            "useful for severe imbalance or unusual metrics",
            "more coding risk / more debugging iterations",
            "no AutoML search unless you implement it",
        ],
        "tips": [
            "Prefer CatBoost or LightGBM for tabular data; handle categorical columns explicitly.",
            "Use early stopping on an internal split of the training file and keep the total run under "
            'CONFIG["time_limit"] seconds.',
            "Drop the id column from the features; keep it to build the output files.",
        ],
        "docs": mlz_docs_extra.ML_TUTORIALS,
    },
}

DEFAULT_TOOL = "autogluon.tabular"
# Fallback tutorial picks when the reranker fails (per tool; unknown ids are skipped).
DEFAULT_DOCS = ["tabular-quick-start", "tabular-indepth"]
DEFAULT_DOCS_BY_TOOL: dict[str, list[str]] = {
    "autogluon.tabular": DEFAULT_DOCS,
    "flaml": ["flaml-quick-start", "flaml-categoricals"],
    "machine learning": ["ml-boosting-tabular", "ml-imbalance-proba"],
}

# Rule-based ranking when the LLM tool selector fails (tabular hackathon default).
FALLBACK_RANKING = [DEFAULT_TOOL, "flaml", "machine learning"]


def tools_info() -> str:
    blocks = []
    for name, info in TOOLS.items():
        features = info.get("special_features") or []
        feat_lines = "\n".join(f"  - {f}" for f in features)
        blocks.append(
            f"Library: {name}\nVersion: {info['version']}\nDescription: {info['description']}\n"
            f"Special features:\n{feat_lines or '  - (none listed)'}"
        )
    return "\n\n".join(blocks)


def docs_for(tool: str) -> list[dict]:
    return TOOLS.get(tool, {}).get("docs", [])


def tips_for(tool: str) -> str:
    return "\n".join(f"- {tip}" for tip in TOOLS[tool]["tips"])
