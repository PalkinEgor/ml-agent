"""Insurance candidate: a fixed AutoGluon script that follows the same contract as generated code.

It runs without the LLM, so a valid submission exists even if every LLM step fails.
"""

SCRIPT = r'''"""Fixed AutoGluon baseline (no LLM)."""
import json
import sys

import pandas as pd
from autogluon.tabular import TabularPredictor


def main():
    cfg = json.load(open(sys.argv[1]))
    target, id_col = cfg["target"], cfg["id_column"]
    train = pd.read_csv(cfg["train_path"], low_memory=False)
    train = train[train[target].notna()]
    drop = [c for c in [id_col] if c and c in train.columns]
    predictor = TabularPredictor(
        label=target,
        problem_type=cfg["problem_type"],
        eval_metric=cfg["eval_metric"],
        path=cfg["model_dir"],
        verbosity=2,
    ).fit(train.drop(columns=drop), time_limit=cfg["time_limit"], presets=cfg.get("presets", "good_quality"))

    value_cols = [c for c in cfg["submission_columns"] if c != id_col]
    for src, dst in ((cfg["holdout_path"], cfg["holdout_output"]), (cfg["test_path"], cfg["test_output"])):
        frame = pd.read_csv(src, low_memory=False)
        features = frame.drop(columns=[c for c in drop if c in frame.columns])
        out = pd.DataFrame()
        if id_col:
            out[id_col] = frame[id_col].values
        if cfg["needs_proba"]:
            proba = predictor.predict_proba(features)
            if len(value_cols) == 1:
                out[value_cols[0]] = proba[cfg["positive_class"]].values
            else:
                lookup = {str(c): c for c in proba.columns}
                for col in value_cols:
                    out[col] = proba[lookup[str(col)]].values
        else:
            out[value_cols[0]] = predictor.predict(features).values
        out[cfg["submission_columns"]].to_csv(dst, index=False)
        assert len(out) == len(frame)
    print("DONE")


if __name__ == "__main__":
    main()
'''
