"""Paired bootstrap: is candidate B really better than A on the same rows, or is it noise?

Both candidates' predictions for the same rows are resampled together (rows drawn with
replacement); the share of resamples where B beats A is the "win rate". A change is accepted when
the win rate reaches the significance level (e.g. 0.9). Metrics on labels and regression values are
vectorized (confusion counts via np.bincount), so 1000 rounds take well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlz_data import TaskSpec, _label_key, score

LABEL_METRICS = ("accuracy", "balanced_accuracy", "f1", "f1_macro", "f1_weighted")
VALUE_METRICS = ("rmse", "mse", "mae", "mape", "r2")


@dataclass
class Comparison:
    old: float
    new: float
    delta: float  # improvement of new over old, positive = better whatever the metric direction
    delta_std: float
    win_rate: float  # share of resamples where new beats old (ties count half)

    @property
    def z(self) -> float:
        return self.delta / self.delta_std if self.delta_std > 0 else (np.inf if self.delta > 0 else 0.0)

    def text(self, metric: str) -> str:
        return f"{metric} {self.old:.5f} -> {self.new:.5f} (delta {self.delta:+.5f}, {self.z:+.1f} sd, wins {self.win_rate:.0%})"


def compare(
    spec: TaskSpec,
    y_true: pd.Series,
    pred_old: pd.DataFrame,
    pred_new: pd.DataFrame,
    *,
    rounds: int = 1000,
    seed: int = 0,
) -> Comparison:
    y_true = y_true.reset_index(drop=True)
    pred_old, pred_new = pred_old.reset_index(drop=True), pred_new.reset_index(drop=True)
    sign = 1.0 if spec.higher_is_better else -1.0
    old, new = score(pred_old, y_true, spec), score(pred_new, y_true, spec)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    if spec.metric in VALUE_METRICS and spec.problem_type == "regression":
        deltas = _value_deltas(spec.metric, y_true, pred_old[spec.value_column], pred_new[spec.value_column], rng, rounds)
    elif spec.metric in LABEL_METRICS:
        deltas = _label_deltas(spec, y_true, pred_old[spec.value_column], pred_new[spec.value_column], rng, rounds)
    else:  # probability metrics: plain loop with sklearn, fewer rounds
        rounds = min(rounds, 200)
        deltas = np.empty(rounds)
        for i in range(rounds):
            idx = rng.integers(0, n, n)
            deltas[i] = score(pred_new.iloc[idx], y_true.iloc[idx], spec) - score(pred_old.iloc[idx], y_true.iloc[idx], spec)
    deltas = sign * deltas
    win = float(np.mean(deltas > 0) + 0.5 * np.mean(deltas == 0))
    return Comparison(old=old, new=new, delta=sign * (new - old), delta_std=float(np.std(deltas)), win_rate=win)


def _value_deltas(metric, y_true, a, b, rng, rounds, batch: int = 100) -> np.ndarray:
    y, a, b = (np.asarray(v, dtype=float) for v in (y_true, a, b))
    n, out = len(y), []
    for start in range(0, rounds, batch):
        idx = rng.integers(0, n, (min(batch, rounds - start), n))
        out.append(_value_metric(metric, y[idx], b[idx]) - _value_metric(metric, y[idx], a[idx]))
    return np.concatenate(out)


def _value_metric(metric: str, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    err = y - p
    if metric == "rmse":
        return np.sqrt(np.mean(err**2, axis=1))
    if metric == "mse":
        return np.mean(err**2, axis=1)
    if metric == "mae":
        return np.mean(np.abs(err), axis=1)
    if metric == "mape":
        return np.mean(np.abs(err) / np.maximum(np.abs(y), np.finfo(float).eps), axis=1)
    ss_res = np.sum(err**2, axis=1)
    ss_tot = np.sum((y - y.mean(axis=1, keepdims=True)) ** 2, axis=1)
    return 1 - ss_res / np.where(ss_tot == 0, 1, ss_tot)


def _label_deltas(spec: TaskSpec, y_true, a, b, rng, rounds) -> np.ndarray:
    keys = sorted({_label_key(v) for v in pd.concat([y_true, a, b])})
    code = {k: i for i, k in enumerate(keys)}
    y, pa, pb = (np.array([code[_label_key(v)] for v in s]) for s in (y_true, a, b))
    k, n = len(keys), len(y)
    positive = code.get(_label_key(spec.positive_class)) if spec.positive_class is not None else None
    out = np.empty(rounds)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        yi = y[idx]
        out[i] = _label_metric(spec.metric, yi, pb[idx], k, positive) - _label_metric(spec.metric, yi, pa[idx], k, positive)
    return out


def _label_metric(metric: str, y: np.ndarray, p: np.ndarray, k: int, positive: int | None) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)  # rows: true, columns: predicted
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    if metric == "accuracy":
        return tp.sum() / len(y)
    if metric == "balanced_accuracy":
        present = support > 0
        return float(np.mean(tp[present] / support[present]))
    denom = support + predicted  # = 2tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    if metric == "f1":
        return float(f1[positive]) if positive is not None else float(f1.mean())
    if metric == "f1_weighted":
        return float(np.sum(f1 * support) / max(1, support.sum()))
    present = (support + predicted) > 0  # sklearn averages over labels seen in y_true or y_pred
    return float(f1[present].mean())
