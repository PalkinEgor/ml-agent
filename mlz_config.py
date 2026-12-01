"""Run settings. Every value can be overridden by an environment variable of the same name."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields


def _env(name: str, default, cast):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return cast(raw)


@dataclass(frozen=True)
class Settings:
    # Wall-clock budget of one run (one task). The platform allows 3 h per task; 10 min stay
    # unused as a margin for startup and overruns.
    MLZ_TIME_BUDGET_SEC: float = 170 * 60
    # Kept free at the end so submission.csv is final before the platform kills us.
    MLZ_FINAL_RESERVE_SEC: float = 10 * 60

    # Insurance candidate: fixed AutoGluon script started at once, without the LLM.
    # On a 3 h task give it a solid high_quality fit so we never finish below a strong baseline.
    MLZ_FALLBACK_TIME_LIMIT_SEC: float = 15 * 60
    MLZ_FALLBACK_PRESETS: str = "high_quality"

    # Every experiment (first solution, feature confirmation, each hypothesis) gets the same
    # AutoGluon time limit, so they are compared fairly on the same holdout.
    MLZ_EXP_TIME_LIMIT_SEC: float = 12 * 60
    # A change is accepted only if it beats the best in this share of paired bootstrap resamples.
    MLZ_SIGNIFICANCE: float = 0.9
    # Feature confirm is cheaper to accept: last run dropped a +1.3pp holdout gain at 76% wins.
    MLZ_FEATURE_CONFIRM_SIGNIFICANCE: float = 0.75
    MLZ_BOOTSTRAP_ROUNDS: int = 1000

    # Phase 2, features one by one (CAAFE): keep short so drafts/hypotheses still run on 3 h.
    MLZ_FEATURE_PHASE_MAX_SEC: float = 12 * 60
    MLZ_FEATURE_PATIENCE: int = 5  # stop after this many rejected proposals in a row
    MLZ_FEATURE_MAX_PROPOSALS: int = 20
    MLZ_FEATURE_EVAL_ROWS: int = 40000
    MLZ_FEATURE_FOLDS: int = 3
    # Share of the post-FINISH window reserved for CAAFE (rest → drafts + hypotheses).
    MLZ_FEATURE_WINDOW_SHARE: float = 0.15

    # After the first FINISH: AIDE-style alternative roots before polishing the best (0 = off).
    MLZ_DRAFT_DIVERSITY: int = 1
    # Extra draft waves while continuous improve still has time (0 = only the first wave).
    MLZ_DRAFT_WAVES: int = 2

    # Phase 3, hypotheses by category. Cap is high: wall-clock until final_start is the real stop.
    MLZ_MAX_HYPOTHESES: int = 80
    MLZ_HYPOTHESIS_FIXES: int = 2  # debug attempts per failed hypothesis
    # Keep searching / improving until the reserved final block (do not exit after first OK).
    MLZ_CONTINUOUS_IMPROVE: bool = True

    # Phase 4, the winner retrained on train + holdout (anchored near the deadline).
    MLZ_FINAL_FIT_SEC: float = 40 * 60
    MLZ_FINAL_SHARE: float = 0.28  # share of the full usable budget reserved for final retrain
    # Extra wall-clock reserved around the final fit (load/predict/write).
    MLZ_FINAL_SLACK_SEC: float = 240

    # Coding loop: more iterations when continuous improve is on (time still gates).
    MLZ_MAX_ITERATIONS: int = 12
    MLZ_MIN_FIT_SEC: float = 3 * 60
    MLZ_MAX_FIT_SEC: float = 90 * 60
    MLZ_SMOKE_TIME_LIMIT_SEC: float = 90
    MLZ_SMOKE_TRAIN_ROWS: int = 2500
    MLZ_SMOKE_EVAL_ROWS: int = 400

    # Harness-owned validation.
    MLZ_HOLDOUT_FRACTION: float = 0.2
    MLZ_SEED: int = 42

    # Semantic memory: tutorials picked per iteration and their total size in the coder prompt.
    MLZ_MAX_TUTORIALS: int = 3
    MLZ_MAX_TUTORIAL_CHARS: int = 24000

    # LLM.
    MLZ_LLM_TIMEOUT_SEC: float = 300
    MLZ_LLM_MAX_TOKENS: int = 16000
    MLZ_LLM_MAX_CALLS: int = 400  # continuous improve on a 3 h task
    MLZ_LLM_TEMPERATURE: float = 0.2
    # Qwen3.8 is a reasoning model: unbounded thinking can eat the whole max_tokens budget.
    # "" sends no reasoning parameter at all.
    MLZ_LLM_REASONING_EFFORT: str = "low"

    # Perception (paper B.1.1): max unique folder names kept before abstracting with '*'.
    MLZ_FILE_GROUP_DELTA: int = 5

    # Debug: stop after a named phase ("perception"). Empty = full run.
    MLZ_STOP_AFTER: str = ""


def _as_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    values = {}
    for f in fields(Settings):
        cast = _as_bool if f.default is True or f.default is False else type(f.default)
        values[f.name] = _env(f.name, f.default, cast)
    return Settings(**values)
