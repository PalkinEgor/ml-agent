"""Prompts and reply schemas of the agents.

Adapted from MLZero (autogluon/autogluon-assistant, Apache-2.0): python_reader, task_descriptor,
tool_selector, reranker, python_coder, error_analyzer and executer prompts. Changes: JSON replies
validated by pydantic instead of free-text markers, and a fixed execution contract owned by our harness.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from mlz_data import METRICS, PROBLEM_TYPES

# ---------------------------------------------------------------- schemas


class TaskInfo(BaseModel):
    target_column: str
    id_column: str | None = None
    problem_type: Literal[PROBLEM_TYPES]
    metric: Literal[tuple(METRICS)]
    evidence: dict[str, str] = Field(
        default_factory=dict,
        description="For target_column, id_column, problem_type and metric: the task.md line or data fact behind the choice",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Short modelling notes only; the full task narrative comes from B.1.2 task perception",
    )


class Clarification(BaseModel):
    field: Literal["target_column", "id_column", "problem_type", "metric"]
    value: str | None = Field(description="Final value; null only for id_column when there is no id")
    quote: str = Field(description="Exact line of task.md, or the data fact, that decides it")
    reason: str


class ClarificationReply(BaseModel):
    answers: list[Clarification] = Field(min_length=1)


class ToolRanking(BaseModel):
    explanation: str
    ranked_libraries: list[str] = Field(min_length=1)


class DocSelection(BaseModel):
    selected: list[int] = Field(description="Numbers of the chosen tutorials, most relevant first")


class ErrorAnalysis(BaseModel):
    error_summary: str = Field(description="Root cause in 1-3 sentences")
    suggested_fix: str = Field(description="Specific fix directions in 1-3 sentences, no code")


class ExecuterDecision(BaseModel):
    """B.4.2: FINISH = accept the run; FIX = send the coder another iteration."""

    decision: Literal["FINISH", "FIX"]
    error_summary: str = Field(
        description="Brief issues if FIX, or the word None if FINISH / no issues"
    )


class DescriptionFiles(BaseModel):
    files: list[str] = Field(
        description="Relative paths of description / README / task-definition files under the task folder"
    )
    explanation: str = Field(description="Why these files were chosen as task documentation")


class TaskPerceptionOut(BaseModel):
    objective: str = Field(description="Core data science objective")
    requirements: str = Field(description="Requirements for the solution / outputs")
    constraints: str = Field(description="Constraints (time, leakage, imbalance, units, ...)")
    data_sources: str = Field(description="What input data is provided and how it is laid out")
    success_metrics: str = Field(description="How success is measured / evaluation metric")
    description: str = Field(description="Single coherent paragraph summarizing the task for later agents")
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- perception


def reader_prompt(file_path: str, file_size_mb: float, max_chars: int) -> str:
    return f"""Generate Python code to read and analyze the file: "{file_path}"

File Size: {file_size_mb:.2f} MB

Your code should:
1. Import all modules used (e.g. import os).
2. Use appropriate libraries based on file type (pandas for tabular data, etc.)
3. For tabular files (csv, excel, parquet, etc.):
    - Display the shape and the column names. If there are more than 20 columns, only display the first and last 10.
    - Show first 2-3 rows with truncated cell content (50 chars).
    - Do not show an additional index column if it's not in the original table
    - If the file cannot be opened as a table, treat it as a text file
4. For text files:
    - Display the first lines (up to {max_chars} characters)
5. For binary or other files, provide only the most basic information.
6. Keep the total output under {max_chars} characters

Return ONLY the Python code in a single ```python block, no explanations. The code must be self-contained."""


def description_files_prompt(data_prompt: str, candidates: list[str], task_dir: str) -> str:
    listing = "\n".join(f"- {p}" for p in candidates) or "(none)"
    return f"""You are the MLZero task-perception agent (paper §B.1.2, phase 1).
From the perceived data context and the candidate paths, identify which files are task
description / documentation files (README, task definition, data dictionary text, schema notes).

Task directory: {task_dir}

### Perceived data context (from file grouping + readers)
{data_prompt[:12000]}

### Candidate paths under the task directory
{listing}

Return the relative paths that document the task (not raw train/test feature tables).
Prefer task.md / README / dictionary-style docs when present. Explain briefly."""


def task_perception_prompt(data_prompt: str, analysis: str, file_contents: str) -> str:
    return f"""You are the MLZero task-perception agent (paper §B.1.2, phase 2).
Using the perceived data context, the previous analysis of description files, and the contents
of those files, write a structured understanding of the ML task.
Do not invent facts that are not supported by the inputs.

### Previous analysis (which description files and why)
{analysis}

### Description file contents
{file_contents[:20000]}

### Perceived data context
{data_prompt[:10000]}

Fill objective, requirements, constraints, data_sources, success_metrics, a coherent description
paragraph for later coding agents, and short notes."""


def task_descriptor_prompt(task_md: str, data_prompt: str, dictionary: str, evidence: str) -> str:
    return f"""You extract STRUCTURED harness fields only. The full natural-language task description was
already produced by task perception (B.1.2) — do NOT rewrite it. Do not add assumptions.

Decide: problem_type, target_column, id_column, evaluation metric.

### Task statement (task.md)
{task_md[:16000]}

### Data structure
(The example rows may not be representative; do not infer statistics from them.)
{data_prompt[:12000]}

### Data dictionary
{dictionary[:8000] or "(none)"}

### Facts extracted from the files by code
These are hints, not answers: the rule-based reading can be wrong. Decide yourself from the task
statement and the data, and say why.
{evidence}

Field rules:
- target_column / id_column: exact column names from the data (id_column null if there is none).
- problem_type: "binary", "multiclass" or "regression".
- metric: the metric the task is SCORED with, one of {list(METRICS)}. If several metrics are
  mentioned, pick the main / primary one, not the auxiliary ones.
  Macro F1 is "f1_macro", weighted F1 is "f1_weighted", RMSE is "rmse".
- evidence: for each of target_column, id_column, problem_type, metric — the exact task.md line or
  the data fact behind your choice.
- notes: short modelling facts only (class imbalance, leakage, units, ...), not a task rewrite."""


def clarification_prompt(task_md: str, evidence: str, conflicts: list[dict]) -> str:
    blocks = "\n\n".join(
        f"""#### {c['field']}
Rule-based parser: {c['rules_value']!r} — evidence: {c['rules_evidence']}
Your previous answer: {c['llm_value']!r} — your evidence: {c['llm_evidence'] or '(none given)'}
Allowed values: {c['allowed']}"""
        for c in conflicts
    )
    return f"""You and a rule-based parser of the files disagree about some settings of this ML task.
Look at the task statement and the facts again and give the final value for EACH field below.
You may keep your answer or take the parser's one; the correct value matters, not who said it.

### Task statement (task.md)
{task_md[:16000]}

### Facts extracted from the files by code
{evidence}

### Disagreements
{blocks}

For every field return one entry in "answers": the final value, the exact quote of the task.md
line (or the data fact) that decides it, and a short reason."""


def tool_selector_prompt(task_description: str, data_prompt: str, tools_info: str) -> str:
    return f"""You are the MLZero library-selection agent (paper §B.1.3).
Rank the most appropriate ML libraries for this task given the task description and perceived data.

### Task Description
{task_description}

### Data Information
{data_prompt[:8000]}

### Available ML Libraries
{tools_info}

Rank the libraries from the most to the least suitable for this task. Library names must be written
exactly as listed. In "explanation", briefly compare their strengths for this task."""


def reranker_prompt(task_description: str, data_prompt: str, errors: str, tutorials: list[dict], k: int) -> str:
    listing = "\n".join(
        f"{i + 1}. Title: {t['title']}\n   Summary: {t['summary'] or '(no summary)'}" for i, t in enumerate(tutorials)
    )
    return f"""Given the context and the list of tutorials with their summaries, select up to {k} tutorials that
help most with writing working code for this task. Consider how well each title and summary match the
task, the data and any errors.

### Task Description
{task_description}

### Data Structures
{data_prompt[:6000]}

### Previous Error Analysis
{errors or "(none)"}

### Available Tutorials
{listing}

"selected" holds the tutorial numbers (1-based), most relevant first, at most {k}."""


# ---------------------------------------------------------------- coder


CONTRACT = """### Execution contract (mandatory)
The script is run as `python <script>.py config.json` and must read its settings with:
    CONFIG = json.load(open(sys.argv[1]))
CONFIG keys:
- train_path: CSV with the features AND the target column
- holdout_path: CSV with the same features but WITHOUT the target (the harness scores these predictions)
- test_path: CSV to predict for the final submission
- holdout_output, test_output: paths of the two prediction files to write
- model_dir: folder for model artifacts
- target, id_column (may be null), problem_type, eval_metric (AutoGluon name), metric,
  needs_proba, positive_class, classes
- submission_columns: exact column names and order of BOTH prediction files
- time_limit: seconds available for training
The harness may first run the script on a small sample with a short time_limit; the code must not
depend on the data size.

Output files:
- holdout_output has one row per row of holdout_path, test_output one row per row of test_path,
  in the same order. Never drop, sort or deduplicate input rows.
- Columns exactly CONFIG["submission_columns"], written with index=False. The id column (if any) is
  copied from the input file. No missing or infinite values.
- Classification without needs_proba: predicted labels exactly as they appear in the training target.
- Use only paths from CONFIG; write files only into model_dir and the two output paths."""


def coder_prompt(
    *,
    tool: str,
    tips: str,
    task_description: str,
    data_prompt: str,
    spec_summary: str,
    errors: str,
    previous_code: str | None,
    tutorials: str,
    cpu_count: int,
    improve_code: str | None = None,
    hypothesis: str | None = None,
    diversity_note: str | None = None,
) -> str:
    debug = ""
    if diversity_note:
        debug = f"""
### Alternative draft (diversity)
{diversity_note}
Write a COMPLETE new script from scratch for library {tool}. Do not copy the existing best script.
"""
    if improve_code:
        debug += f"""
### Code to Improve (current best script)
```python
{improve_code}
```
Apply ONLY this change and keep everything else as it is:
{hypothesis}
"""
    if previous_code:
        debug += f"""
### Previous Code to Debug
```python
{previous_code}
```
Fix the errors in the code above. Make the minimal changes needed to fix the issues.
"""
    return f"""As an MLZero coding agent, write ONE complete Python script that uses {tool} to train a model and make
predictions for the task below.

{CONTRACT}

### Coding rules
1. Data preprocessing: remove training rows without a valid target (training data ONLY). Remove the id
   column from the features. Keep holdout and test rows untouched.
2. Model training: use {tool} with parameters suited to the task and CONFIG["time_limit"].
3. Prediction: predict the ENTIRE holdout and test files and write both output files as specified.
4. At the end, assert that each output file has the right number of rows, exactly the required columns
   and no missing values, then print "DONE".
5. Wrap the code in `if __name__ == "__main__":`. Do not hide errors: no try/except unless you re-raise.
6. Do not install packages and do not use the internet. Available: pandas, numpy, scikit-learn,
   autogluon.tabular 1.3.1, flaml, lightgbm, catboost, xgboost. Machine: {cpu_count} CPUs, no GPU.
7. Add a short docstring and print brief progress messages.

### Library tips ({tool})
{tips}

### Task Description
{task_description}

### Fixed task settings (also in CONFIG)
{spec_summary}

### Data Structure
{data_prompt[:10000]}

### Previous Errors
These errors were seen in earlier attempts. Use them to avoid the same mistakes.
{errors or "(none)"}
{debug}
### Tutorials for Reference
{tutorials or "(none)"}

Reply with the complete script in a single ```python code block."""


def error_analyzer_prompt(
    *, error_message: str, task_description: str, data_prompt: str, code: str, tutorials: str
) -> str:
    return f"""Analyze why the Python script below failed and how to fix it.

### Error Message
{error_message}

### Task Description
{task_description}

### Data Structures
{data_prompt[:6000]}

### Python Code
```python
{code}
```

### Execution contract the code must follow
{CONTRACT}

### Relevant Tutorials
{tutorials[:8000] or "(none)"}

"error_summary": the technical root cause in 1-3 sentences.
"suggested_fix": specific debugging directions in 1-3 sentences, without code."""


def executer_prompt(
    *,
    task_description: str,
    data_prompt: str,
    code: str,
    stdout: str,
    stderr: str,
    harness_notes: str,
) -> str:
    """B.4.2 Executer: decide FINISH vs FIX from execution logs (adapted from MLZero)."""
    return f"""You are an expert code evaluator (MLZero Executer). Analyze the execution results of the
Python script below and decide whether the run is done or needs another coding iteration.

### Task Description
{task_description}

### Data Structure
{data_prompt[:6000]}

### Execution contract the code must follow
{CONTRACT}

### Python Code
```python
{code[:12000]}
```

### Harness checks (deterministic; treat failures here as FIX)
{harness_notes or "(none)"}

### Standard Output (stdout)
{stdout[-8192:] or "(empty)"}

### Standard Error (stderr)
{stderr[-2048:] or "(empty)"}

Decide:
- FINISH — execution completed, outputs look valid for the task, no logical issues that require a rewrite.
- FIX — errors, invalid/missing outputs, contract violations, or clear logic/performance problems.

Even with exit code 0, choose FIX if logs show wrong columns, empty predictions, leakage, constant
predictions, crashed training that was swallowed, or other task failures.

"decision": FINISH or FIX.
"error_summary": brief informative summary if FIX, or "None" if FINISH."""


# ---------------------------------------------------------------- phase 2: features (CAAFE)


def feature_prompt(
    *, task_description: str, data_prompt: str, dictionary: str, target: str, accepted: list[str], tried: list[str]
) -> str:
    accepted_text = "\n\n".join(accepted) or "(none yet)"
    tried_text = "\n".join(f"- {t}" for t in tried) or "(none yet)"
    return f"""You are a data scientist doing feature engineering one feature at a time (CAAFE).
Propose ONE new feature that helps predict "{target}", using domain knowledge about the data.

### Task
{task_description}

### Data
{data_prompt[:8000]}

### Data dictionary
{dictionary[:5000] or "(none)"}

### Features already accepted (they are applied before yours)
{accepted_text}

### Proposals already tried and rejected
{tried_text}

Rules:
- Write a function `add_feature(df: pd.DataFrame) -> pd.DataFrame` that returns df with the new column
  added (you may also drop columns that are useless or harmful).
- The target column "{target}" and the id column are NOT in df. Do not use them.
- Compute the feature from each row's own values (arithmetic, ratios, differences, flags, fixed
  thresholds, string parsing). Do NOT use statistics over the whole frame (means, counts, ranks,
  groupby): train and test are transformed separately, so such features would not match.
- Handle missing values and division by zero (no inf values).
- Do not repeat a rejected idea. Import what you use (pandas as pd, numpy as np).
- The first line of the function must be a docstring: "<feature name>: <what it is>; <why it helps>".

Reply with the code in a single ```python block."""


# ---------------------------------------------------------------- phase 3: hypotheses


HYPOTHESIS_CATEGORIES = ("model", "tuning", "target_transform", "data_cleaning", "postprocessing", "ensemble")

CATEGORY_IDEAS = """Note: presets="best_quality" ALREADY uses bagging (num_bag_folds=8) and one stacking level
(num_stack_levels=1, checked by dynamic stacking); setting these to the same values changes nothing.
Excluding a model that is not in the final ensemble changes nothing either.
- model: change which models AutoGluon trains, e.g. excluded_model_types=["KNN", "NN_TORCH"] to give
  the time to stronger ones, num_stack_levels=2, num_bag_sets=2, or a different presets value.
- tuning: hyperparameters for selected families, e.g. hyperparameters={"GBM": [...], "CAT": {...},
  "XGB": {...}}; dynamic_stacking=False to save time for more models.
- target_transform (regression): train on log1p(target) for a skewed positive target and invert with
  expm1; clip extreme target outliers in the training data only.
- data_cleaning: drop near-constant, id-like or leaking columns; turn sentinel values (e.g. 0 meaning
  unknown) into NaN; remove duplicated training rows; fix wrong dtypes.
- postprocessing: class weights for macro / balanced metrics: sample_weight="balance_weight" is an
  argument of the TabularPredictor(...) constructor, NOT of fit(); for binary tasks
  predictor.calibrate_decision_threshold() after fit.
- ensemble: blend AutoGluon with a separately trained CatBoost or LightGBM model, or average two
  AutoGluon predictors trained with different settings, within the time limit."""


class Hypothesis(BaseModel):
    category: Literal[HYPOTHESIS_CATEGORIES]
    hypothesis: str = Field(description="ONE concrete change to the current best script")
    rationale: str = Field(description="Why it should improve the metric on this task")


def planner_prompt(
    *, task_description: str, data_prompt: str, spec_summary: str, best_code: str, best_score: str, history: str
) -> str:
    return f"""You lead an ML experiment loop: hypothesis -> experiment -> evaluation on a fixed holdout.
Propose the NEXT single change to the current best script that is most likely to improve the metric.

### Task
{task_description}

### Fixed task settings
{spec_summary}

### Data
{data_prompt[:6000]}

### Current best script (holdout {best_score})
```python
{best_code}
```

### Experiments so far (category | hypothesis | result | decision)
{history or "(none yet)"}

### Categories and example ideas
{CATEGORY_IDEAS}

Rules:
- ONE change that can be made by editing the script above; it will be trained with the same time
  limit as the best script and judged on the same holdout.
- Feature engineering is already done in an earlier phase: do not propose new features.
- Do not repeat an experiment from the list. Prefer categories that worked; after a failure in a
  category, try a different idea or category.
- Keep the execution contract (CONFIG paths, output files and columns) intact."""
