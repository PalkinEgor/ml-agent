"""MLZero-style agent for one task.

Flow (arXiv 2505.13941, linear variant):
  0. insurance: a fixed AutoGluon script starts in the background, no LLM involved;
  1. Perception module:
       B.1.1 file grouping + LLM readers for exemplars -> data prompt;
       B.1.2 find description files + NL task perception;
       B.1.3 ML library ranking from the registry;
  2. harness: agree structured TaskSpec against the data, then coding loop...
  3. coding loop, at most MLZ_MAX_ITERATIONS: pick tutorials (semantic memory) -> coder writes the
     script -> smoke run on a small sample -> full run -> harness checks preds/holdout -> Executer
     (B.4.2) decides FINISH or FIX from logs. On FIX the error analyzer summarizes (episodic memory)
     and the coder retries. With continuous improve, the loop keeps drafting while time remains;
     otherwise it stops at the first FINISH.
  4. post-FINISH: draft waves + CAAFE + hypotheses until the reserved final block, then retrain.
The best candidate by holdout score becomes submission.csv; the file is rewritten whenever a better
candidate appears, so a valid answer is on disk at any moment.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

import mlz_fallback
import mlz_prompts as prompts
import mlz_runner
import mlz_tools
from mlz_config import Settings
from mlz_data import (
    METRICS,
    PROBLEM_TYPES,
    SPEC_FIELDS,
    Split,
    Task,
    TaskSpec,
    build_spec,
    check_field,
    check_predictions,
    copy_sample_submission,
    default_value,
    emergency_submission,
    evidence_text,
    group_files,
    is_better,
    list_description_candidates,
    list_perception_files,
    load_task,
    make_smoke_split,
    make_split,
    pattern_label,
    profile_text,
    score,
    select_group_exemplars,
    task_inventory,
    write_split,
)
from mlz_llm import LLM, LLMError

log = logging.getLogger(__name__)

READER_MAX_CHARS = 1500
MAX_PERCEIVED_FILES = 24  # hard cap across all group exemplars


@dataclass
class Candidate:
    name: str
    folder: Path
    score: float | None = None
    status: str = "pending"
    detail: str = ""
    duration_sec: float = 0.0
    code: str = ""  # the script, so later phases can improve the best one

    @property
    def test_pred(self) -> Path:
        return self.folder / "test_pred.csv"

    @property
    def holdout_pred(self) -> Path:
        return self.folder / "holdout_pred.csv"


@dataclass
class State:
    task: Task
    settings: Settings
    work: Path
    deadline: float  # monotonic time by which submission.csv must be final
    split: Split | None = None
    smoke: Split | None = None
    data_paths: dict = field(default_factory=dict)
    smoke_paths: dict = field(default_factory=dict)
    llm: LLM | None = None
    data_prompt: str = ""
    task_description: str = ""  # final text for coder / tool selector (B.1.2, possibly merged)
    task_perception_text: str = ""  # raw B.1.2 narrative; must not be overwritten by agree_spec
    inventory: dict[str, list[str]] = field(default_factory=dict)  # shared B.1.1/B.1.2 listing
    tools: list[str] = field(default_factory=lambda: [mlz_tools.DEFAULT_TOOL])
    errors: list[str] = field(default_factory=list)  # episodic memory
    candidates: list[Candidate] = field(default_factory=list)
    best: Candidate | None = None
    features: list[str] = field(default_factory=list)  # accepted feature code (phase 2)
    history: list[dict] = field(default_factory=list)  # tried hypotheses (phase 3)
    final_from: str | None = None  # best script retrained on all data (phase 4)

    @property
    def spec(self) -> TaskSpec:
        return self.task.spec

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    @property
    def submission_path(self) -> Path:
        return self.task.task_dir / "submission.csv"

    def journal(self, event: str, text: str, **data) -> None:
        """Decision log: journal.md for people, journal.jsonl for scripts."""
        elapsed = self.settings.MLZ_TIME_BUDGET_SEC - self.settings.MLZ_FINAL_RESERVE_SEC - self.remaining()
        stamp = f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        with (self.work / "journal.md").open("a", encoding="utf-8") as f:
            f.write(f"- `{stamp}` **{event}** — {text}\n")
        record = {"t_sec": round(elapsed), "event": event, "text": text, **data}
        with (self.work / "journal.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        log.info("JOURNAL %s | %s", event, text)


# ---------------------------------------------------------------- entry point


def run(task_md: Path, settings: Settings) -> dict:
    started = time.monotonic()
    deadline = started + settings.MLZ_TIME_BUDGET_SEC - settings.MLZ_FINAL_RESERVE_SEC
    task_dir = task_md.resolve().parent
    work = task_dir / "mlz_work" / datetime.now().strftime("%Y%m%d_%H%M%S")
    work.mkdir(parents=True, exist_ok=True)
    _attach_file_log(work / "agent.log")
    log.info("work dir %s, budget %.0f min", work, settings.MLZ_TIME_BUDGET_SEC / 60)

    task = load_task(task_md)
    state = State(task=task, settings=settings, work=work, deadline=deadline, llm=LLM.from_env(settings, work / "llm"))
    if state.llm:
        state.llm.deadline = deadline
    if not state.submission_path.exists():
        copy_sample_submission(task_md)  # correctly shaped placeholder until something better exists
    (work / "journal.md").write_text(f"# Journal: {task_dir.name}\n\n", encoding="utf-8")
    state.journal(
        "start",
        f"files {', '.join(f'{k}={v.relative_to(task_dir)}' for k, v in task.files.items())}; "
        f"train {task.train.shape}, test {task.test.shape}; "
        f"LLM {'model ' + state.llm.model if state.llm else 'DISABLED'}; budget {settings.MLZ_TIME_BUDGET_SEC / 60:.0f} min",
    )
    state.journal(
        "spec_rules",
        "; ".join(f"{f}={task.rules[f]['value']} ({task.rules[f]['evidence']})" for f in SPEC_FIELDS),
    )
    if state.llm:
        problem = state.llm.probe()
        if problem:
            state.journal("llm_check", f"LLM NOT available ({problem[:300]}): the agent runs without it")
            state.llm = None
        else:
            state.journal("llm_check", f"ok: model={state.llm.model}, base_url={state.llm.client.base_url}, "
                          f"max_tokens={state.llm.max_tokens}, reasoning={state.llm.reasoning_effort or 'off'}")

    # Perception module (paper §3.1): B.1.1 → B.1.2 → structured agree → B.1.3 on final description.
    state.inventory = task_inventory(task_dir)
    if state.llm:
        try:
            state.data_prompt = _perceive(state)  # B.1.1
        except Exception as exc:  # noqa: BLE001 - perception is optional
            log.exception("B.1.1 perception failed")
            state.journal("perception", f"FAILED: {type(exc).__name__}: {str(exc)[:300]}")
        try:
            _task_perception(state)  # B.1.2
        except Exception as exc:  # noqa: BLE001
            log.exception("B.1.2 task perception failed")
            state.journal("task_perception", f"FAILED: {type(exc).__name__}: {str(exc)[:300]}")
            if not state.task_perception_text:
                state.task_perception_text = task.task_md[:4000]
                state.task_description = state.task_perception_text
    else:
        state.journal("perception", "skipped: no LLM")
        state.journal("task_perception", "skipped: no LLM")
        state.task_perception_text = task.task_md[:4000]
        state.task_description = state.task_perception_text

    try:
        spec = _agree_spec(state)
    except Exception as exc:  # noqa: BLE001 - the rules alone still give a spec
        log.exception("spec agreement failed")
        state.journal("spec_final", f"agreement FAILED ({type(exc).__name__}: {str(exc)[:200]}); rules-only spec")
        spec = task.spec
    if spec is not None:
        task.spec = spec
    _finalize_task_description(state)

    if state.llm:
        try:
            _select_tools(state)  # B.1.3 after final description
        except Exception as exc:  # noqa: BLE001
            log.exception("B.1.3 library selection failed")
            _apply_tool_fallback(state, f"FAILED: {type(exc).__name__}: {str(exc)[:300]}")
    else:
        _apply_tool_fallback(state, "skipped: no LLM")

    if settings.MLZ_STOP_AFTER.strip().lower() == "perception":
        return _stop_early(
            state,
            started,
            reason="MLZ_STOP_AFTER=perception (B.1.1+B.1.2+agree+B.1.3)",
            extra={
                "data_prompt_chars": len(state.data_prompt),
                "task_description_chars": len(state.task_description),
                "tools": state.tools,
                "spec": task.spec.to_dict() if task.spec else None,
            },
        )

    if task.spec is None:
        state.journal("final", "target column could not be determined: submission.csv is a copy of sample_submission")
        return {"task_dir": str(task_dir), "best": None, "error": "no target"}
    spec = task.spec

    split = make_split(task, settings.MLZ_HOLDOUT_FRACTION, settings.MLZ_SEED)
    smoke = make_smoke_split(split, spec, settings.MLZ_SMOKE_TRAIN_ROWS, settings.MLZ_SMOKE_EVAL_ROWS, settings.MLZ_SEED)
    state.split, state.smoke = split, smoke
    state.data_paths = write_split(split, work / "data")
    state.smoke_paths = write_split(smoke, work / "smoke_data")
    state.journal("holdout", f"{len(split.train)} train rows / {len(split.holdout)} holdout rows (harness-owned)")

    # Training time plus loading/prediction must fit well inside the budget.
    # Without the LLM the long training happens in the final run on all data, not here.
    fallback_limit = min(settings.MLZ_FALLBACK_TIME_LIMIT_SEC, 0.4 * state.remaining())
    fallback = _start_fixed(state, "fallback", fallback_limit, settings.MLZ_FALLBACK_PRESETS)
    state.journal("fallback_started", f"fixed AutoGluon script, presets={settings.MLZ_FALLBACK_PRESETS}, time_limit={fallback_limit:.0f}s")

    try:
        emergency_submission(task, state.submission_path)  # replaced by the first valid candidate
    except Exception as exc:  # noqa: BLE001 - the placeholder stays; candidates will replace it
        log.exception("emergency submission failed")
        state.journal("emergency", f"FAILED ({type(exc).__name__}: {str(exc)[:200]}); sample_submission placeholder stays")

    llm_success = False
    if state.llm:
        try:
            llm_success = _coding_loop(state, fallback)
        except Exception as exc:  # noqa: BLE001 - the fallback and the final run still follow
            log.exception("LLM pipeline stopped")
            state.errors.append(f"LLM pipeline stopped: {exc}")
            state.journal("llm_stopped", f"{type(exc).__name__}: {str(exc)[:500]}")

    _collect(state, fallback, block=True)

    import mlz_features
    import mlz_research

    planned_fit, final_start = mlz_research.plan_final(state)
    if llm_success and state.best is not None:
        window = final_start - time.monotonic()
        if window > 2 * settings.MLZ_EXP_TIME_LIMIT_SEC:
            try:
                # Short CAAFE first, then burn the rest of the window on drafts + hypotheses.
                features_until = time.monotonic() + min(
                    settings.MLZ_FEATURE_PHASE_MAX_SEC,
                    settings.MLZ_FEATURE_WINDOW_SHARE * max(0.0, window),
                )
                mlz_features.run_feature_phase(state, features_until)
                mlz_research.run_continuous_improve(state, final_start)
            except Exception as exc:  # noqa: BLE001 - improvement phases must never cost the final run
                log.exception("improvement phases stopped")
                state.journal("improvement_stopped", f"{type(exc).__name__}: {str(exc)[:300]}")
        else:
            state.journal("improvement_skipped", f"only {window / 60:.1f} min before the final run")
        final_fit = mlz_research.fit_for_remaining(state, planned_fit)
        if final_fit > 0:
            mlz_research.run_final(state, final_fit)
        else:
            state.journal("final_run", f"skipped: only {state.remaining() / 60:.1f} min left; best experiment stays")
    else:
        state.journal("final_fixed", "no working LLM script: the fixed AutoGluon script is retrained on all data")
        final_fit = mlz_research.fit_for_remaining(state, settings.MLZ_MAX_FIT_SEC) or settings.MLZ_MAX_FIT_SEC
        mlz_research.final_fixed(state, final_fit)

    if state.best is None:
        log.error("no valid candidate; submission.csv holds the emergency answer")
        state.journal("final", "NO valid candidate: submission.csv is the emergency answer (HistGradientBoosting/constant)")
    else:
        table = "; ".join(f"{c.name}: {c.status}" + (f" {c.score:.5f}" if c.score is not None else "") for c in state.candidates)
        source = f"{state.final_from} retrained on all data" if state.final_from else state.best.name
        best_score = f"{state.best.score:.5f}" if state.best.score is not None else "n/a"
        state.journal("final", f"submission.csv from {source} (holdout {state.spec.metric}={best_score}). Candidates: {table}")
    summary = {
        "task_dir": str(task_dir),
        "spec": state.spec.to_dict() | {"classes": [str(c) for c in state.spec.classes][:50]},
        "tools": state.tools,
        "best": state.best.name if state.best else None,
        "best_score": state.best.score if state.best else None,
        "final_run": state.final_from,
        "features": len(state.features),
        "hypotheses": state.history,
        "candidates": [
            {"name": c.name, "status": c.status, "score": c.score, "duration_sec": round(c.duration_sec), "detail": c.detail[:300]}
            for c in state.candidates
        ],
        "llm": state.llm.usage() if state.llm else None,
        "elapsed_min": round((time.monotonic() - started) / 60, 1),
    }
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log.info("summary: %s", json.dumps(summary, ensure_ascii=False, default=str))
    return summary


# ---------------------------------------------------------------- phase 1: initialization


def _stop_early(state: State, started: float, *, reason: str, extra: dict | None = None) -> dict:
    """Write summary and exit before later phases (debug / smoke of a single step)."""
    state.journal("stop_early", reason)
    summary = {
        "task_dir": str(state.task.task_dir),
        "stopped_after": reason,
        "data_prompt_chars": len(state.data_prompt),
        "llm": state.llm.usage() if state.llm else None,
        "elapsed_min": round((time.monotonic() - started) / 60, 1),
        **(extra or {}),
    }
    (state.work / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    log.info("stopped early: %s | %s", reason, json.dumps(summary, ensure_ascii=False, default=str))
    return summary


def _perceive(state: State) -> str:
    """Paper B.1.1: group files on disk, then LLM readers for group exemplars -> data prompt."""
    log.info("=== B.1.1 File Grouping + File Perception: start ===")
    task = state.task
    root = task.task_dir
    folder = state.work / "perception"
    folder.mkdir(exist_ok=True)
    delta = state.settings.MLZ_FILE_GROUP_DELTA
    if not state.inventory:
        state.inventory = task_inventory(root)
    log.info(
        "B.1.1 inventory: %d data files, %d doc candidates",
        len(state.inventory.get("data", [])),
        len(state.inventory.get("docs", [])),
    )

    all_files = list_perception_files(root)
    groups = group_files(all_files, root, delta=delta)
    # path -> (group label, group size)
    membership: dict[Path, tuple[str, int]] = {}
    exemplars: list[Path] = []
    group_lines = []
    for pattern, members in groups.items():
        chosen = select_group_exemplars(members, delta=delta)
        label = pattern_label(pattern)
        group_lines.append(
            f"- {label}: N={len(members)} files on disk; exemplars="
            + ", ".join(p.relative_to(root).as_posix() for p in chosen)
        )
        for path in members:
            membership[path.resolve()] = (label, len(members))
        exemplars.extend(chosen)

    # Prefer known harness CSVs early, then unique exemplars, hard-capped.
    known = [p.resolve() for p in task.files.values()]
    ordered: list[Path] = []
    for path in known + exemplars:
        if path not in ordered:
            ordered.append(path)
    files = ordered[:MAX_PERCEIVED_FILES]

    state.journal(
        "perception_start",
        f"B.1.1 grouping delta={delta}: {len(all_files)} files -> {len(groups)} groups, "
        f"reading {len(files)} exemplars",
    )
    for line in group_lines:
        log.info("perception group %s", line[2:] if line.startswith("- ") else line)

    sections = [
        f"Task folder: {root}",
        "Inventory (shared with task perception):",
        f"- data files ({len(state.inventory.get('data', []))}): {state.inventory.get('data', [])[:30]}",
        f"- description candidates ({len(state.inventory.get('docs', []))}): {state.inventory.get('docs', [])}",
        "",
        "File groups (pattern = folders + extension; '*' = abstracted level):",
        *group_lines,
        "",
        "Each block below is ONE exemplar; N is the full group size on disk.",
    ]

    plain_reads = []
    for i, path in enumerate(files):
        rel = path.relative_to(root)
        size_mb = path.stat().st_size / 2**20
        label, group_n = membership.get(path.resolve(), ("(ungrouped / harness file)", 1))
        content = None
        via = "pandas"
        try:
            log.info("perception [%d/%d] LLM reader for %s (%.2f MB)", i + 1, len(files), rel, size_mb)
            code = state.llm.ask_code(
                prompts.reader_prompt(str(path), size_mb, READER_MAX_CHARS), agent=f"reader_{i}"
            )
            script = folder / f"read_{i}.py"
            script.write_text(code, encoding="utf-8")
            result = mlz_runner.run(script, [], folder, 90, f"read_{i}")
            if result.ok and result.stdout.strip():
                content = result.stdout[:READER_MAX_CHARS]
                via = "LLM"
            else:
                reason = "empty stdout" if result.ok else f"exit={result.returncode}"
                log.warning(
                    "perception [%d/%d] reader script failed for %s (%s); pandas fallback",
                    i + 1, len(files), rel, reason,
                )
        except LLMError as exc:
            log.warning("perception [%d/%d] LLM reader failed for %s: %s", i + 1, len(files), rel, exc)
        if content is None:
            content = _plain_read(path)
            plain_reads.append(path.name)
        log.info("perception [%d/%d] %s via %s (%d chars)", i + 1, len(files), rel, via, len(content))
        sections.append(
            f"\n----------\nGroup: {label} (N={group_n} files on disk)\n"
            f"Exemplar: {rel} ({size_mb:.2f} MB)\nAbsolute path: {path}\nContent:\n{content}"
        )

    sections.append(
        "\n----------\nColumn profile of the training data:\n"
        + profile_text(task.train, task.rules["target_column"]["value"])
    )
    names = [p.relative_to(root).as_posix() for p in files]
    state.journal(
        "perception",
        f"B.1.1 done: {len(files)} exemplars {names}"
        + (f"; LLM failed for {plain_reads}, used pandas" if plain_reads else "; all via LLM-written reader code"),
    )
    log.info("=== B.1.1 File Grouping + File Perception: done (%d chars data_prompt) ===", len("\n".join(sections)))
    return "\n".join(sections)


def _task_perception(state: State) -> None:
    """Paper B.1.2: find description files, then produce an NL task description."""
    log.info("=== B.1.2 Task Perception: start ===")
    task = state.task
    root = task.task_dir
    candidates = state.inventory.get("docs") or list_description_candidates(root)
    state.journal("task_perception_start", f"candidates ({len(candidates)}): {candidates[:15]}")

    picked = state.llm.ask_json(
        prompts.description_files_prompt(state.data_prompt, candidates, str(root)),
        prompts.DescriptionFiles,
        agent="desc_files",
    )
    root_res = root.resolve()
    chosen: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> bool:
        resolved = path.resolve()
        if not resolved.is_file() or resolved in seen:
            return False
        if resolved != root_res and root_res not in resolved.parents:
            return False
        seen.add(resolved)
        chosen.append(resolved)
        return True

    for rel in picked.files:
        path = root / rel.replace("\\", "/")
        if path.is_file():
            _add(path)
            continue
        matched = False
        for hit in (root / c for c in candidates if Path(c).name == Path(rel).name):
            if hit.is_file() and _add(hit):
                matched = True
                log.info("B.1.2: resolved %r via basename -> %s", rel, hit.relative_to(root))
                break
        if not matched:
            log.warning("B.1.2: could not resolve description path %r", rel)

    task_md_path = root / "task.md"
    has_task_md = any(p.name.lower() == "task.md" for p in chosen)
    if not chosen and task_md_path.is_file():
        _add(task_md_path)
        log.info("B.1.2: no LLM picks resolved; falling back to task.md")
    elif not has_task_md and task_md_path.is_file():
        log.info("B.1.2: task.md present but not selected by LLM; leaving as LLM chose")

    blocks = []
    for path in chosen:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")[:12000]
        blocks.append(f"### {rel}\n{text}")
        log.info("B.1.2 description file %s (%d chars)", rel, len(text))
    file_contents = "\n\n".join(blocks) or f"### task.md\n{task.task_md[:12000]}"

    perception = state.llm.ask_json(
        prompts.task_perception_prompt(state.data_prompt, picked.explanation, file_contents),
        prompts.TaskPerceptionOut,
        agent="task_perception",
    )
    notes = "\n".join(f"- {n}" for n in perception.notes)
    state.task_perception_text = (
        f"{perception.description}\n\n"
        f"Objective: {perception.objective}\n"
        f"Requirements: {perception.requirements}\n"
        f"Constraints: {perception.constraints}\n"
        f"Data sources: {perception.data_sources}\n"
        f"Success metrics: {perception.success_metrics}"
        + (f"\nNotes:\n{notes}" if notes else "")
    )
    state.task_description = state.task_perception_text
    state.journal(
        "task_perception",
        f"B.1.2 done: files={[p.relative_to(root).as_posix() for p in chosen]}; "
        f"description {len(state.task_perception_text)} chars. {picked.explanation[:200]}",
        files=[p.relative_to(root).as_posix() for p in chosen],
        explanation=picked.explanation,
        perception=perception.model_dump(),
    )
    log.info(
        "=== B.1.2 Task Perception: done ===\n=== TASK DESCRIPTION ===\n%s\n=== END TASK DESCRIPTION ===",
        state.task_perception_text,
    )


def _finalize_task_description(state: State) -> None:
    """Keep B.1.2 narrative as the primary task_description; append structured harness fields."""
    base = state.task_perception_text.strip() or state.task_description.strip() or state.task.task_md[:4000]
    spec = state.task.spec
    if spec is None:
        state.task_description = base
        return
    harness = (
        f"\n\n### Structured fields (harness-validated)\n"
        f"- target_column: {spec.target}\n"
        f"- id_column: {spec.id_column}\n"
        f"- problem_type: {spec.problem_type}\n"
        f"- metric: {spec.metric}\n"
        f"- submission_columns: {spec.submission_columns}\n"
    )
    if spec.notes:
        harness += "\n".join(f"- note: {n}" for n in spec.notes) + "\n"
    state.task_description = base + harness
    log.info("task_description finalized (%d chars, B.1.2 preserved)", len(state.task_description))


def _apply_tool_fallback(state: State, reason: str) -> None:
    state.tools = list(mlz_tools.FALLBACK_RANKING)
    state.journal("library", f"B.1.3 {reason}; rule fallback {state.tools}")
    log.info("=== B.1.3 ML Library Selection: fallback %s (%s) ===", state.tools, reason)


def _plain_read(path: Path) -> str:
    try:
        frame = pd.read_csv(path, nrows=3)
        return f"columns ({frame.shape[1]}): {list(frame.columns)[:40]}\n{frame.head(3).to_string(max_colwidth=50)}"[:READER_MAX_CHARS]
    except Exception:  # noqa: BLE001
        return path.read_text(encoding="utf-8", errors="replace")[:READER_MAX_CHARS]


def _agree_spec(state: State) -> TaskSpec | None:
    """Hybrid reading of the task: the code collects facts, the LLM decides, the code checks.

    1. rule findings (sample_submission, train/test columns, metric names in task.md) go to the
       task descriptor as hints together with the full task.md;
    2. fields where the LLM and the rules disagree get one clarification call that shows both
       answers with their evidence;
    3. per field, the first value that passes the data checks wins: clarified LLM answer (metric:
       only with a quote found in task.md) -> rules -> first LLM answer -> default.
    """
    task, rules = state.task, state.task.rules
    evidence = evidence_text(task.task_md, task.train, task.test, task.sample, rules)
    info: prompts.TaskInfo | None = None
    if state.llm:
        try:
            info = state.llm.ask_json(
                prompts.task_descriptor_prompt(task.task_md, state.data_prompt, task.dictionary_text, evidence),
                prompts.TaskInfo,
                agent="task_descriptor",
            )
        except LLMError as exc:
            state.journal("task_descriptor", f"FAILED ({str(exc)[:200]}); the rules decide alone")
    llm = {f: getattr(info, f) for f in SPEC_FIELDS} if info else {}
    if info:
        # Do not overwrite B.1.2 task_perception_text / task_description here.
        state.journal(
            "task_descriptor",
            "LLM structured fields: " + ", ".join(f"{f}={llm[f]}" for f in SPEC_FIELDS),
            evidence=info.evidence,
            notes=info.notes,
        )

    conflicts = [f for f in SPEC_FIELDS if info and rules[f]["value"] is not None and llm[f] != rules[f]["value"]]
    clarified: dict[str, prompts.Clarification] = {}
    if conflicts:
        state.journal(
            "spec_conflict",
            "; ".join(f"{f}: rules={rules[f]['value']!r} vs LLM={llm[f]!r}" for f in conflicts),
        )
        clarified = _clarify(state, evidence, conflicts, llm, info)

    decided: dict = {}
    sources: dict[str, str] = {}
    for f in SPEC_FIELDS:
        options: list[tuple[str, object]] = []
        if f in clarified:
            answer = clarified[f]
            if f != "metric" or _quote_in_text(answer.quote, task.task_md):
                options.append(("LLM after clarification", answer.value))
            else:
                state.journal("spec_check", f"metric {answer.value!r}: quote not found in task.md, clarification ignored")
        # "no answer" from a missing LLM must not look like the valid value "no id column"
        llm_option = [("LLM", llm[f])] if info else []
        rules_option = [("rules", rules[f]["value"])]
        options += rules_option + llm_option if f in conflicts else llm_option + rules_option
        options.append(("default", default_value(f, task.train, decided)))  # None for the target
        chosen = None
        for src, value in options:
            if value is None and f != "id_column":
                continue
            problem = check_field(f, value, task.train, task.test, task.sample, decided)
            if problem is None:
                chosen = (src, value)
                break
            state.journal("spec_check", f"{f}={value!r} from {src} rejected: {problem}")
        if chosen is None:
            if f == "target_column":
                return None
            chosen = ("default", default_value(f, task.train, decided))
        sources[f], decided[f] = chosen
    spec = build_spec(decided, task.train, task.sample)
    if state.task_perception_text:
        spec.description = state.task_perception_text.split("\n\n")[0][:2000]
    if info and info.notes:
        spec.notes = info.notes
    state.journal("spec_final", _spec_line(spec) + " | sources: " + ", ".join(f"{f}<-{s}" for f, s in sources.items()), spec=spec.to_dict())
    return spec


def _clarify(state: State, evidence: str, conflicts: list[str], llm: dict, info) -> dict:
    task = state.task
    allowed = {
        "target_column": [str(c) for c in task.train.columns][:120],
        "id_column": [str(c) for c in task.test.columns][:120] + [None],
        "problem_type": list(PROBLEM_TYPES),
        "metric": list(METRICS),
    }
    blocks = [
        {
            "field": f,
            "rules_value": task.rules[f]["value"],
            "rules_evidence": task.rules[f]["evidence"],
            "llm_value": llm[f],
            "llm_evidence": (info.evidence or {}).get(f, ""),
            "allowed": allowed[f],
        }
        for f in conflicts
    ]
    try:
        reply = state.llm.ask_json(
            prompts.clarification_prompt(task.task_md, evidence, blocks), prompts.ClarificationReply, agent="spec_clarify"
        )
    except LLMError as exc:
        state.journal("spec_clarification", f"FAILED ({str(exc)[:200]}); the rules win the conflicts")
        return {}
    answers = {a.field: a for a in reply.answers if a.field in conflicts}
    state.journal(
        "spec_clarification",
        "; ".join(f"{f}={a.value!r} (quote: {a.quote[:120]!r})" for f, a in answers.items()) or "no usable answers",
    )
    return answers


def _quote_in_text(quote: str, text: str) -> bool:
    def norm(s: str) -> str:
        return " ".join(s.replace("*", "").replace("`", "").replace("«", "").replace("»", "").lower().split())

    q = norm(quote).strip(" .\"'")
    return len(q) >= 4 and q in norm(text)



def _select_tools(state: State) -> None:
    """Paper B.1.3: rank ML libraries from the registry given the final task description."""
    log.info("=== B.1.3 ML Library Selection: start ===")
    try:
        ranking = state.llm.ask_json(
            prompts.tool_selector_prompt(state.task_description, state.data_prompt, mlz_tools.tools_info()),
            prompts.ToolRanking,
            agent="tool_selector",
        )
        known = {name.lower(): name for name in mlz_tools.TOOLS}
        tools = []
        for name in ranking.ranked_libraries:
            match = known.get(name.strip().lower())
            if match and match not in tools:
                tools.append(match)
        if not tools:
            _apply_tool_fallback(state, "LLM returned no known libraries")
            return
        state.tools = tools
        state.journal("library", f"B.1.3 ranking {state.tools}. Why: {ranking.explanation[:400]}")
        log.info(
            "=== B.1.3 ML Library Selection: done === ranking=%s\nwhy: %s",
            state.tools,
            ranking.explanation[:500],
        )
    except LLMError as exc:
        log.warning("tool selector failed (%s)", exc)
        _apply_tool_fallback(state, f"LLM error: {str(exc)[:200]}")


# ---------------------------------------------------------------- phase 2: coding loop


def _coding_loop(state: State, fallback: mlz_runner.Job | None) -> bool:
    import mlz_research

    settings = state.settings
    tool_index, failures_with_tool = 0, 0
    previous_code: str | None = None
    llm_failures = 0
    succeeded = False
    # Leave room for CAAFE + continuous improve + final; stop drafting before final_start.
    _, final_start = mlz_research.plan_final(state)
    handoff = final_start - max(
        2 * settings.MLZ_EXP_TIME_LIMIT_SEC,
        settings.MLZ_FEATURE_PHASE_MAX_SEC + settings.MLZ_EXP_TIME_LIMIT_SEC,
    )
    for iteration in range(settings.MLZ_MAX_ITERATIONS):
        _collect(state, fallback, block=False)
        need = settings.MLZ_MIN_FIT_SEC + 240
        if succeeded and time.monotonic() + need > handoff:
            state.journal(
                "loop_handoff",
                f"handing off to improve phases ({(final_start - time.monotonic()) / 60:.1f} min until final)",
            )
            break
        if not succeeded and state.remaining() < need:
            log.warning("not enough time for another iteration")
            break
        if failures_with_tool >= 3 and tool_index + 1 < len(state.tools):
            tool_index, failures_with_tool, previous_code = tool_index + 1, 0, None
            log.warning("switching library to %s", state.tools[tool_index])
        tool = state.tools[tool_index]
        name = f"iter{iteration}_{tool.replace(' ', '_')}"
        folder = state.work / "candidates" / name
        folder.mkdir(parents=True, exist_ok=True)

        tutorials = _pick_tutorials(state, tool)
        diversity = None
        if succeeded and state.best is not None:
            score = f"{state.spec.metric}={state.best.score:.5f}" if state.best.score is not None else "n/a"
            diversity = (
                f"A working solution already exists ({state.best.name}, holdout {score}). "
                f"Draft a genuinely different root using {tool}. Keep the execution contract."
            )
        try:
            code = state.llm.ask_code(
                prompts.coder_prompt(
                    tool=tool,
                    tips=mlz_tools.tips_for(tool),
                    task_description=state.task_description,
                    data_prompt=state.data_prompt,
                    spec_summary=_spec_summary(state.spec),
                    errors="\n\n".join(state.errors[-5:]),
                    previous_code=previous_code,
                    tutorials=tutorials,
                    cpu_count=os.cpu_count() or 8,
                    diversity_note=diversity,
                ),
                agent=f"coder_{iteration}",
            )
            llm_failures = 0
        except LLMError as exc:
            llm_failures += 1
            log.error("coder failed: %s", exc)
            state.journal(f"iter{iteration}", f"coder FAILED to produce code: {str(exc)[:300]}")
            if llm_failures >= 2:
                raise
            continue
        script = folder / "solution_code.py"
        script.write_text(code, encoding="utf-8")
        candidate = Candidate(name=name, folder=folder, code=code)
        state.candidates.append(candidate)

        mode = "improve draft" if succeeded else ("debug of previous code" if previous_code else "new code")
        state.journal(f"iter{iteration}", f"{tool}, {mode}, {code.count(chr(10))} lines -> {script.relative_to(state.work)}")
        stage = "syntax"
        problem = _syntax_problem(code)
        if problem is None:
            stage = "smoke"
            problem = _smoke_test(state, script, folder)
        if problem is None:
            _collect(state, fallback, block=True)  # full runs get the CPUs to themselves
            if state.remaining() < settings.MLZ_MIN_FIT_SEC + 120:
                candidate.status, candidate.detail = "skipped", "no time left for the full run"
                state.journal(f"iter{iteration}", "smoke passed, but no time left for the full run: skipped")
                break
            stage = "full run"
            problem = _full_run(state, candidate, script)
        if problem is None:
            log.info("iteration %d succeeded: %s = %.5f", iteration, state.spec.metric, candidate.score)
            state.journal(
                f"iter{iteration}",
                f"SUCCESS in {candidate.duration_sec:.0f}s: holdout {state.spec.metric}={candidate.score:.5f}; "
                f"best so far {state.best.name} {state.best.score:.5f}"
                + ("." if succeeded else ". First solution found."),
            )
            succeeded = True
            if not settings.MLZ_CONTINUOUS_IMPROVE:
                return True
            # Keep searching: next iteration drafts against the current best until handoff.
            previous_code = None
            failures_with_tool = 0
            if tool_index + 1 < len(state.tools):
                tool_index += 1
            continue

        candidate.status, candidate.detail = "failed", problem
        failures_with_tool += 1
        previous_code = code
        analysis = _analyze_error(state, problem, code, tutorials)
        state.errors.append(f"Attempt {iteration + 1} ({tool}): {analysis}")
        state.journal(
            f"iter{iteration}",
            f"FAILED at {stage}: {_first_line(problem)} | {analysis.replace(chr(10), ' | ')}",
            problem=problem[-3000:],
        )
    if succeeded:
        state.journal(
            "loop_end",
            f"LLM success; {len(state.candidates)} candidates; {state.remaining() / 60:.1f} min left for improve+final",
        )
        return True
    state.journal("loop_end", f"no LLM success ({len(state.errors)} failed attempts, {state.remaining() / 60:.1f} min left)")
    return False


def _pick_tutorials(state: State, tool: str) -> str:
    """Semantic memory: the LLM picks tutorials by title and summary (MLZero's reranker)."""
    docs = mlz_tools.docs_for(tool)
    if not docs:
        return ""
    k = state.settings.MLZ_MAX_TUTORIALS
    chosen: list[dict] = []
    try:
        selection = state.llm.ask_json(
            prompts.reranker_prompt(state.task_description, state.data_prompt, "\n\n".join(state.errors[-3:]), docs, k),
            prompts.DocSelection,
            agent="reranker",
        )
        for number in selection.selected:
            if 1 <= number <= len(docs) and docs[number - 1] not in chosen:
                chosen.append(docs[number - 1])
    except LLMError as exc:
        log.warning("reranker failed (%s); using default tutorials", exc)
    if not chosen:
        preferred = mlz_tools.DEFAULT_DOCS_BY_TOOL.get(tool, mlz_tools.DEFAULT_DOCS)
        by_id = {d["id"]: d for d in docs}
        chosen = [by_id[i] for i in preferred if i in by_id]
        if not chosen:
            chosen = list(docs[:k])
    text, budget = [], state.settings.MLZ_MAX_TUTORIAL_CHARS
    for doc in chosen[:k]:
        block = f"#### Tutorial: {doc['title']}\n{doc['content']}"
        if len(block) > budget:
            block = block[:budget]
        text.append(block)
        budget -= len(block)
        if budget <= 0:
            break
    log.info("tutorials (%s): %s", tool, [d["id"] for d in chosen[:k]])
    state.journal("tutorials", f"{tool}: {[d['id'] for d in chosen[:k]]}")
    return "\n\n".join(text)


def _syntax_problem(code: str) -> str | None:
    try:
        compile(code, "solution_code.py", "exec")
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"
    return None


def _smoke_test(state: State, script: Path, folder: Path) -> str | None:
    smoke_dir = folder / "smoke"
    smoke_dir.mkdir(exist_ok=True)
    limit = state.settings.MLZ_SMOKE_TIME_LIMIT_SEC
    config = _write_config(state, smoke_dir, state.smoke_paths, limit)
    result = mlz_runner.run(script, [str(config)], smoke_dir, min(limit * 4 + 120, state.remaining()), "smoke")
    problem = _run_problem(result, smoke_dir, state.smoke, state.spec)
    shutil.rmtree(smoke_dir / "model", ignore_errors=True)
    if problem:
        return f"Smoke run on a small sample failed.\n{problem}"
    log.info("smoke run passed in %.0fs", result.duration_sec)
    return None


def _full_run(state: State, candidate: Candidate, script: Path, *, promote: bool = True) -> str | None:
    """Experiment run: fixed time limit, current data version, harness holdout, then B.4.2 Executer.

    promote=True (phase 1): becomes the best if simply better. Later phases pass False and decide
    with the bootstrap themselves.
    """
    limit = min(state.settings.MLZ_EXP_TIME_LIMIT_SEC, max(60.0, 0.6 * (state.remaining() - 300)))
    config = _write_config(state, candidate.folder, state.data_paths, limit, "best_quality")
    timeout = min(1.5 * limit + 300, state.remaining())
    result = mlz_runner.run(script, [str(config)], candidate.folder, timeout, "run")
    candidate.duration_sec = result.duration_sec
    technical = _run_problem(result, candidate.folder, state.split, state.spec)
    shutil.rmtree(candidate.folder / "model", ignore_errors=True)

    holdout_score: float | None = None
    if technical is None:
        try:
            holdout_score = score(holdout_frame(state, candidate), state.split.holdout_y, state.spec)
        except Exception as exc:  # noqa: BLE001 - treat unscored output as a technical failure
            technical = f"Holdout scoring failed: {type(exc).__name__}: {exc}"

    decision, explanation = _executer_decide(
        state,
        code=candidate.code,
        result=result,
        technical_problem=technical,
        holdout_score=holdout_score,
    )
    state.journal(
        f"{candidate.name}_executer",
        f"{decision}" + (f": {explanation}" if explanation else ""),
    )

    if technical is not None:
        if explanation and explanation.lower() not in technical.lower():
            return f"{technical}\nExecuter: {explanation}"
        return technical
    if decision == "FIX":
        return f"Executer decided FIX despite a clean harness check.\n{explanation or '(no details)'}"

    candidate.score = holdout_score
    candidate.status = "ok"
    log.info("%s: holdout %s = %.5f (Executer FINISH)", candidate.name, state.spec.metric, candidate.score)
    if promote and (state.best is None or is_better(candidate.score, state.best.score, state.spec)):
        _promote(state, candidate, "better holdout score")
    return None


def _run_problem(result: mlz_runner.RunResult, folder: Path, split: Split, spec: TaskSpec) -> str | None:
    if result.timed_out:
        return f"The script was killed after {result.duration_sec:.0f}s (time limit).\nstdout tail:\n{mlz_runner.tail(result.stdout, 2000)}"
    if result.exit_code != 0:
        return f"Exit code {result.exit_code}.\nstderr:\n{mlz_runner.tail(result.stderr)}\nstdout tail:\n{mlz_runner.tail(result.stdout, 1500)}"
    for file_name, inputs in (("holdout_pred.csv", split.holdout), ("test_pred.csv", split.test)):
        _, why = check_predictions(folder / file_name, inputs, spec)
        if why != "ok":
            return f"The script finished but its output is invalid: {why}\nstdout tail:\n{mlz_runner.tail(result.stdout, 1500)}"
    return None


def _harness_notes(
    result: mlz_runner.RunResult, technical_problem: str | None, holdout_score: float | None, spec: TaskSpec
) -> str:
    lines = [
        f"- timed_out: {result.timed_out}",
        f"- exit_code: {result.exit_code}",
        f"- duration_sec: {result.duration_sec:.1f}",
    ]
    if technical_problem:
        lines.append(f"- harness: FAIL — {technical_problem[:1500]}")
    else:
        lines.append("- harness: PASS (exit 0, prediction files valid)")
        if holdout_score is not None:
            direction = "higher is better" if spec.higher_is_better else "lower is better"
            lines.append(f"- harness holdout {spec.metric}={holdout_score:.6f} ({direction})")
    return "\n".join(lines)


def _executer_decide(
    state: State,
    *,
    code: str,
    result: mlz_runner.RunResult,
    technical_problem: str | None,
    holdout_score: float | None,
) -> tuple[str, str]:
    """B.4.2 Executer: LLM chooses FINISH or FIX; harness failures always force FIX."""
    if state.llm is None:
        return ("FIX", technical_problem or "no LLM") if technical_problem else ("FINISH", "None")
    try:
        reply = state.llm.ask_json(
            prompts.executer_prompt(
                task_description=state.task_description,
                data_prompt=state.data_prompt,
                code=code,
                stdout=result.stdout,
                stderr=result.stderr,
                harness_notes=_harness_notes(result, technical_problem, holdout_score, state.spec),
            ),
            prompts.ExecuterDecision,
            agent="executer",
        )
        decision = reply.decision.upper()
        if decision not in ("FINISH", "FIX"):
            decision = "FIX"
        summary = (reply.error_summary or "").strip() or ("None" if decision == "FINISH" else "unspecified issue")
    except LLMError as exc:
        log.warning("executer failed: %s", exc)
        if technical_problem:
            return "FIX", technical_problem
        return "FINISH", f"executer unavailable ({exc}); harness checks passed"

    if technical_problem and decision == "FINISH":
        log.info("executer said FINISH but harness failed; forcing FIX")
        return "FIX", summary if summary.lower() != "none" else technical_problem
    return decision, summary


def _analyze_error(state: State, problem: str, code: str, tutorials: str) -> str:
    try:
        analysis = state.llm.ask_json(
            prompts.error_analyzer_prompt(
                error_message=problem[:8000],
                task_description=state.task_description,
                data_prompt=state.data_prompt,
                code=code,
                tutorials=tutorials,
            ),
            prompts.ErrorAnalysis,
            agent="error_analyzer",
        )
        text = f"ERROR_SUMMARY: {analysis.error_summary}\nSUGGESTED_FIX: {analysis.suggested_fix}"
    except LLMError as exc:
        log.warning("error analyzer failed: %s", exc)
        text = f"ERROR: {problem[-1500:]}"
    log.info("error analysis: %s", text)
    return text


# ---------------------------------------------------------------- candidates and submission


def _write_config(state: State, folder: Path, paths: dict, time_limit: float, presets: str | None = None) -> Path:
    config = {
        **paths,
        "holdout_output": str(folder / "holdout_pred.csv"),
        "test_output": str(folder / "test_pred.csv"),
        "model_dir": str(folder / "model"),
        **state.spec.to_dict(),
        "time_limit": int(time_limit),
    }
    if presets:
        config["presets"] = presets
    path = folder / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def _start_fixed(state: State, name: str, time_limit: float, presets: str) -> mlz_runner.Job:
    folder = state.work / "candidates" / name
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "solution_code.py"
    script.write_text(mlz_fallback.SCRIPT, encoding="utf-8")
    config = _write_config(state, folder, state.data_paths, time_limit, presets)
    job = mlz_runner.Job(script, [str(config)], folder, min(1.5 * time_limit + 300, state.remaining()), "run")
    job.candidate = Candidate(name=name, folder=folder, code=mlz_fallback.SCRIPT)
    state.candidates.append(job.candidate)
    return job


def _collect(state: State, job: mlz_runner.Job | None, *, block: bool) -> None:
    """Score a background fixed-script candidate once it has finished."""
    candidate: Candidate | None = job.candidate if job else None
    if job is None or candidate is None or candidate.status != "pending":
        return
    if not block and not job.done():
        return
    result = job.wait(max_wait_sec=max(0.0, state.remaining()))
    candidate.duration_sec = result.duration_sec
    problem = _run_problem(result, candidate.folder, state.split, state.spec)
    shutil.rmtree(candidate.folder / "model", ignore_errors=True)
    if problem:
        candidate.status, candidate.detail = "failed", problem
        log.error("%s failed: %s", candidate.name, problem[:2000])
        state.journal(candidate.name, f"FAILED: {_first_line(problem)}", problem=problem[-3000:])
        return
    _accept(state, candidate)
    state.journal(candidate.name, f"ok in {candidate.duration_sec:.0f}s: holdout {state.spec.metric}={candidate.score:.5f}")


def _accept(state: State, candidate: Candidate) -> None:
    _score_candidate(state, candidate)
    if state.best is None or is_better(candidate.score, state.best.score, state.spec):
        _promote(state, candidate, "better holdout score")


def _score_candidate(state: State, candidate: Candidate) -> None:
    candidate.score = score(holdout_frame(state, candidate), state.split.holdout_y, state.spec)
    candidate.status = "ok"
    log.info("%s: holdout %s = %.5f", candidate.name, state.spec.metric, candidate.score)


def holdout_frame(state: State, candidate: Candidate) -> pd.DataFrame:
    frame, _ = check_predictions(candidate.holdout_pred, state.split.holdout, state.spec)
    return frame


def _promote(state: State, candidate: Candidate, why: str) -> None:
    """Make the candidate the best one and put its test predictions into submission.csv."""
    state.best = candidate
    write_submission(state, candidate.test_pred)
    state.journal("best", f"submission.csv <- {candidate.name} ({state.spec.metric}={candidate.score:.5f}; {why})")


def write_submission(state: State, test_pred: Path) -> None:
    tmp = state.submission_path.with_suffix(".tmp")
    shutil.copyfile(test_pred, tmp)
    os.replace(tmp, state.submission_path)
    log.info("submission.csv <- %s", test_pred)


def _spec_summary(spec: TaskSpec) -> str:
    classes = [str(c) for c in spec.classes]
    if len(classes) > 30:
        classes = classes[:30] + [f"... ({len(spec.classes)} classes)"]
    return "\n".join(
        [
            f"- target: {spec.target}",
            f"- id_column: {spec.id_column}",
            f"- problem_type: {spec.problem_type}",
            f"- metric: {spec.metric} (AutoGluon eval_metric: {spec.ag_metric}; "
            f"{'higher' if spec.higher_is_better else 'lower'} is better)",
            f"- needs_proba: {spec.needs_proba}" + (f", positive_class: {spec.positive_class}" if spec.needs_proba else ""),
            f"- submission_columns: {spec.submission_columns}",
        ]
        + ([f"- classes: {classes}"] if classes else [])
    )


def _spec_line(spec: TaskSpec) -> str:
    return (
        f"target={spec.target}, id={spec.id_column}, type={spec.problem_type}, metric={spec.metric} "
        f"(AG {spec.ag_metric}), proba={spec.needs_proba}, classes={len(spec.classes)}"
    )


def _first_line(problem: str) -> str:
    lines = [ln.strip() for ln in problem.splitlines() if ln.strip()]
    # the most telling line of a traceback is the last "...Error: ..." line
    errors = [ln for ln in lines if "Error" in ln or "error" in ln]
    return (errors[-1] if errors else (lines[0] if lines else problem))[:300]


def _attach_file_log(path: Path) -> None:
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    logging.getLogger().addHandler(handler)
