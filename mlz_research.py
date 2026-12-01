"""Improvement phases after the first FINISH, plus the final retrain.

Draft diversity (AIDE-style): try a few alternative root scripts (other library / other approach)
and keep one if bootstrap says it beats the current best.

Phase 3 (hypotheses): the planner proposes ONE change to the best script; the harness scores it on
the same holdout; paired bootstrap decides keep/reject. Failed edits get MLZ_HYPOTHESIS_FIXES tries.

Phase 4: retrain the winner on train + holdout; its test predictions become submission.csv.
"""

from __future__ import annotations

import logging
import os
import shutil
import time

import pandas as pd

import mlz_agent as core
import mlz_prompts as prompts
import mlz_runner
import mlz_tools
from mlz_data import check_predictions
from mlz_eval import compare
from mlz_llm import LLMError

log = logging.getLogger(__name__)


def plan_final(state: core.State) -> tuple[float, float]:
    """(final fit seconds, monotonic time by which improvement must stop).

    The final block is anchored to the global deadline (not "whatever is left now"), so an early
    first FINISH leaves a long continuous-improve window instead of exiting the process.
    """
    settings = state.settings
    usable = max(60.0, settings.MLZ_TIME_BUDGET_SEC - settings.MLZ_FINAL_RESERVE_SEC)
    fit = min(settings.MLZ_FINAL_FIT_SEC, settings.MLZ_MAX_FIT_SEC, settings.MLZ_FINAL_SHARE * usable)
    fit = max(fit, min(120.0, settings.MLZ_FINAL_FIT_SEC))
    # loading, prediction of a bagged ensemble, writing files
    final_total = 1.4 * fit + settings.MLZ_FINAL_SLACK_SEC
    return fit, state.deadline - final_total


def fit_for_remaining(state: core.State, planned_fit: float) -> float:
    """Shrink/grow the final fit to whatever wall-clock is actually left."""
    settings = state.settings
    left = state.remaining() - settings.MLZ_FINAL_SLACK_SEC
    if left < 120:
        return 0.0
    return max(60.0, min(planned_fit, settings.MLZ_FINAL_FIT_SEC, left / 1.4))


def _tool_of(name: str, tools: list[str]) -> str:
    """Best-effort tool tag from a candidate name like iter0_autogluon.tabular."""
    slug = name.lower()
    for tool in tools:
        key = tool.replace(" ", "_").lower()
        if key in slug or tool.lower() in slug:
            return tool
    return tools[0] if tools else mlz_tools.DEFAULT_TOOL


def diversity_plans(state: core.State, n: int) -> list[tuple[str, str]]:
    """(tool, brief) for up to n alternative roots, preferring unused libraries."""
    if n <= 0 or state.best is None:
        return []
    tools = [t for t in state.tools if t in mlz_tools.TOOLS] or [mlz_tools.DEFAULT_TOOL]
    best_tool = _tool_of(state.best.name, tools)
    score = f"{state.spec.metric}={state.best.score:.5f}" if state.best.score is not None else "n/a"
    plans: list[tuple[str, str]] = []
    for tool in tools:
        if tool == best_tool:
            continue
        plans.append(
            (
                tool,
                f"A working solution already exists ({state.best.name}, holdout {score}) using "
                f"{best_tool}. Draft a genuinely different root that uses {tool} instead. Keep the "
                "execution contract; optimize for the same metric.",
            )
        )
        if len(plans) >= n:
            return plans
    # Same library, different modeling angle when no other tool is left.
    while len(plans) < n:
        k = len(plans) + 1
        plans.append(
            (
                best_tool,
                f"A working solution already exists ({state.best.name}, holdout {score}) using "
                f"{best_tool}. Draft alternative root #{k} with the SAME library but a clearly "
                "different modeling strategy (e.g. other presets / model set / preprocessing / "
                "target transform). Do not paste the existing best script.",
            )
        )
    return plans


def run_draft_diversity(state: core.State, until: float) -> None:
    """AIDE-style extra roots before hypothesis polishing. Promotes a draft only if bootstrap wins."""
    settings = state.settings
    plans = diversity_plans(state, settings.MLZ_DRAFT_DIVERSITY)
    if not plans or state.llm is None or state.best is None:
        return
    # First attempt needs a full experiment; a debug retry is cheaper (often smoke-only fail).
    exp_cost = 1.3 * settings.MLZ_EXP_TIME_LIMIT_SEC + 180
    fix_cost = settings.MLZ_EXP_TIME_LIMIT_SEC + 120
    wave_base = sum(1 for c in state.candidates if c.name.startswith("draft"))
    state.journal(
        "drafts_start",
        f"{len(plans)} alternative root(s); ~{settings.MLZ_EXP_TIME_LIMIT_SEC / 60:.0f} min each; "
        f"{max(0, until - time.monotonic()) / 60:.0f} min until final",
    )
    for i, (tool, brief) in enumerate(plans):
        di = wave_base + i
        if time.monotonic() + exp_cost > until:
            state.journal("drafts_end", f"stopped early: not enough time for draft{di}")
            return
        best = state.best
        tutorials = core._pick_tutorials(state, tool)
        candidate, problem, code = None, None, None
        for attempt in range(1 + min(1, settings.MLZ_HYPOTHESIS_FIXES)):  # at most one fix; drafts are expensive
            need = exp_cost if attempt == 0 else fix_cost
            if time.monotonic() + need > until:
                problem = problem or "no time left"
                break
            try:
                code = state.llm.ask_code(
                    prompts.coder_prompt(
                        tool=tool,
                        tips=mlz_tools.tips_for(tool),
                        task_description=state.task_description,
                        data_prompt=state.data_prompt,
                        spec_summary=core._spec_summary(state.spec),
                        errors="\n\n".join(state.errors[-3:]) if attempt else "",
                        previous_code=code if attempt else None,
                        tutorials=tutorials,
                        cpu_count=os.cpu_count() or 8,
                        diversity_note=None if attempt else brief,
                    ),
                    agent=f"draft{di}_coder{attempt}",
                )
            except LLMError as exc:
                problem = f"coder failed: {exc}"
                break
            twin = next((c.name for c in state.candidates if c.code and _same_code(c.code, code)), None)
            if twin:
                problem = f"duplicate of {twin}"
                break
            name = f"draft{di}_{tool.replace(' ', '_')}" + (f"_fix{attempt}" if attempt else "")
            candidate = core.Candidate(name=name, folder=state.work / "candidates" / name, code=code)
            candidate.folder.mkdir(parents=True, exist_ok=True)
            state.candidates.append(candidate)
            script = candidate.folder / "solution_code.py"
            script.write_text(code, encoding="utf-8")
            problem = core._syntax_problem(code) or core._smoke_test(state, script, candidate.folder)
            if problem is None:
                problem = core._full_run(state, candidate, script, promote=False)
            if problem is None:
                break
            candidate.status, candidate.detail = "failed", problem
            analysis = core._analyze_error(state, problem, code, tutorials)
            state.errors.append(f"Draft {i} attempt {attempt + 1}: {analysis}")
            state.journal(name, f"FAILED: {core._first_line(problem)} | {analysis.replace(chr(10), ' | ')}")

        if problem is not None or candidate is None or candidate.score is None:
            state.journal(f"draft{di}", f"rejected ({problem or 'no score'}) using {tool}")
            continue
        old_pred, new_pred = core.holdout_frame(state, best), core.holdout_frame(state, candidate)
        cmp = compare(state.spec, state.split.holdout_y, old_pred, new_pred, rounds=settings.MLZ_BOOTSTRAP_ROUNDS, seed=100 + di)
        if old_pred.equals(new_pred):
            state.journal(f"draft{di}", f"rejected (identical predictions) {cmp.text(state.spec.metric)}")
        elif cmp.win_rate >= settings.MLZ_SIGNIFICANCE:
            core._promote(state, candidate, f"draft diversity [{tool}]: {cmp.text(state.spec.metric)}")
            state.journal(f"draft{di}", f"ACCEPTED as new best via {tool}: {cmp.text(state.spec.metric)}")
        else:
            why = "not significant" if cmp.delta > 0 else "worse"
            state.journal(f"draft{di}", f"rejected ({why}) via {tool}: {cmp.text(state.spec.metric)}")
    state.journal(
        "drafts_end",
        f"best now {state.best.name} {state.spec.metric}={state.best.score:.5f}"
        if state.best and state.best.score is not None
        else "drafts finished",
    )


def run_hypotheses(state: core.State, until: float) -> None:
    """Propose edits until `until` (or MLZ_MAX_HYPOTHESES). Wall-clock is the primary stop."""
    settings = state.settings
    exp_cost = 1.3 * settings.MLZ_EXP_TIME_LIMIT_SEC + 240  # smoke + run + LLM calls
    state.journal(
        "hypotheses_start",
        f"{max(0, until - time.monotonic()) / 60:.0f} min until the final run, "
        f"~{settings.MLZ_EXP_TIME_LIMIT_SEC / 60:.0f} min per experiment, "
        f"cap {settings.MLZ_MAX_HYPOTHESES}",
    )
    started = len(state.history)
    tried = 0
    while tried < settings.MLZ_MAX_HYPOTHESES and time.monotonic() + exp_cost <= until:
        best = state.best
        if best is None or not best.code:
            break
        n = len(state.history)
        tools = [t for t in state.tools if t in mlz_tools.TOOLS] or [mlz_tools.DEFAULT_TOOL]
        tool = _tool_of(best.name, tools)
        try:
            hyp = state.llm.ask_json(
                prompts.planner_prompt(
                    task_description=state.task_description,
                    data_prompt=state.data_prompt,
                    spec_summary=core._spec_summary(state.spec),
                    best_code=best.code,
                    best_score=f"{state.spec.metric}={best.score:.5f}",
                    history=_history_table(state),
                ),
                prompts.Hypothesis,
                agent=f"planner_{n}",
            )
        except LLMError as exc:
            state.journal(f"hyp{n}", f"planner FAILED: {str(exc)[:200]}")
            tried += 1
            continue
        state.journal(f"hyp{n}", f"[{hyp.category}] {hyp.hypothesis} | why: {hyp.rationale}")
        entry = {"category": hyp.category, "hypothesis": hyp.hypothesis, "before": best.score}
        state.history.append(entry)

        candidate, problem, code = None, None, None
        for attempt in range(1 + settings.MLZ_HYPOTHESIS_FIXES):
            if time.monotonic() + exp_cost > until:
                problem = problem or "no time left"
                break
            try:
                code = state.llm.ask_code(
                    prompts.coder_prompt(
                        tool=tool,
                        tips=mlz_tools.tips_for(tool),
                        task_description=state.task_description,
                        data_prompt=state.data_prompt,
                        spec_summary=core._spec_summary(state.spec),
                        errors="\n\n".join(state.errors[-3:]) if attempt else "",
                        previous_code=code if attempt else None,
                        tutorials="",
                        cpu_count=os.cpu_count() or 8,
                        improve_code=best.code,
                        hypothesis=f"[{hyp.category}] {hyp.hypothesis}",
                    ),
                    agent=f"hyp{n}_coder{attempt}",
                )
            except LLMError as exc:
                problem = f"coder failed: {exc}"
                break
            twin = next((c.name for c in state.candidates if c.code and _same_code(c.code, code)), None)
            if twin:
                problem = f"duplicate: the new script is identical to {twin}, not run again"
                state.journal(f"hyp{n}", f"skipped: {problem}")
                break
            name = f"hyp{n}_{hyp.category}" + (f"_fix{attempt}" if attempt else "")
            candidate = core.Candidate(name=name, folder=state.work / "candidates" / name, code=code)
            candidate.folder.mkdir(parents=True, exist_ok=True)
            state.candidates.append(candidate)
            script = candidate.folder / "solution_code.py"
            script.write_text(code, encoding="utf-8")
            problem = core._syntax_problem(code) or core._smoke_test(state, script, candidate.folder)
            if problem is None:
                problem = core._full_run(state, candidate, script, promote=False)
            if problem is None:
                break
            candidate.status, candidate.detail = "failed", problem
            analysis = core._analyze_error(state, problem, code, "")
            state.errors.append(f"Hypothesis {n} attempt {attempt + 1}: {analysis}")
            state.journal(name, f"FAILED: {core._first_line(problem)} | {analysis.replace(chr(10), ' | ')}")

        tried += 1
        if problem is not None and problem.startswith("duplicate"):
            entry.update(result="not run", decision=f"rejected ({problem})")
            continue
        if problem is not None or candidate is None or candidate.score is None:
            entry.update(result="failed", decision="rejected")
            continue
        old_pred, new_pred = core.holdout_frame(state, best), core.holdout_frame(state, candidate)
        cmp = compare(state.spec, state.split.holdout_y, old_pred, new_pred, rounds=settings.MLZ_BOOTSTRAP_ROUNDS, seed=n)
        entry.update(after=candidate.score, result=cmp.text(state.spec.metric))
        if old_pred.equals(new_pred):
            entry["decision"] = "rejected (no effect: identical predictions, the change did not alter the model)"
        elif cmp.win_rate >= settings.MLZ_SIGNIFICANCE:
            entry["decision"] = "ACCEPTED"
            core._promote(state, candidate, f"[{hyp.category}] {cmp.text(state.spec.metric)}")
        else:
            entry["decision"] = "rejected (not significant)" if cmp.delta > 0 else "rejected (worse)"
        state.journal(f"hyp{n}", f"{entry['decision']}: {cmp.text(state.spec.metric)}")
    accepted = sum(1 for e in state.history if e.get("decision") == "ACCEPTED")
    best = state.best
    score = f"{state.spec.metric}={best.score:.5f}" if best and best.score is not None else "n/a"
    state.journal(
        "hypotheses_end",
        f"{tried} tried this wave ({len(state.history) - started} logged), {accepted} accepted total; "
        f"best {best.name if best else '?'} {score}; "
        f"{max(0, until - time.monotonic()) / 60:.1f} min left until final",
    )


def run_continuous_improve(state: core.State, until: float) -> None:
    """Burn wall-clock until `until`: draft waves + hypothesis loops (AIDE continuous improve)."""
    settings = state.settings
    if not settings.MLZ_CONTINUOUS_IMPROVE:
        run_draft_diversity(state, until)
        run_hypotheses(state, until)
        return
    waves = max(1, settings.MLZ_DRAFT_WAVES)
    exp_cost = 1.3 * settings.MLZ_EXP_TIME_LIMIT_SEC + 240
    for wave in range(waves):
        if time.monotonic() + exp_cost > until:
            break
        if settings.MLZ_DRAFT_DIVERSITY > 0:
            state.journal("draft_wave", f"wave {wave + 1}/{waves}")
            run_draft_diversity(state, until)
        before = len(state.history)
        run_hypotheses(state, until)
        # Cap hit with time left: another draft wave will restart hypothesis indexing via new names.
        if len(state.history) - before == 0 and time.monotonic() + exp_cost <= until:
            break
    # Fill leftover wall-clock with more draft+hyp cycles until final_start.
    guard = 0
    while settings.MLZ_DRAFT_DIVERSITY > 0 and time.monotonic() + exp_cost <= until and guard < 8:
        guard += 1
        state.journal("draft_wave", f"fill-time wave {guard}")
        run_draft_diversity(state, until)
        run_hypotheses(state, until)
    state.journal(
        "improve_end",
        f"continuous improve done; {max(0, until - time.monotonic()) / 60:.1f} min left until final; "
        f"best={state.best.name if state.best else None}",
    )


def _same_code(a: str, b: str) -> bool:
    """Equal up to comments, blank lines and trailing spaces."""
    def norm(code: str) -> list[str]:
        return [ln.rstrip() for ln in code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

    return norm(a) == norm(b)


def _history_table(state: core.State) -> str:
    rows = []
    for i, e in enumerate(state.history, 1):
        rows.append(f"{i}. {e['category']} | {e['hypothesis'][:200]} | {e.get('result', 'pending')} | {e.get('decision', '')}")
    return "\n".join(rows)


def run_final(state: core.State, fit: float) -> None:
    """Retrain the best script on train + holdout and use its test predictions."""
    best = state.best
    if best is None or not best.code:
        state.journal("final_run", "skipped: no best script")
        return
    remaining = state.remaining()
    fit = min(fit, (remaining - 300) / 1.4)
    if fit < 120:
        state.journal("final_run", f"skipped: only {remaining / 60:.1f} min left; best experiment stays")
        return
    folder = state.work / "candidates" / "final_all_data"
    data_dir = state.work / "data_final"
    folder.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    # train + holdout of the current data version (features already applied)
    train = pd.read_csv(state.data_paths["train_path"], low_memory=False)
    holdout = pd.read_csv(state.data_paths["holdout_path"], low_memory=False)
    holdout[state.spec.target] = state.split.holdout_y.to_numpy()
    full = pd.concat([train, holdout[train.columns]], ignore_index=True)
    paths = {
        "train_path": str(data_dir / "train.csv"),
        "holdout_path": state.data_paths["holdout_path"],  # still required by the contract; not scored
        "test_path": state.data_paths["test_path"],
    }
    full.to_csv(paths["train_path"], index=False)
    script = folder / "solution_code.py"
    script.write_text(best.code, encoding="utf-8")
    config = core._write_config(state, folder, paths, fit, "best_quality")
    state.journal("final_run", f"{best.name} on train+holdout ({len(full)} rows), time_limit={fit:.0f}s")
    result = mlz_runner.run(script, [str(config)], folder, state.remaining(), "run")
    shutil.rmtree(folder / "model", ignore_errors=True)
    _, why = check_predictions(folder / "test_pred.csv", state.split.test, state.spec)
    if not result.ok or why != "ok":
        reason = "timed out" if result.timed_out else (why if why != "ok" else core._first_line(result.stderr))
        state.journal("final_run", f"FAILED ({reason}); submission.csv stays from {best.name}")
        return
    core.write_submission(state, folder / "test_pred.csv")
    state.journal("final_run", f"ok in {result.duration_sec:.0f}s: submission.csv <- {best.name} retrained on all data")
    state.final_from = best.name


def final_fixed(state: core.State, fit: float) -> None:
    """No working LLM script: retrain the fixed AutoGluon script on all data with best_quality."""
    if state.best is None:
        import mlz_fallback

        state.best = core.Candidate(name="fixed_script", folder=state.work, code=mlz_fallback.SCRIPT)
    run_final(state, fit)
