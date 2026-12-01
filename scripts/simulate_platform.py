"""Simulate the platform: build the ZIP, unpack it into a copy of a task folder, run, check the answer.

Steps, as in the organizers' instructions:
  1. build dist/solution.zip (scripts/build_zip.py);
  2. copy the task into a fresh folder under /tmp, outside the repository;
  3. copy ONLY root-level .py files and requirements.txt from the ZIP into it;
  4. run `python3 solution.py task.md` there with OPENAI_* from .env (AlfaHack gateway);
  5. check submission.csv next to task.md: columns, row count, id order, no NaN/inf/duplicates,
     labels from the training target.
  6. with --score: also print platform-style points vs a fixed local baseline (automl.pdf pp. 18–19).

    python scripts/simulate_platform.py bench_local/clf_small --budget 600
    python scripts/simulate_platform.py hackaton_materials/Регрессия --score --no-llm --budget 600
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_budget import check_and_log as check_llm_budget  # noqa: E402
from local_grade import fit_baseline_submission, grade_submission, prepare_gradeable  # noqa: E402
from run_local import BASE_URL, MODEL, resolve_openai_env  # noqa: E402


def check_submission(task_dir: Path) -> list[str]:
    """Format rules from task.md, checked against the original files (not our own helpers)."""
    problems = []
    sub_path = task_dir / "submission.csv"
    if not sub_path.is_file():
        return ["submission.csv is missing next to task.md"]
    sub = pd.read_csv(sub_path)
    csvs = {p.name: p for p in task_dir.rglob("*.csv") if "mlz_work" not in p.parts}
    test = pd.read_csv(csvs["test.csv"])
    train = pd.read_csv(csvs["train.csv"])
    sample = pd.read_csv(csvs["sample_submission.csv"])
    if list(sub.columns) != list(sample.columns):
        problems.append(f"columns {list(sub.columns)} != sample_submission {list(sample.columns)}")
        return problems
    id_col, target = sample.columns[0], sample.columns[1]
    if len(sub) != len(test):
        problems.append(f"{len(sub)} rows, test has {len(test)}")
    elif not sub[id_col].equals(test[id_col]):
        problems.append(f"{id_col} values or order differ from test.csv")
    if sub[id_col].duplicated().any():
        problems.append("duplicated ids")
    if sub.isna().any().any():
        problems.append("missing values")
    values = sub[target]
    if pd.api.types.is_numeric_dtype(train[target]) and train[target].nunique() > 50:
        if not np.isfinite(values.astype(float)).all():
            problems.append("non-finite predictions")
    else:
        unknown = set(values.astype(str)) - set(train[target].astype(str))
        if unknown:
            problems.append(f"labels not in train: {sorted(unknown)[:10]}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--budget", type=int, help="MLZ_TIME_BUDGET_SEC (platform default: as in mlz_config)")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--broken-llm", action="store_true", help="OPENAI_* set, but every call fails (bad key)")
    parser.add_argument("--base-url", default=None, help="OPENAI_BASE_URL override (default from .env / AlfaHack)")
    parser.add_argument("--set", action="append", default=[], metavar="MLZ_KEY=VALUE",
                        help="override a setting for a short test run (the platform sets none)")
    parser.add_argument(
        "--score",
        action="store_true",
        help="grade like the platform: secret holdout from train + baseline-normalized points",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-budget-check", action="store_true")
    args = parser.parse_args()

    if not args.no_llm and not args.broken_llm and not args.skip_budget_check:
        from mlz_logging import setup_logging

        setup_logging(level=logging.INFO, force=True)
        check_llm_budget(base_url_override=args.base_url)

    if subprocess.call([sys.executable, str(ROOT / "scripts" / "build_zip.py")]) != 0:
        return 1
    zip_path = ROOT / "dist" / "solution.zip"

    run_dir = Path(tempfile.mkdtemp(prefix="platform_sim_"))
    task_dir = run_dir / "task"
    grade_dir = run_dir / "grade"
    if args.score:
        prepare_gradeable(
            args.task_dir.resolve(), task_dir, grade_dir,
            test_fraction=args.test_fraction, seed=args.seed, max_rows=args.max_rows,
        )
        fit_baseline_submission(task_dir, grade_dir)
    else:
        shutil.copytree(args.task_dir.resolve(), task_dir, ignore=shutil.ignore_patterns("mlz_work", "submission.csv"))
    with zipfile.ZipFile(zip_path) as archive:
        copied = []
        for name in archive.namelist():
            if "/" not in name and (name.endswith(".py") or name == "requirements.txt"):
                (task_dir / name).write_bytes(archive.read(name))
                copied.append(name)
    print(f"task folder {task_dir}\ncopied from ZIP: {copied}")

    # Clean environment: no PYTHONPATH, nothing from the repository.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "MLZ_", "PYTHONPATH"))}
    if args.broken_llm:
        env.update(OPENAI_API_KEY="sk-invalid", OPENAI_MODEL=MODEL, OPENAI_BASE_URL=args.base_url or BASE_URL)
    elif not args.no_llm:
        openai_env = resolve_openai_env(base_url_override=args.base_url)
        env.update(openai_env)
        print(f"LLM: model={openai_env['OPENAI_MODEL']} base_url={openai_env['OPENAI_BASE_URL']}")
    if args.budget:
        env["MLZ_TIME_BUDGET_SEC"] = str(args.budget)
    for item in args.set:
        key, _, value = item.partition("=")
        if not key.startswith("MLZ_"):
            raise SystemExit(f"--set expects MLZ_KEY=VALUE, got {item!r}")
        env[key] = value

    print("running: python3 solution.py task.md")
    started = time.monotonic()
    log_path = run_dir / "platform_stderr.txt"
    with log_path.open("w", encoding="utf-8") as log:
        code = subprocess.call(
            [sys.executable, "solution.py", "task.md"], cwd=task_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
            timeout=3 * 3600,
        )
    elapsed = time.monotonic() - started
    problems = check_submission(task_dir)
    print(f"exit code {code}, {elapsed / 60:.1f} min (platform limit 180 min)")
    journals = sorted(task_dir.glob("mlz_work/*/journal.md"))
    if journals:
        print(journals[-1].read_text(encoding="utf-8"))
    if code != 0 or problems:
        print("FAIL:", problems or f"exit code {code}")
        print("--- output tail ---\n" + "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-30:]))
        return 1
    print(f"OK: submission.csv is valid ({task_dir / 'submission.csv'})")
    if args.score:
        result = grade_submission(task_dir / "submission.csv", grade_dir)
        (grade_dir / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"platform-style score: {result.metric} agent={result.agent_metric:.6f} "
            f"baseline={result.baseline_metric:.6f} → S={result.points:.2f}/100"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
