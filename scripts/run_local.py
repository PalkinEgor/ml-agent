"""Run the solution on a task the way the platform does.

Copies the task folder and the root .py files into a fresh folder, sets OPENAI_* from the
environment / .env (AlfaHack gateway), and runs `python solution.py task.md` there.

With --score: carve a labeled holdout from train (labels kept outside the task folder), fit a fixed
baseline for B, then after the run print platform-style points (automl.pdf pp. 18–19).

    python scripts/run_local.py bench_local/clf_small --budget 900
    python scripts/run_local.py hackaton_materials/regression --score --budget 5100
    python scripts/run_local.py bench_local/reg_small --no-llm --score --max-rows 2000
    python scripts/run_local.py hackaton_materials/multiclass_classification --stop-after perception --budget 1200
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from check_budget import check_and_log as check_llm_budget  # noqa: E402
from local_grade import fit_baseline_submission, grade_submission, prepare_gradeable  # noqa: E402
from mlz_logging import setup_logging  # noqa: E402

log = logging.getLogger("run_local")

MODEL = "qwen/qwen3.8-27b"
BASE_URL = "https://changellenge.up.railway.app/v1"
BASE_URL_FALLBACK = "https://api.alfahack-gateway26.ru/v1"


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def resolve_openai_env(*, base_url_override: str | None = None) -> dict[str, str]:
    """OPENAI_* for local runs: process env wins, then .env, then AlfaHack defaults."""
    file_env = read_env_file(ROOT / ".env")

    def pick(name: str, default: str = "") -> str:
        return (os.environ.get(name) or file_env.get(name) or default).strip()

    key = pick("OPENAI_API_KEY")
    if not key:
        raise SystemExit(
            "OPENAI_API_KEY not found. Put the team AlfaHack key in .env "
            "(see .env.example) or export it."
        )
    return {
        "OPENAI_API_KEY": key,
        "OPENAI_MODEL": pick("OPENAI_MODEL", MODEL),
        "OPENAI_BASE_URL": (base_url_override or pick("OPENAI_BASE_URL", BASE_URL)),
    }


def main() -> int:
    setup_logging(level=logging.INFO, force=True)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--budget", type=int, help="MLZ_TIME_BUDGET_SEC")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"OPENAI_BASE_URL override (default from .env or {BASE_URL}; fallback {BASE_URL_FALLBACK})",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="grade like the platform: secret holdout from train + baseline-normalized points",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2, help="with --score: fraction of train held out")
    parser.add_argument("--max-rows", type=int, default=None, help="with --score: subsample train before split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-budget-check", action="store_true", help="do not query LiteLLM /key/info")
    parser.add_argument(
        "--stop-after",
        choices=("perception",),
        default=None,
        help="stop after Perception module B.1.1+B.1.2+B.1.3 (no coding loop); sets MLZ_STOP_AFTER",
    )
    args = parser.parse_args()

    if args.no_llm and args.stop_after:
        raise SystemExit("--stop-after needs the LLM; do not pass --no-llm")

    if not args.no_llm and not args.skip_budget_check:
        check_llm_budget(base_url_override=args.base_url)

    src = args.task_dir.resolve()
    (ROOT / "runs").mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="mlz_run_", dir=ROOT / "runs"))
    task_dir = run_dir / "task"
    grade_dir = run_dir / "grade"

    if args.score:
        spec = prepare_gradeable(
            src, task_dir, grade_dir,
            test_fraction=args.test_fraction, seed=args.seed, max_rows=args.max_rows,
        )
        fit_baseline_submission(task_dir, grade_dir)
        meta = json.loads((grade_dir / "meta.json").read_text(encoding="utf-8"))
        log.info(
            "gradeable split: train=%s test=%s metric=%s (labels in %s)",
            meta["n_train"], meta["n_test"], spec.metric, grade_dir,
        )
    else:
        shutil.copytree(src, task_dir, ignore=shutil.ignore_patterns("mlz_work", "submission.csv"))

    for py in ROOT.glob("*.py"):
        shutil.copy(py, task_dir / py.name)

    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    if not args.no_llm:
        openai_env = resolve_openai_env(base_url_override=args.base_url)
        env.update(openai_env)
        log.info("LLM: model=%s base_url=%s", openai_env["OPENAI_MODEL"], openai_env["OPENAI_BASE_URL"])
    if args.budget:
        env["MLZ_TIME_BUDGET_SEC"] = str(args.budget)
    if args.stop_after:
        env["MLZ_STOP_AFTER"] = args.stop_after
        log.info("stop after: %s", args.stop_after)

    log.info("running in %s", task_dir)
    started = time.monotonic()
    code = subprocess.call([sys.executable, "solution.py", "task.md"], cwd=task_dir, env=env)
    log.info("exit code %s, %.0fs", code, time.monotonic() - started)
    submission = task_dir / "submission.csv"
    log.info("submission.csv: %s", "present" if submission.exists() else "MISSING")
    summaries = sorted(task_dir.glob("mlz_work/*/summary.json"))
    if summaries:
        log.info("summary:\n%s", summaries[-1].read_text(encoding="utf-8").rstrip())
    log.info("logs and artifacts: %s", task_dir / "mlz_work")

    if args.score and submission.exists():
        result = grade_submission(submission, grade_dir)
        (grade_dir / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        direction = "higher better" if result.higher_is_better else "lower better"
        log.info(
            "platform-style score: metric=%s (%s) baseline=%.6f agent=%.6f points=%.2f/100 → %s",
            result.metric, direction, result.baseline_metric, result.agent_metric, result.points,
            grade_dir / "result.json",
        )
    elif args.score:
        log.error("cannot grade — submission.csv missing")
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
