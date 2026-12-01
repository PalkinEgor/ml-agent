"""Competition entry point: python3 solution.py task.md

Writes submission.csv next to task.md. LLM settings come from OPENAI_API_KEY / OPENAI_MODEL /
OPENAI_BASE_URL, as in the organizers' baseline.py.
"""

import logging
import sys
from pathlib import Path


def main() -> int:
    from mlz_logging import setup_logging

    setup_logging(level=logging.INFO, force=True)
    for noisy in ("httpx", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    task_md = Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve()

    import mlz_agent
    import mlz_runner
    from mlz_config import load_settings

    try:
        mlz_agent.run(task_md, load_settings())
    except Exception:  # noqa: BLE001 - the platform needs submission.csv whatever happened
        logging.exception("agent crashed")
        mlz_runner.kill_all()  # stop background training before the last-resort model
        _last_resort(task_md)
    finally:
        mlz_runner.kill_all()  # no orphaned AutoGluon processes after we exit
    _final_check(task_md)
    return 0


def _final_check(task_md: Path) -> None:
    """submission.csv must exist, be non-empty and match test rows and sample columns."""
    from mlz_data import verify_submission

    problem = verify_submission(task_md)
    if problem is None:
        logging.info("final check: submission.csv is valid")
        return
    logging.error("final check failed: %s; writing the last-resort answer", problem)
    _last_resort(task_md, force=True)
    problem = verify_submission(task_md)
    logging.log(logging.ERROR if problem else logging.INFO, "final check after last resort: %s", problem or "valid")


def _last_resort(task_md: Path, force: bool = False) -> None:
    """After a crash: a quick model if the target is known, else keep/copy sample_submission."""
    from mlz_data import copy_sample_submission, emergency_submission, load_task, verify_submission

    submission = task_md.parent / "submission.csv"
    try:
        task = load_task(task_md)
        sample = task.files.get("sample_submission")
        placeholder = submission.exists() and sample is not None and submission.read_bytes() == sample.read_bytes()
        if task.spec is not None and (force or not submission.exists() or placeholder):
            emergency_submission(task, submission)
    except Exception:  # noqa: BLE001
        logging.exception("emergency model failed")
    if not submission.exists() or verify_submission(task_md) is not None:
        copy_sample_submission(task_md)


if __name__ == "__main__":
    raise SystemExit(main())
