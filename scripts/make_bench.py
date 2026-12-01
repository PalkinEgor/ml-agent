"""Small copies of the public tasks for quick local runs (bench_local/, git-ignored).

Both copies keep the nested layout that task.md declares (…/participants/*.csv), matching the stand.

    python scripts/make_bench.py [--train-rows 4000 --test-rows 1500]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlz_data import find_task_files  # noqa: E402

MATERIALS = ROOT / "hackaton_materials"
OUT = ROOT / "bench_local"

# folder under hackaton_materials -> bench name
TASKS = {
    "regression": "reg_small",
    "multiclass_classification": "clf_small",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-rows", type=int, default=4000)
    parser.add_argument("--test-rows", type=int, default=1500)
    args = parser.parse_args()
    for source_name, bench in TASKS.items():
        src = MATERIALS / source_name
        if not (src / "task.md").is_file():
            raise SystemExit(f"task.md not found under {src}")
        task_text = (src / "task.md").read_text(encoding="utf-8")
        files = find_task_files(src, task_text)
        data_sub = files["train"].parent.relative_to(src)

        dst = OUT / bench
        shutil.rmtree(dst, ignore_errors=True)
        (dst / data_sub).mkdir(parents=True)
        shutil.copy(src / "task.md", dst / "task.md")

        train = pd.read_csv(files["train"], low_memory=False).sample(n=args.train_rows, random_state=0)
        test = pd.read_csv(files["test"], low_memory=False).sample(n=args.test_rows, random_state=0)
        sample = pd.read_csv(files["sample_submission"])
        id_col = sample.columns[0]
        sample = sample.set_index(id_col).loc[test[id_col]].reset_index()
        train.to_csv(dst / data_sub / "train.csv", index=False)
        test.to_csv(dst / data_sub / "test.csv", index=False)
        sample.to_csv(dst / data_sub / "sample_submission.csv", index=False)
        if "dictionary" in files:
            shutil.copy(files["dictionary"], dst / data_sub / files["dictionary"].name)
        print(f"{dst}: train {train.shape}, test {test.shape}, data under {data_sub}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
