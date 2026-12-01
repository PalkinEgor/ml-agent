"""Build dist/solution.zip by the platform rules: root-level .py files + requirements.txt, no folders.

    python scripts/build_zip.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORGANIZERS_REQUIREMENTS = ROOT / "hackaton_materials" / "requirements.txt"
MAX_BYTES = 100 * 1024 * 1024


def main() -> int:
    files = sorted(ROOT.glob("*.py")) + [ROOT / "requirements.txt"]
    problems = []
    if not (ROOT / "solution.py").exists():
        problems.append("solution.py is missing")
    if ORGANIZERS_REQUIREMENTS.exists() and (ROOT / "requirements.txt").read_bytes() != ORGANIZERS_REQUIREMENTS.read_bytes():
        problems.append("requirements.txt differs from the organizers' file")
    for path in files:
        if path.suffix == ".py":
            try:
                compile(path.read_bytes(), path.name, "exec")
            except SyntaxError as exc:
                problems.append(f"{path.name}: syntax error at line {exc.lineno}")
    if problems:
        for p in problems:
            print("FAIL:", p)
        return 1
    out = ROOT / "dist" / "solution.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.name)
    size = out.stat().st_size
    if size > MAX_BYTES:
        print(f"FAIL: {size / 2**20:.1f} MB > 100 MB")
        return 1
    print(f"built {out} ({size / 1024:.0f} KB): {[p.name for p in files]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
