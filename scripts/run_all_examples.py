"""Walk algorithm folders, run every example.py, and report PASS/FAIL."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    examples = sorted(ROOT.rglob("example.py"))

    if not examples:
        print("No example.py files found.")
        return

    results: list[tuple[str, bool]] = []
    for path in examples:
        rel = path.relative_to(ROOT)
        if any(part.startswith(".") or part in ("__pycache__",) for part in path.parts):
            continue
        print(f"\n  RUNNING  {rel}")
        proc = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        ok = proc.returncode == 0
        results.append((str(rel), ok))
        if ok:
            print(f"  \u2713 PASS   {rel}")
        else:
            print(f"  \u2717 FAIL   {rel}")
            if proc.stdout:
                print(proc.stdout[:500])
            if proc.stderr:
                print(proc.stderr[:500])

    print("\n" + "=" * 60)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print(f"  SUMMARY: {passed}/{total} passed")
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {name}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
