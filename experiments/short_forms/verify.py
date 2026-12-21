"""Verify CSV integrity and recompute released statistics with Python's standard library."""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CHECKS = "loomcheck loomriskcheck loomlmcheck loomnestcheck loomedgecheck pulseforecast pulsecheck pulseinfocheck grainforecast graincheck grainstresscheck calcheck".split()


def main():
    if sys.version_info < (3, 11) or not __debug__:
        raise SystemExit("Use Python 3.11+ without -O or -OO")
    entries = (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    paths = set()
    for row in entries:
        expected, name = row.split("  ", 1)
        path = (HERE / name).resolve()
        assert path.is_relative_to(HERE) and path.suffix == ".csv" and name not in paths
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
        paths.add(name)
    assert paths and paths == {p.relative_to(HERE).as_posix() for folder in ("results/shift", "shift")
                               for p in (HERE / folder).glob("*.csv")}, "CSV inventory changed"
    print(f"Verified {len(paths)} CSV files.", flush=True)
    for check in CHECKS:
        subprocess.run([sys.executable, "-B", f"shift/src/{check}.py"], cwd=HERE, check=True)
    print("Offline checks passed. No raw downloads, model fits or timings were repeated.")


if __name__ == "__main__":
    main()
