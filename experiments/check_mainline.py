"""Offline checks for the main experimental tracks. Python 3.11+, no training."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
CHECKS = {
    "gbp_trees": ["shift/src/crownverify.py"],
    "spectrum": ["shift/src/prismverify.py"],
    "short_forms": ["verify.py"],
    "ml_agents": ["verify.py"],
    "graph_rewiring": ["shift/twigverify.py"],
    "sheaf_robotics": ["audit.py"],
    "safe_pairing": ["verify.py"],
    "design": ["relay/S/replay_vision.py", "--check"],
}


def inventory(tracks):
    files = set()
    for line in (BASE / "mainline.sha256").read_text(encoding="utf-8").splitlines():
        digest, label = line.split("  ", 1)
        if Path(label).parts[0] not in tracks:
            continue
        item = (BASE / label).resolve()
        if item in files or not item.is_relative_to(BASE):
            raise ValueError(f"Invalid inventory path {label}")
        with item.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {label}")
        files.add(item)
    for track in tracks:
        if not any(p.is_relative_to(BASE / track) for p in files):
            raise ValueError(f"No inventory entries for {track}")
    print(f"Verified {len(files)} files in {len(tracks)} tracks.", flush=True)


def rows(label):
    with (BASE / label).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def design_checks():
    paired = rows("design/feedback/paired.csv")
    for tag, gain in [("rd", 0.08956477382), ("hg", 0.05765683074)]:
        sample = [r for r in paired if r["archive"] == tag]
        assert len(sample) == len({r["participant"] for r in sample}) == 9
        early = sum(float(r["early"]) for r in sample)
        late = sum(float(r["late"]) for r in sample)
        assert math.isclose(1 - early / late, gain, abs_tol=1e-9)
    trials = rows("design/monotone/summary.csv")
    assert sum(r["study"] == "gbp" for r in trials) == 200
    assert len(rows("design/linear_tree/summary.csv")) == 5
    print("Checked two feedback contrasts, 200 GBP diagnostics and five tree panels.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=CHECKS, action="append", help="select one or more tracks")
    parser.add_argument("--files-only", action="store_true", help="check SHA-256 inventory only")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        parser.error("Use Python 3.11 or newer, with assertions enabled.")
    tracks = list(dict.fromkeys(args.track or CHECKS))
    inventory(tracks)
    if args.files_only:
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for track in tracks:
        commands = [CHECKS[track]]
        if track == "design":
            design_checks()
            commands.append(["relay/S/shift/loom2rebuild/rebuild.py", "check"])
        for cmd in commands:
            print(f"Checking {track} with {' '.join(cmd)}", flush=True)
            subprocess.run([sys.executable, "-B", *cmd], cwd=BASE / track, env=env, check=True)
    print(f"All selected offline checks passed ({len(tracks)} tracks).")


if __name__ == "__main__":
    main()
