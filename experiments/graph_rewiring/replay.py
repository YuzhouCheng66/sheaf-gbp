"""Rebuild tables or replay all successful graph experiments in a fresh directory."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = Path("results/shift")
STAGES = (("bench", "fit", 8), ("train", "syn", 9), ("train", "road", 6),
          ("panel", "panel", 8), ("alt", "alt", 6), ("width", "width", 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="new output directory, outside this package")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--tables", action="store_true", help="reuse the saved prediction records")
    choice.add_argument("--inputs", type=Path, help="directory with the four pinned PeMS inputs")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(ROOT) or scratch.exists():
        parser.error("scratch must be a new directory outside this package")
    if not __debug__:
        parser.error("run with Python assertions enabled")
    inputs = []
    if args.inputs is not None:
        with (ROOT / RESULTS / "jo-source.csv").open(newline="") as src:
            for row in csv.DictReader(src):
                p = args.inputs / row["file"]
                with p.open("rb") as data:
                    if hashlib.file_digest(data, "sha256").hexdigest() != row["sha256"]:
                        parser.error(f"unexpected bytes in {p.name}")
                inputs.append(p)
        if len(inputs) != 4:
            parser.error("expected four pinned PeMS inputs")
    scratch.mkdir(parents=True)
    (scratch / RESULTS).mkdir(parents=True)
    env = os.environ.copy()
    for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB_MAXIMUM"):
        env[key + "_NUM_THREADS" if key != "VECLIB_MAXIMUM" else "VECLIB_MAXIMUM_THREADS"] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("PYTHONPATH", None)

    def run(name, *params):
        cmd = [sys.executable, "-B", str(ROOT / "shift/src" / f"twig{name}.py"), *map(str, params)]
        subprocess.run(cmd, cwd=scratch, env=env, check=True)

    if args.tables:
        shards = [f"{group}{i}" for _, group, n in STAGES for i in range(n)]
        for tag in [*shards, "speed", "stop"]:
            path = RESULTS / f"twig-{tag}.csv"
            shutil.copyfile(ROOT / path, scratch / path)
    else:
        target = scratch / "private/jo"
        target.mkdir(parents=True)
        for p in inputs:
            shutil.copyfile(p, target / p.name)
        so = scratch / "bench.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off",
                        "-fPIC", "-shared", str(ROOT / "shift/src/twigspeed.cpp"),
                        "-o", str(so)], cwd=scratch, env=env, check=True)
        for script, group, n in STAGES:
            for part in range(n):
                run(script, group, part, n)
        run("speed", so)
        run("stop", so)
    run("report")
    print("Tables written in", scratch / RESULTS)


if __name__ == "__main__":
    main()
