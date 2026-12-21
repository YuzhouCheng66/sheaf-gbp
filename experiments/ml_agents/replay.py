"""Replay in a new directory. Use --plan for a dry run with no writes or network calls."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New scratch directory on the compute node")
    parser.add_argument("--workers", type=int, default=8, help="MPI ranks per parallel stage")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__ or args.workers < 1:
        parser.error("Use Python 3.11+, assertions enabled, and a positive worker count")
    work = args.directory.resolve()
    if not args.plan:
        work.mkdir(parents=True, exist_ok=False)
        shutil.copytree(HERE / "shift", work / "shift", ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("private/facet", "results/shift", "private/quest"):
            (work / path).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(work / "shift/src"))

    def run(*cmd):
        print(shlex.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, cwd=work, check=True, env=env)

    def stage(name, *options, parallel=False):
        prefix = ["mpirun", "-np", str(args.workers)] if parallel else []
        run(*prefix, sys.executable, "-Bu", f"shift/src/{name}.py", *options)

    def fit(*names):
        for name in names:
            stage(name, parallel=True)

    run("g++", "-O3", "-std=c++17", "-fPIC", "-shared", "shift/src/facetplan.cpp",
        "-o", "private/facet/plan.so")

    for name in ("questfetch", "questswe", "questcost"):
        stage(name)
    if not args.plan:
        import csv

        def records(file, fields):
            with file.open(newline="") as f:
                return sorted(tuple(row[k] for k in fields.split()) for row in csv.DictReader(f))

        for label, fields in (("files", "path sha256"), ("scope", "repo difficulty tasks source"),
                              ("swe", "idx sha256"), ("details", "idx sha256")):
            file = Path(f"results/shift/quest-{label}.csv")
            if records(HERE / file, fields) != records(work / file, fields):
                raise ValueError(f"{file} differs from the recorded cohort. Inspect failed downloads.")
    stage("questpanel")
    fit("questcore", "questscore")
    stage("questreserve")
    fit("questcounts", "questcover")
    stage("questthird")
    stage("questbound", "pre", parallel=True)
    fit("questbound")
    for name in ("questcheck", "questsecondcheck", "questcovercheck", "questboundcheck"):
        stage(name, "--write")
    stage("questverify")

    if not args.plan:
        print(f"New output in {work / 'results/shift'}. Compare against the released tables separately.")


if __name__ == "__main__":
    main()
