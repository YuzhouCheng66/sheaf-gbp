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
    parser.add_argument("--track", choices=["inventory", "bundles", "language", "all"], default="all")
    parser.add_argument("--weights", type=Path, help="Directory containing separately obtained checkpoints")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__ or args.workers < 1:
        parser.error("Use Python 3.11+, assertions enabled, and a positive worker count")
    work = args.directory.resolve()
    if not args.plan:
        work.mkdir(parents=True, exist_ok=False)
        shutil.copytree(HERE / "shift", work / "shift", ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("private/facet", "results/shift", "private/pulse", "private/loom", "private/grain", "private/form/tab"):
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

    inventory = args.track in ("inventory", "all")
    bundles = args.track in ("bundles", "all")
    language = args.track in ("language", "all")
    if args.weights and (inventory or bundles):
        import hashlib

        def checkpoint(name, folder, expected):
            src = args.weights.resolve() / name
            print(f"Verify {name} and copy to {folder}", flush=True)
            if not args.plan:
                with src.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(f"Unexpected weights for {name}")
                shutil.copyfile(src, work / folder / name)

        checkpoint("tabpfn-v2-classifier-v2_default.ckpt", "private/form/tab",
                   "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49")
        if bundles:
            checkpoint("tabicl-classifier-v2-20260212.ckpt", "private/pulse",
                       "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0")
    if inventory:
        for name in ("loomfetch", "loombook", "loompanel"):
            stage(name)
        fit("loomplan", "loomscore", "loomirt", "loombifit", "loomreg", "loomrisk", "loomnest")
        if args.weights:
            fit("loomtab")
            stage("loomcheck", "--core", "--write")
        stage("loomriskcheck", "--write")
        stage("loomnestcheck", "--write")
    if bundles:
        for name in ("pulsesav", "pulseeng", "pulsepre", "pulsepanel"):
            stage(name)
        fit("pulseplan", "pulsefrozen")
        stage("pulseforecast", "--write")
        fit("pulsescore", "pulseexpert", "pulseaudit", "pulseinfo")
        if args.weights:
            for kind in ("tab", "ref"):
                env["PULSE_CLASSIFIER"] = kind
                fit("pulsetab")
            stage("pulsecheck", "--write")
        stage("pulseinfocheck", "--core", "--write")
    if inventory and bundles:
        fit("calpm")
        stage("calcheck", "--write")
    if language:
        for name in ("loommeta", "loomwino", "loomalign", "loommodels"):
            stage(name)
        fit("loomlm")
        stage("loomlmcheck", "--core", "--write")
        for name in ("grainpre", "grainmatrix", "grainoverlap"):
            stage(name)
        fit("graintrain")
        stage("grainforecast", "--write")
        fit("grainrated", "grainstress")
        stage("graincheck", "--write")
        stage("grainstresscheck", "--write")
    if (inventory or bundles) and not args.weights:
        print("Skipping TabPFN, TabICL and summaries requiring those baselines. See README.md.")

    if not args.plan:
        print(f"New output in {work / 'results/shift'}. Compare against the released tables separately.")


if __name__ == "__main__":
    main()
