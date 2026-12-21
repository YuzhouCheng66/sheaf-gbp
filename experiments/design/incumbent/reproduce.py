"""Replay the public pairing studies and four-cycle controls on a Linux compute node.

Requires an unused working directory, network access to the pinned score tables,
GNU C++17, Python 3.11+, NumPy, SciPy, PyArrow, scikit-learn and Clarabel.
Run with assertions enabled. This does not execute the two superseded failed jobs
or the earlier studies in adjacent directories. Recorded timing columns are machine-specific.
"""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="fresh work and output directory")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=1,
                        help="concurrent trial shards per stage (default 1)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without Python optimization so trial assertions are checked")
    here = Path(__file__).resolve().parent
    base = here if (here / "shift/src").is_dir() else here.parent
    src = base / "shift/src"
    verifier = here / "aggregate.py"
    wd = args.directory.absolute()
    wd.mkdir(mode=0o700, parents=True, exist_ok=False)
    wd = wd.resolve()
    out = wd / "results/shift"
    out.mkdir(parents=True)
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["TMPDIR"] = str(wd)
    env["PYTHONPATH"] = os.pathsep.join([str(src), *filter(None, [env.get("PYTHONPATH")])])
    compiler = env.get("CXX", "g++")
    for name, variable in (("larchrate", "RATE_SO"), ("larchsafe", "SAFE_SO"),
                           ("aspen", "ASPEN_SO"), ("aspents", "TS_SO"),
                           ("aspenfactor", "F_SO"), ("aspenrestart", "RE_SO"), ("aspenstress", None), ("aspencycle", None)):
        exe = wd / (name + (".so" if variable else ""))
        build = [compiler, "-std=c++17", "-O3"]
        if variable:
            build += ["-fPIC", "-shared"]
            env[variable] = str(exe)
        subprocess.run([*build, str(src / (name + ".cpp")), "-o", str(exe)],
                       cwd=wd, env=env, check=True)

    def run(script, n=None, *extra):
        # The original shard count controls record order, even with one worker.
        jobs = [[str(i), str(n), *extra] for i in range(n)] if n else [list(extra)]
        for start in range(0, len(jobs), args.workers):
            procs = []
            try:
                for argv in jobs[start:start + args.workers]:
                    cmd = [sys.executable, "-Bu", str(src / (script + ".py")), *argv]
                    procs.append(subprocess.Popen(cmd, cwd=wd, env=env))
            finally:
                codes = [proc.wait() for proc in procs]
            if any(codes):
                raise RuntimeError((script, extra, start, codes))
        print("Finished", script, *extra, flush=True)

    def snapshot(filename):
        # Row order determines assignment to seeds and workers.
        def read(root):
            with (root / filename).open(newline="") as f:
                return list(csv.DictReader(f))
        if read(out) != read(base / "results/shift"):
            raise RuntimeError("Snapshot or ordering mismatch in " + filename)

    # Only WILD (index 6) from the older download script is consumed here.
    run("larchget", None, "6")
    snapshot("larch-get6.csv")
    run("aspenget")
    snapshot("aspen-get0.csv")
    run("aspenschema")
    snapshot("aspen-schema0.csv")
    run("aspenplay", 10)
    for i in range(10):
        snapshot(f"aspen-wcache{i}.csv")
    for tag in ("local", "fresh"):
        run("aspenrun", 10, tag)
    for script, shards in (("aspenaway", 10), ("aspenacross", 9)):
        for stage in ("fit", "run"):
            run(script, shards, stage)
    run("aspenfactor", 10)
    run("aspenedge", 10)
    run("aspenrestart", 10)
    for stage in ("fit", "run"):
        run("aspensame", 10, stage)
    run("aspenmoment", 10)
    run("aspencert")
    snapshot("aspen-cert0.csv")
    for i in range(10):
        with (out / f"aspen-stress{i}.csv").open("xb") as f:
            subprocess.run([str(wd / "aspenstress"), str(i)], cwd=wd, env=env, stdout=f, check=True)
    for i in range(12):
        trial = subprocess.run([str(wd / "aspencycle"), str(i)], cwd=wd, env=env,
                               stdout=subprocess.PIPE, check=True).stdout
        with (out / f"aspen-cycle{i % 10}.csv").open("xb" if i < 10 else "ab") as f:
            f.write(trial if i < 10 else trial.split(b"\n", 1)[1])
    print("Finished aspencycle", flush=True)

    # Apply the same trial checks and aggregation without modifying the evidence
    # or manufacturing PBS manifests and accounting records for a local run.
    spec = importlib.util.spec_from_file_location("aspen_checks", verifier)
    checks = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(checks)
    checks.root, checks.data = wd, out
    checks.save()
    print("Trial files", out, "\nRecomputed summary", wd / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
