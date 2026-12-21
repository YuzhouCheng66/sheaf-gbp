"""Replay the nine BIRCH studies on a Linux compute node.

Python 3.11+, NumPy, SciPy, PyArrow, scikit-learn, Clarabel, GNU C++17,
and network access to the frozen public sources are needed. Use an unused
scratch directory. See ../incumbent for the earlier learners.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new scratch directory")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=1,
                        help="maximum simultaneous trial shards (default 1)")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("use Python 3.11 or later with assertions enabled")
    here = Path(__file__).resolve().parent
    base = here if (here / "shift/src").is_dir() else here.parent
    verifier = here / "aggregate.py"
    roots = [base, base.parent / "incumbent"]
    src = [p / "shift/src" for p in roots]

    def locate(relative):
        for root in roots:
            f = root / relative
            if f.is_file():
                return f
        raise FileNotFoundError(relative)

    wd = args.directory.resolve()
    wd.mkdir(mode=0o700, parents=True, exist_ok=False)
    out = wd / "results/shift"
    out.mkdir(parents=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([*map(str, src), *filter(None, [env.get("PYTHONPATH")])])
    env["TMPDIR"] = str(wd)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"

    def compile_one(name, shared=True):
        target = wd / (name + (".so" if shared else ""))
        cmd = [env.get("CXX", "g++"), "-std=c++17", "-O3"]
        if shared:
            cmd.extend(["-fPIC", "-shared"])
        cmd.extend([str(locate("shift/src/" + name + ".cpp")), "-o", str(target)])
        subprocess.run(cmd, cwd=wd, env=env, check=True)
        return str(target)

    def run(name, *args):
        cmd = [sys.executable, "-Bu", str(locate("shift/src/" + name + ".py"))]
        subprocess.run(cmd + list(map(str, args)), cwd=wd, env=env, check=True)

    def shards(name, *extra):
        # Preserve the original ten-way partition, including with one worker.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run, name, i, 10, *extra) for i in range(10)]
            for job in jobs:
                job.result()
        print("Finished", name, *extra, flush=True)

    def snapshot(filename):
        def read(path):
            with path.open(newline="") as f:
                return list(csv.DictReader(f))
        # Table order determines seed offsets and the identities of the shards.
        if read(out / filename) != read(locate("results/shift/" + filename)):
            raise RuntimeError("Snapshot or ordering mismatch in " + filename)

    # The WILD archive is entry 6 in larchget. No TabRepo data are needed.
    run("larchget", 6)
    snapshot("larch-get6.csv")
    run("aspenget")
    snapshot("aspen-get0.csv")
    run("aspenschema")
    snapshot("aspen-schema0.csv")
    shards("aspenplay")
    for i in range(10):
        snapshot(f"aspen-wcache{i}.csv")

    # The WILD grid and the fixed evaluation use distinct compiled steppers.
    env["BIRCH_SO"] = compile_one("birch")
    shards("birchdev")
    env["BIRCH_SO"] = compile_one("birchstream")
    env["ASSIGN_SO"] = compile_one("birchassign")
    env["ASPEN_SO"] = compile_one("aspen")
    for tag in ("test", "new", "other"):
        shards("birchtest", tag)
        if tag != "other":
            for i in range(10):
                snapshot(f"birch-{tag}meta{i}.csv")
    for kernel in ("birchrate", "birchfour"):
        env["BIRCH_SO"] = compile_one(kernel)
        shards(kernel)
    for i in range(10):
        snapshot(f"birch-fourmeta{i}.csv")
    shards("birchcycle")
    run("birchgbp")
    graph = compile_one("birchgraph", shared=False)

    def graph_shard(i):
        with (out / f"birch-graph{i}.csv").open("xb") as f:
            subprocess.run([graph, str(i)], cwd=wd, env=env, stdout=f, check=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(graph_shard, range(10)))
    print("Finished birchgraph", flush=True)

    # Recompute the numerical summary without creating PBS accounting records.
    spec = importlib.util.spec_from_file_location("birch_checks", verifier)
    checks = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(checks)
    checks.root, checks.data = wd, out
    checks.save()
    print("Trial files", out, "\nRecomputed summary", wd / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
