#!/bin/bash
# Numerical checks, never fetch raw material or write into the release.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
python3 -B - <<'PY'
import hashlib
from pathlib import Path
assert __debug__
manifest=Path("MANIFEST.sha256").read_text().splitlines()
for line in manifest:
    h,p=line.split("  ",1)
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
print("PASS release checksums",len(manifest))
PY
python3 -B code/verify_rank.py
python3 -B code/listwise.py check 32
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -R results "$tmp"
cd "$tmp"
python3 -B "$here/code/batch.py"
python3 -B "$here/code/exact.py"
python3 -B "$here/code/stable.py"
python3 -B "$here/code/device.py"
for x in qa qa-confirm last-test last-confirm qa-cpu;do
    python3 -B "$here/qa/report.py" "results/$x"
done
python3 -B "$here/code/cost.py"
python3 -B "$here/theory/enumerate_bridge.py" --out finite
python3 -B "$here/theory/enumerate_rule.py" --out finite
python3 -B "$here/theory/interactive.py" --out finite
python3 -B - "$here" <<'PY'
import sys, csv, math, json
from pathlib import Path
import numpy as np
orig=Path(sys.argv[1])
for f in (orig/'theory/finite').iterdir():
    assert f.read_bytes()==(Path('finite')/f.name).read_bytes(),f
def equal(x,y):
    if x==y:return True
    try:
        x,y=float(x),float(y)
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-9)
    except ValueError:return False
n=0
for pat in ['*-cost*.csv','*-order.csv','device-*.csv','target-mask.csv','target-exact.csv','target-routing.csv','*/paired.csv','*/summary.csv','saturation.csv']:
    for f in Path('results').glob(pat):
        old=csv.DictReader((orig/f).open())
        new=csv.DictReader(f.open())
        assert old.fieldnames==new.fieldnames
        for r,s in zip(old,new,strict=True):
            for k,v in r.items():
                if k!='extra_us':assert equal(v,s[k]),(f,k,v,s[k])
        n+=1
for x in Path('results').glob('*/charges.json'):
    assert json.loads(x.read_text())==json.loads((orig/x).read_text())
for f in ['target-stable.npz']:
    a=np.load('results/'+f);b=np.load(orig/'results'/f)
    assert all(np.allclose(a[k],b[k]) for k in b.files)
print("PASS tables",n,"and exact finite controls")
PY
