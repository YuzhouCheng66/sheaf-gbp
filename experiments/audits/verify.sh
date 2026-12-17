#!/bin/bash
# Execute inside an extracted copy of the numerical supplement.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B - <<'PY'
from pathlib import Path
from hashlib import sha256
manifest=Path('MANIFEST.sha256')
if not manifest.is_file():raise FileNotFoundError(manifest)
if manifest.exists():
    lines=manifest.read_text().splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        assert sha256(Path(name).read_bytes()).hexdigest()==digest,name
    print('PASS byte identities',len(lines))
PY
python3 -B archive/build.py
python3 -B tests/retrieval.py
python3 -B context/verify.py
python3 -B audio/verify.py
python3 -B audio/check_second.py
python3 -B audio/check_third.py
python3 -B audio/exact_profile.py
python3 -B tests/livecheck.py
python3 -B tests/derived.py
echo 'PASS numerical supplement'
