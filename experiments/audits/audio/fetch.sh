#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
commit=26eb9aaf76e81b692f806f9140c2d2777410d7a1
curl --fail --location --retry 3 --show-error --silent \
    "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/$commit" \
    -o raw/fsdd.zip
python3 -B - <<'PY'
import zipfile
with zipfile.ZipFile("raw/fsdd.zip") as z:
    assert z.comment == b"26eb9aaf76e81b692f806f9140c2d2777410d7a1"
PY
