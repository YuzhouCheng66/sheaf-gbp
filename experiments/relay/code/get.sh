#!/bin/bash
set -euo pipefail
base=https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor
mkdir -p private
for file in train-00000-of-00002 train-00001-of-00002 validation-00000-of-00001;do
  dest=private/$file.parquet
  if [[ ! -s "$dest" ]];then
    curl -fsSL --max-time 340 --retry 3 "$base/$file.parquet" -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
  sha256sum "$dest"
done
