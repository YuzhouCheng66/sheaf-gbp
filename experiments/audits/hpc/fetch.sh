#!/bin/bash
set -eu
get() {
    mkdir -p "$(dirname "$1")"
    if [[ ! -s $1 ]]; then
      curl --fail --max-time 300 --retry 2 -sSL "$2" -o "$1.part" && mv "$1.part" "$1" || { echo "FAIL $1" >&2; return 1; }
    fi
    sha256sum "$1"
}
for db in scifact nfcorpus; do
 get private/$db.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$db.zip
done
for spec in mini:cross-encoder/ms-marco-MiniLM-L6-v2:233902d25c440f23af6f7d6e94d2946bac0bee0a bge:BAAI/bge-reranker-base:2cfc18c9415c912f9d8155881c133215df768a70; do
 IFS=: read -r d repo commit <<<"$spec"
 for f in config.json special_tokens_map.json tokenizer_config.json tokenizer.json model.safetensors; do
   get private/$d/$f "https://huggingface.co/$repo/resolve/$commit/$f?download=true"
 done
done
