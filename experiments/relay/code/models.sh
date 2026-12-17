#!/bin/bash
set -euo pipefail
mkdir -p private
for spec in mini:cross-encoder/ms-marco-MiniLM-L6-v2:233902d25c440f23af6f7d6e94d2946bac0bee0a bge:BAAI/bge-reranker-base:2cfc18c9415c912f9d8155881c133215df768a70; do
 IFS=: read -r d repo commit <<<"$spec"
 mkdir -p "private/$d"
 for f in config.json special_tokens_map.json tokenizer_config.json tokenizer.json model.safetensors; do
   out="private/$d/$f"
   if [[ ! -s "$out" ]];then
     curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$commit/$f?download=true" -o "$out.part"
     mv "$out.part" "$out"
   fi
   sha256sum "$out"
 done
done
