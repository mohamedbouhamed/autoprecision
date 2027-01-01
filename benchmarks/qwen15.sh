#!/bin/sh
set -eu
mkdir -p .cache/qwen15
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  target=".cache/qwen15/$file"
  if [ ! -s "$target" ]; then
    curl -4 -fsSL --retry 4 --connect-timeout 20 --speed-limit 1024 --speed-time 90 -C - -o "$target.part" "https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323/$file"
    mv "$target.part" "$target"
  fi
done
