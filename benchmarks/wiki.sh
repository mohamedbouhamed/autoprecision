#!/bin/sh
set -eu
mkdir -p .cache/qwen
curl -fsSL --retry 2 -o '.cache/#1.parquet' 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/{train,test}-00000-of-00001.parquet'
curl -fsSL --retry 2 --output-dir .cache/qwen -O 'https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/{config.json,tokenizer.json,tokenizer_config.json,model.safetensors}'
