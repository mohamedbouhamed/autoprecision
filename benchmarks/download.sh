#!/bin/sh
set -eu
mkdir -p .cache/model
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2
fetch() {
    curl --fail --location --retry 2 "$1" -o "$2.part"
    mv "$2.part" "$2"
}
for file in config.json tokenizer_config.json tokenizer.json model.safetensors
do
    fetch "$base/$file" ".cache/model/$file"
done
fetch https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt .cache/input.txt
