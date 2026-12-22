#!/usr/bin/env bash
# Downloads the punctuation model (Apache-2.0, ~300 MB) into a folder, pinned to one commit and
# checked against its SHA-256. Usage: punctuation/download-model.sh [folder]
set -euo pipefail

dir="${1:-models/punctuation}"
base="https://huggingface.co/Horizon-Labs/multilingual-punctuation-truecase-small/resolve/7659418dcd2c0e44ecc6da3ea92e8443e3cf0f85"

mkdir -p "$dir"
fetch() {   # remote path, sha256
    local file="$dir/${1##*/}"
    if ! echo "$2  $file" | sha256sum --check --status 2>/dev/null; then
        curl --fail --location --show-error --silent --output "$file.part" "$base/$1"
        echo "$2  $file.part" | sha256sum --check --status || { rm -f "$file.part"; echo "bad checksum: $1" >&2; exit 1; }
        mv "$file.part" "$file"
    fi
    chmod 644 "$file"   # the container reads it as another user
    echo "ok: $file"
}
fetch config.json 968fa6c797aa9048264d6be3765d462efa27639df5d6a580aef3e8bb187d60dc
fetch tokenizer.json f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a
fetch onnx/model_quantized.onnx a732af171c17413f709d2a37550353cb92d0f07412fc5b7ed0cf7e34efa1ec57
