#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -eq 0 ]]; then
    echo "Usage: $0 configs/<experiment>.json [--check]" >&2
    exit 2
fi
if [[ ! -d data ]]; then
    echo "Place the dataset under data/ as shown in README.md before running Docker." >&2
    exit 1
fi
mkdir -p results
docker build --tag pang:cuda .
exec docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    --volume "$PWD/data:/opt/pang/data:ro" \
    --volume "$PWD/results:/opt/pang/results" \
    pang:cuda "$@"
