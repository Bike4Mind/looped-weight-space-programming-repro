#!/usr/bin/env bash
# Downloads the Maze-Hard train and test splits (HRM release) into data/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
for split in train test; do
  curl -sSfL -o "data/$split.csv" "https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/resolve/main/$split.csv"
done
wc -l data/*.csv
