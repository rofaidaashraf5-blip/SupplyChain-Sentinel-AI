#!/usr/bin/env bash
# Clean the raw export, generate the labelled synthetic layers, load the database.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.data.inspect_dataset
python -m src.data.prepare
python -m src.data.synthetic
python -m src.data.load_db
