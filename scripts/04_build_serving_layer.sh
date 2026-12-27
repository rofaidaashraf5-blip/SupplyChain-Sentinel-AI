#!/usr/bin/env bash
# Risk scores, alerts, RAG index and the generated documentation.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.risk.build_risk_scores
python -m src.optimization.recommender
python -m src.rag.retriever
python scripts/06_generate_docs.py
