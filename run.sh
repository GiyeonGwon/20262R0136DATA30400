#!/usr/bin/env bash
# Full pipeline: reproduces the Kaggle submission from the raw data.
#   bash run.sh            -> final mode (neural models trained on A+C, LambdaRank on B)
#   bash run.sh dev        -> development mode (neural models trained on A, evaluated on C)
# Environment variables: DATA_DIR (default data), OUT_DIR (default outputs),
#                        STUDENT_ID (used in the submission file name)
set -euo pipefail
MODE="${1:-final}"
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "== [1/6] BM25 retrieval (both query formulations) =="
python -m src.bm25

echo "== [2/6] category classifiers =="
python -m src.category --mode "$MODE"

echo "== [3/6] bi-encoder: zero-shot baseline (report) =="
python -m src.biencoder --mode "$MODE" --epochs 0 --tag bi_zeroshot

echo "== [4/6] bi-encoder: fine-tuning (list-wise + category/brand aspects) =="
python -m src.biencoder --mode "$MODE"

echo "== [5/6] cross-encoder: fine-tuning and re-ranking =="
python -m src.crossencoder train --mode "$MODE"
python -m src.crossencoder score --mode "$MODE"

echo "== [6/6] LambdaRank fusion and submission =="
python -m src.ltr --mode "$MODE"

echo "done. submission: ${OUT_DIR:-outputs}/$MODE/${STUDENT_ID:-studentID}_final.csv"
