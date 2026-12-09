#!/usr/bin/env bash
# Full pipeline: reproduces the Kaggle submission from the raw data.
#   bash run.sh            -> final mode (neural models trained on A+C, LambdaRank on B)
#   bash run.sh dev        -> development mode (neural models trained on A, evaluated on C)
# A stage whose output already exists is skipped, so an interrupted run (e.g. the
# SageMaker notebook auto-stopped) continues where it stopped. FORCE=1 reruns everything.
# Environment variables: DATA_DIR (default data), OUT_DIR (default outputs),
#                        STUDENT_ID (submission file name), SKIP_ZEROSHOT=1, FORCE=1
set -euo pipefail
MODE="${1:-final}"
OUT="${OUT_DIR:-outputs}"
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

done_() { [[ "${FORCE:-0}" != "1" && -e "$1" ]]; }

echo "== [1/6] BM25 retrieval (both query formulations) =="
if done_ "$OUT/common/bm25_review_max_test.npy"; then echo "skip (done)"; else python -m src.bm25; fi

echo "== [2/6] category classifiers =="
if done_ "$OUT/$MODE/cat_item_probs.npy"; then echo "skip (done)"; else python -m src.category --mode "$MODE"; fi

echo "== [3/6] bi-encoder: zero-shot baseline (report) =="
if [[ "${SKIP_ZEROSHOT:-0}" == "1" ]] || done_ "$OUT/$MODE/submission_bi_zeroshot.csv"; then echo "skip"; else
  python -m src.biencoder --mode "$MODE" --epochs 0 --tag bi_zeroshot; fi

echo "== [4/6] bi-encoder: fine-tuning (list-wise + category/brand aspects) =="
if done_ "$OUT/$MODE/submission_bi.csv"; then echo "skip (done)"; else python -m src.biencoder --mode "$MODE"; fi

echo "== [5/6] cross-encoder: fine-tuning and re-ranking =="
if done_ "$OUT/$MODE/models/ce/config.json"; then echo "skip train (done)"; else python -m src.crossencoder train --mode "$MODE"; fi
if done_ "$OUT/$MODE/submission_ce.csv"; then echo "skip score (done)"; else python -m src.crossencoder score --mode "$MODE"; fi

echo "== [6/6] LambdaRank fusion and submission =="
python -m src.ltr --mode "$MODE"

echo "done. submission: $OUT/$MODE/${STUDENT_ID:-studentID}_final.csv"
