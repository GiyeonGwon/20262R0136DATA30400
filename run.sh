#!/usr/bin/env bash
# Full pipeline: reproduces the Kaggle submission from the raw data.
#   bash run.sh            -> final mode (neural models trained on A+C, LambdaRank on B)
#                             writes outputs/final/2024320376_final.csv (Kaggle 0.74770)
#   bash run.sh dev        -> development mode (neural models trained on A, evaluated on C)
# A stage whose output already exists is skipped, so an interrupted run (e.g. the
# SageMaker notebook auto-stopped) continues where it stopped. FORCE=1 reruns everything.
# Environment variables: PYTHON (interpreter), DATA_DIR (default data), OUT_DIR (default outputs),
#                        STUDENT_ID (default 2024320376), SKIP_ZEROSHOT=1, FORCE=1, WITH_CE4=1,
#                        BI_EPOCHS (default 4), CE_EPOCHS (default 3), CE2_EPOCHS (default 2)
set -euo pipefail
MODE="${1:-final}"
OUT="${OUT_DIR:-outputs}"
DATA="${DATA_DIR:-data}"
export STUDENT_ID="${STUDENT_ID:-2024320376}"
for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  if [[ ! -f "$DATA/$f" ]]; then echo "missing $DATA/$f (see data/README.md)" >&2; exit 1; fi
done
PY="${PYTHON:-python}"
if ! "$PY" -c "import torch" 2>/dev/null; then          # SageMaker: use the PyTorch conda env
  for c in /home/ec2-user/anaconda3/envs/pytorch_p310/bin/python /home/ec2-user/anaconda3/envs/pytorch*/bin/python; do
    if [[ -x "$c" ]] && "$c" -c "import torch" 2>/dev/null; then PY="$c"; break; fi
  done
fi
echo "python: $PY"
if ! "$PY" -c "import torch, transformers, numpy, scipy, sklearn, lightgbm, tqdm" 2>/dev/null; then
  echo "installing missing packages from requirements.txt"
  "$PY" -m pip install -q -r requirements.txt
fi
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

done_() { [[ "${FORCE:-0}" != "1" && -e "$1" ]]; }

echo "== [1/10] BM25 retrieval (both query formulations) =="
if done_ "$OUT/common/bm25_review_max_test.npy"; then echo "skip (done)"; else "$PY" -m src.bm25; fi

echo "== [2/10] category classifiers =="
if done_ "$OUT/$MODE/cat_item_probs.npy"; then echo "skip (done)"; else "$PY" -m src.category --mode "$MODE"; fi

echo "== [3/10] bi-encoder: zero-shot baseline (report) =="
if [[ "${SKIP_ZEROSHOT:-0}" == "1" ]] || done_ "$OUT/$MODE/submission_bi_zeroshot.csv"; then echo "skip"; else
  "$PY" -m src.biencoder --mode "$MODE" --epochs 0 --tag bi_zeroshot; fi

echo "== [4/10] bi-encoder: fine-tuning (list-wise + category/brand aspects) =="
if done_ "$OUT/$MODE/submission_bi.csv"; then echo "skip (done)"; else "$PY" -m src.biencoder --mode "$MODE" --epochs "${BI_EPOCHS:-4}"; fi

echo "== [5/10] bi-encoder: round 2 (ANCE-style hard negatives from round 1) =="
if done_ "$OUT/$MODE/submission_bi2.csv"; then echo "skip (done)"; else
  "$PY" -m src.biencoder --mode "$MODE" --epochs "${BI_EPOCHS:-4}" --tag bi2 --hard_source both --hard_from bi; fi

export BI_TAG=bi2   # candidates and dense features below come from the round-2 bi-encoder

echo "== [6/10] cross-encoder 1: MiniLM, fine-tuning and re-ranking =="
if done_ "$OUT/$MODE/models/ce/config.json"; then echo "skip train (done)"; else "$PY" -m src.crossencoder train --mode "$MODE" --epochs "${CE_EPOCHS:-3}"; fi
if done_ "$OUT/$MODE/submission_ce.csv"; then echo "skip score (done)"; else "$PY" -m src.crossencoder score --mode "$MODE"; fi

echo "== [7/10] cross-encoder 2: electra-base, fine-tuning and re-ranking =="
if done_ "$OUT/$MODE/models/ce2/config.json"; then echo "skip train (done)"; else
  "$PY" -m src.crossencoder train --mode "$MODE" --tag ce2 --model cross-encoder/ms-marco-electra-base \
        --epochs "${CE2_EPOCHS:-2}" --batch_groups 2; fi
if done_ "$OUT/$MODE/submission_ce2.csv"; then echo "skip score (done)"; else
  "$PY" -m src.crossencoder score --mode "$MODE" --tag ce2 --score_bs 128; fi

echo "== [8/10] cross-encoder 3: electra-base, second seed (ensemble member) =="
if done_ "$OUT/$MODE/models/ce3/config.json"; then echo "skip train (done)"; else
  "$PY" -m src.crossencoder train --mode "$MODE" --tag ce3 --model cross-encoder/ms-marco-electra-base \
        --epochs "${CE2_EPOCHS:-2}" --batch_groups 2 --seed 1337; fi
if done_ "$OUT/$MODE/submission_ce3.csv"; then echo "skip score (done)"; else
  "$PY" -m src.crossencoder score --mode "$MODE" --tag ce3 --score_bs 128; fi

echo "== [9/10] cross-encoder 4: electra-base, third seed (WITH_CE4=1 only) =="
CE_TAGS=ce,ce2,ce3
if [[ "${WITH_CE4:-0}" == "1" ]]; then
  # A 4th seed did not improve the leaderboard (0.74770 -> 0.74307); kept for the ablation.
  if done_ "$OUT/$MODE/models/ce4/config.json"; then echo "skip train (done)"; else
    "$PY" -m src.crossencoder train --mode "$MODE" --tag ce4 --model cross-encoder/ms-marco-electra-base \
          --epochs "${CE2_EPOCHS:-2}" --batch_groups 2 --seed 2026; fi
  if done_ "$OUT/$MODE/submission_ce4.csv"; then echo "skip score (done)"; else
    "$PY" -m src.crossencoder score --mode "$MODE" --tag ce4 --score_bs 128; fi
  CE_TAGS=ce,ce2,ce3,ce4
else echo "skip"; fi

echo "== [10/10] LambdaRank fusion (cross-encoders + round-1 bi features) and submission =="
"$PY" -m src.ltr --mode "$MODE" --ce_tags "$CE_TAGS" --extra_bi_tags bi \
      --n_estimators 1500 --learning_rate 0.02 --num_leaves 63

echo "done. submission: $OUT/$MODE/${STUDENT_ID}_final.csv"
