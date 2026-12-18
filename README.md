# DATA304 Final Project: Which Product Are These Reviews About?

Giyeon Gwon (2024320376)

Given five reviews of one product, return ten product IDs from a 50,000-product catalog,
ranked by likelihood. The metric is Recall@10.

The final submission `2024320376_final.csv` scored **0.74770** on the Kaggle leaderboard.
`bash run.sh` rebuilds that file from the four provided data files.

## Method

Three stages, run in this order by `run.sh`:

1. **Candidate generation.** BM25 with two query formulations (`src/bm25.py`) and a
   fine-tuned bi-encoder (`src/biencoder.py`). The bi-encoder is trained twice: round 1
   uses BM25 hard negatives, round 2 starts again from the MS MARCO checkpoint and also
   uses the round-1 bi-encoder's top-100 as hard negatives (ANCE style). The candidate set
   is the union of the top-100 of BM25-concat, BM25-per-review and the round-2
   bi-encoder, about 190 products per query.
2. **Re-ranking.** Three cross-encoders score every candidate (`src/crossencoder.py`):
   MiniLM-L12 and two ELECTRA-base models trained with seeds 42 and 1337. Input is
   `[CLS] r1 [SEP] ... r5 [SEP] product [SEP]`; the product keeps at least 180 tokens and
   the five reviews share the rest.
3. **Fusion.** LightGBM LambdaRank (`src/ltr.py`) over 36 features: a block of four values
   (score, gap to the query's best, z-score, rank) for each of BM25-concat,
   BM25-per-review, bi-encoder round 2, bi-encoder round 1 and the three cross-encoders,
   plus category agreement from TF-IDF classifiers (`src/category.py`), brand mention,
   title overlap and product length. 1500 trees, learning rate 0.02, 63 leaves.

Data split (seed 42, `outputs/common/split.json`): `train_gold.json` is split into
A (16,000, trains the neural models and classifiers), B (2,000, trains LambdaRank only)
and C (2,000, development). In final mode the neural models are retrained on A+C.

No test-time post-processing is applied. The one-to-one constraint in `src/ltr.py`
(`--one_to_one`) is off by default; it did not help on C.

## Reproducing the submission

Tested on one NVIDIA L4 24GB (AWS ml.g6.2xlarge, 8 vCPU, 32 GB RAM), Python 3.10.
The full final run takes about 19 to 20 GPU hours, most of it cross-encoder
scoring of the test set.

```bash
git clone https://github.com/GiyeonGwon/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
```

(`run.sh` also checks the packages at start and installs `requirements.txt` with the
interpreter it uses if any are missing.)

Put the provided files in `data/` (they are not committed):

```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

Then run

```bash
bash run.sh
```

The submission is written to `outputs/final/2024320376_final.csv`.

`run.sh` skips a stage whose output already exists, so an interrupted run can be resumed
by running it again (`FORCE=1 bash run.sh` reruns everything). Pretrained checkpoints are
downloaded from Hugging Face on the first run.

Other options:

- `bash run.sh dev`: trains the neural models on A only and prints validation scores on C.
- `SKIP_ZEROSHOT=1`: skips the zero-shot bi-encoder baseline, which is only used for the
  results table and not by the final model.
- `WITH_CE4=1`: adds a fourth cross-encoder (ELECTRA, seed 2026). This is the ablation in
  the report (0.7431); the default three-model setup is the final submission.
- `sagemaker_run.ipynb` runs the same script from a SageMaker notebook cell.

Seeds: Python `random`, NumPy, PyTorch and CUDA are fixed to 42 in `src/utils.py`
(`set_seed`), LightGBM uses `random_state=42, deterministic=True`, and `PYTHONHASHSEED=42`
is exported in `run.sh`. The second ELECTRA model uses the fixed seed 1337.

The neural stages are trained on GPU, and cuDNN kernels are not bit-exact across GPU
types or driver versions, so a rerun from scratch on other hardware gives scores close to,
but not necessarily identical with, the submitted file. The LambdaRank stage is CPU-only and
uses fixed settings (`lightgbm==4.7.0`, `random_state=42`, `deterministic=True`, 8 threads);
the ranking it outputs still depends on the exact cross-encoder scores it is given.

Each stage also writes its own Kaggle-format file, used for the results table below:
`outputs/common/submission_bm25_concat.csv`, `outputs/final/submission_bi_zeroshot.csv`,
`submission_bi.csv`, `submission_bi2.csv`, `submission_ce.csv`, `submission_ce2.csv`,
`submission_ce3.csv`.

## Pretrained models and data

| Role | Checkpoint | Fine-tuning data on the model card |
|---|---|---|
| Bi-encoder | [sentence-transformers/msmarco-bert-base-dot-v5](https://huggingface.co/sentence-transformers/msmarco-bert-base-dot-v5) | MS MARCO |
| Cross-encoder 1 | [cross-encoder/ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) | MS MARCO passage ranking |
| Cross-encoders 2, 3 | [cross-encoder/ms-marco-electra-base](https://huggingface.co/cross-encoder/ms-marco-electra-base) | MS MARCO passage ranking |

None of them was fine-tuned on Amazon product data. Only the provided files are used.
There are no LLM API calls in this repository and no review text leaves the machine.

## Results

Kaggle public leaderboard, Recall@10:

| Method | Recall@10 |
|---|---|
| BM25, concatenated query | 0.43 |
| Bi-encoder, zero-shot | 0.40 |
| Bi-encoder, fine-tuned (list-wise loss) | 0.60 |
| + MiniLM cross-encoder re-ranking | 0.68 |
| + LambdaRank fusion | 0.6999 |
| + longer training (bi-encoder 4 epochs, CE 3 epochs) | 0.7229 |
| Round-2 bi-encoder candidates, 3 cross-encoders + LambdaRank | 0.7349 |
| **+ tuned LambdaRank and round-1 bi-encoder features (final)** | **0.7477** |
| Ablation: 4 cross-encoders | 0.7431 |

Development results on split C (models trained on A only):

| Method | Recall@10 |
|---|---|
| BM25 concat | 0.4100 |
| Bi-encoder round 1 / round 2 | 0.5655 / 0.6175 |
| MiniLM cross-encoder | 0.6585 |
| ELECTRA cross-encoder | 0.6980 |
| LambdaRank, tuned (final setup) | 0.7120 |

## Files

```
run.sh                 full pipeline
src/utils.py           seeds, data loading, splits, evaluation, submission writer
src/bm25.py            stage 1, BM25
src/biencoder.py       stage 1, bi-encoder training and retrieval
src/category.py        category classifiers (LambdaRank features)
src/crossencoder.py    stage 2, cross-encoder training and scoring
src/ltr.py             stage 3, LambdaRank and the final csv
src/topup.py           helper used once to rescore ce4 on the final candidate grid (ablation only)
sagemaker_run.ipynb    runs run.sh on a SageMaker notebook
```
