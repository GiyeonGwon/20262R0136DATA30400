# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of the same product, return 10 product IDs from a 50,000-product
catalog, ranked by likelihood. Metric: Recall@10.

## Pipeline

```
                    ┌──────────── BM25 (concat query) ────────┐
5 reviews ──────────┼──────────── BM25 (per-review query) ────┼─► union of top-k ─► cross-encoder ─► LambdaRank ─► top-10
                    └── bi-encoder (list-wise + aspect FT) ───┘     candidates       (list-wise FT)    (all signals)
                                                                                         ▲
                              category classifiers (review / product) ───────────────────┘
```

| Stage | Script | Model / method | Trained on |
|---|---|---|---|
| 1a | `src/bm25.py` | BM25 (k1=1.2, b=0.75, title/brand boosted), two query formulations | - |
| 1b | `src/biencoder.py` | `sentence-transformers/msmarco-bert-base-dot-v5`, mean pooling, dot product. Loss: list-wise softmax CE (gold + in-batch + BM25 hard negatives) + 0.1·category CE + 0.1·brand CE | A (dev) / A+C (final) |
| 2 | `src/crossencoder.py` | `cross-encoder/ms-marco-MiniLM-L12-v2`. Input `[CLS] r1 [SEP] … r5 [SEP] product [SEP]`, token_type 0/1, review token water-filling, product ≥180 tokens. Loss: list-wise softmax CE over gold + 15 hard negatives from stage 1 | A / A+C |
| aux | `src/category.py` | TF-IDF + logistic regression (SGD) over the 500 taxonomy paths, for reviews and for products (out-of-fold for labelled products) | A / A+C |
| 3 | `src/ltr.py` | LightGBM LambdaRank over 24 features (BM25 ×2, bi-encoder, cross-encoder, category agreement, brand mention, title overlap, …) | B |

### Data split (`outputs/common/split.json`, seed 42)
`train_gold.json` (20,000 instances, every gold product distinct) is split into
- **A** 16,000: training the neural models and classifiers
- **B** 2,000: training LambdaRank only. The neural models never see B, so their scores on B
  look like their scores on the test set.
- **C** 2,000: development check (dev mode). In final mode C is added to A for training.

### Pretrained models and data policy
| Model | Base | Fine-tuning data (model card) |
|---|---|---|
| [sentence-transformers/msmarco-bert-base-dot-v5](https://huggingface.co/sentence-transformers/msmarco-bert-base-dot-v5) | bert-base-uncased (BookCorpus + Wikipedia) | 500K (query, answer) pairs of MS MARCO (Bing web search) |
| [cross-encoder/ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) | microsoft/MiniLM-L12-H384-uncased | MS MARCO passage ranking |

Neither model was fine-tuned on Amazon product data. No external data and no LLM API
calls are used anywhere in this repository.

## How to reproduce

```bash
git clone https://github.com/GiyeonGwon/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt in data/
STUDENT_ID=<your_id> bash run.sh          # final submission
STUDENT_ID=<your_id> bash run.sh dev      # development run with validation scores on C
```

The final file is `outputs/final/<STUDENT_ID>_final.csv`. Every stage also writes its own
Kaggle file for the results table:

| File | Method |
|---|---|
| `outputs/common/submission_bm25_concat.csv` / `_review.csv` | BM25 |
| `outputs/<mode>/submission_bi_zeroshot.csv` | dense retrieval, zero-shot |
| `outputs/<mode>/submission_bi.csv` | dense retrieval, fine-tuned with LTR loss |
| `outputs/<mode>/submission_ce.csv` | + cross-encoder re-ranking |
| `outputs/<mode>/<STUDENT_ID>_final.csv` | + LambdaRank fusion |

### On the course SageMaker notebook (NVIDIA L4 24GB)
Open `sagemaker_run.ipynb` with the `conda_pytorch` kernel and run the cells in order. It
clones/pulls the code, reinstalls packages (they are lost when the notebook stops), keeps
Hugging Face downloads in `/home/ec2-user/SageMaker/hf`, and runs `run.sh` from a cell so
the notebook does not auto-stop. Finished stages are skipped on a rerun (`FORCE=1` to redo).

Hardware: one NVIDIA L4 24GB (ml.g6.2xlarge, 8 vCPU, 32 GB RAM). Defaults are sized for it. Random seeds are fixed to 42 (Python, NumPy, PyTorch, CUDA,
LightGBM). Each script can also be run alone, e.g. `python -m src.biencoder --mode dev --lambda_cat 0`
for an ablation; `--help` lists all options.

## Validation results (split C, dev mode, 2026-12-09)

| Method | Recall@10 (C) | Recall@200 (C) | Kaggle |
|---|---|---|---|
| BM25 concat | 0.4100 | 0.8210 | |
| BM25 per-review | 0.3760 | 0.7920 | |
| Bi-encoder zero-shot (MS MARCO) | 0.3760 | 0.8040 | |
| Bi-encoder fine-tuned (list-wise + aspects) | 0.5655 | 0.9405 | |
| + cross-encoder re-ranking (candidates/query 194, candidate recall 0.9425) | 0.6585 | - | |
| + LambdaRank fusion | 0.6685 | - | |

Category classifiers: reviews leaf acc 0.6115 / top-level 0.7905, products leaf acc 0.7720.
