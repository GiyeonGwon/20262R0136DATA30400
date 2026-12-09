"""Stage 1a: BM25 lexical retrieval over the full catalog (Search 1-2, BM25).

Two query formulations (both later used as LambdaRank features):
  concat : the 5 reviews joined into one long query, query term weight log(1+qtf)
  review : each review is a separate query; its score vector is divided by its own
           maximum (so one long review cannot dominate) and the 5 vectors are summed

Index: a sparse (n_items x vocab) matrix whose entries are already BM25 term weights
    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
so scoring a query is one sparse matrix product.

Outputs (outputs/common/):
  bm25_index.pkl                      vectorizer vocabulary + weight matrix
  bm25_{concat,review}_{split}.npz    top-K catalog indices + scores per query
  bm25_review_max_{split}.npy         per-review max score (to rescore candidates later)
  submission_bm25_{concat,review}.csv Kaggle file for the report table
"""
import argparse
import pickle
import re

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from tqdm import tqdm

from .utils import (SPLITS, clean_text, common_dir, get_split, load_data, recall_at_k,
                    review_texts, save_run, set_seed, split_queries, topk_indices,
                    write_submission)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)+")
STOP = frozenset(ENGLISH_STOP_WORDS)


def analyzer(text: str):
    """Lowercase alphanumeric tokens, stopwords removed, numbers kept.
    Model codes such as 'RG-1400' also produce the joined token 'rg1400'."""
    text = text.lower()
    toks = [t for t in _TOKEN_RE.findall(text) if t not in STOP]
    toks += [re.sub(r"[-./]", "", c) for c in _COMPOUND_RE.findall(text)]
    return toks


def bm25_doc_text(item, title_boost: int = 2, store_boost: int = 2) -> str:
    """BM25F-style field weighting by repeating the short, precise fields."""
    title = clean_text(item.get("title"))
    store = clean_text(item.get("store"))
    return " ".join([title] * title_boost + [store] * store_boost
                    + [clean_text(item.get("features")), clean_text(item.get("description"))])


class BM25Index:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.vec = CountVectorizer(analyzer=analyzer, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()            # n_docs x V
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        norm = self.k1 * (1 - self.b + self.b * dl[rows] / avgdl)
        data = tf.data * (self.k1 + 1) / (tf.data + norm) * self.idf[tf.indices]
        self.W = sp.csr_matrix((data.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)
        self.WT = self.W.T.tocsr()                          # V x n_docs
        return self

    def query_matrix(self, texts, binary=False):
        q = self.vec.transform(texts).astype(np.float32)
        if binary:
            q.data[:] = 1.0
        else:
            q.data = np.log1p(q.data)
        return q.tocsr()

    def score(self, qmat):
        """Dense (n_queries x n_docs) BM25 scores."""
        return (qmat @ self.WT).toarray()

    def score_candidates(self, qvec, cand_idx):
        """BM25 of one query (1 x V sparse) against selected documents."""
        return np.asarray((self.W[cand_idx] @ qvec.T).todense()).ravel()


def retrieve(index, instances, k, batch=64):
    """Returns (concat_idx, concat_scores, review_idx, review_scores, review_max)."""
    n = len(instances)
    c_idx = np.zeros((n, k), np.int32); c_sc = np.zeros((n, k), np.float32)
    r_idx = np.zeros((n, k), np.int32); r_sc = np.zeros((n, k), np.float32)
    r_max = np.zeros((n, 5), np.float32)
    for s in tqdm(range(0, n, batch), desc="bm25"):
        chunk = instances[s:s + batch]
        revs = [review_texts(x) for x in chunk]
        # concat formulation
        S = index.score(index.query_matrix([" ".join(r) for r in revs]))
        top = topk_indices(S, k)
        c_idx[s:s + len(chunk)] = top
        c_sc[s:s + len(chunk)] = np.take_along_axis(S, top, 1)
        # per-review formulation
        flat = [t for r in revs for t in r]
        Sr = index.score(index.query_matrix(flat, binary=True)).reshape(len(chunk), 5, -1)
        mx = Sr.max(axis=2)
        r_max[s:s + len(chunk)] = mx
        Sr = (Sr / np.maximum(mx, 1e-6)[:, :, None]).sum(axis=1)
        top = topk_indices(Sr, k)
        r_idx[s:s + len(chunk)] = top
        r_sc[s:s + len(chunk)] = np.take_along_axis(Sr, top, 1)
    return c_idx, c_sc, r_idx, r_sc, r_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=200, help="candidates kept per query")
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()
    set_seed()

    catalog, train, test, _ = load_data()
    ids = [x["item_id"] for x in catalog]
    pos = {iid: i for i, iid in enumerate(ids)}
    split = get_split(len(train))
    queries = split_queries(train, test, split)
    out = common_dir()

    index = BM25Index(args.k1, args.b).fit([bm25_doc_text(x) for x in catalog])
    print(f"[bm25] index {index.W.shape}, nnz={index.W.nnz:,}")
    with open(out / "bm25_index.pkl", "wb") as f:
        pickle.dump({"vec": index.vec, "W": index.W, "idf": index.idf,
                     "k1": index.k1, "b": index.b}, f)

    for name in SPLITS:
        inst = queries[name]
        c_idx, c_sc, r_idx, r_sc, r_max = retrieve(index, inst, args.k)
        save_run(out / f"bm25_concat_{name}.npz", c_idx, c_sc)
        save_run(out / f"bm25_review_{name}.npz", r_idx, r_sc)
        np.save(out / f"bm25_review_max_{name}.npy", r_max)
        if name != "test":
            gold = [pos[x["item_id"]] for x in inst]
            for tag, idx in (("concat", c_idx), ("review", r_idx)):
                print(f"[bm25:{tag}] {name}: R@10={recall_at_k(idx, gold, 10):.4f} "
                      f"R@100={recall_at_k(idx, gold, 100):.4f} "
                      f"R@{args.k}={recall_at_k(idx, gold, args.k):.4f}")
        else:
            qids = [x["query_id"] for x in inst]
            for tag, idx in (("concat", c_idx), ("review", r_idx)):
                write_submission(out / f"submission_bm25_{tag}.csv", qids,
                                 [[ids[j] for j in row[:10]] for row in idx], ids)


def load_index(path=None):
    path = path or (common_dir() / "bm25_index.pkl")
    with open(path, "rb") as f:
        d = pickle.load(f)
    idx = BM25Index(d["k1"], d["b"])
    idx.vec, idx.W, idx.idf = d["vec"], d["W"], d["idf"]
    idx.WT = idx.W.T.tocsr()
    return idx


if __name__ == "__main__":
    main()
