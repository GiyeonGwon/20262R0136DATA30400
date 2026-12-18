"""Shared helpers: seeds, data loading, text building, splits, evaluation, submission."""
import csv
import json
import os
import random
import re
from pathlib import Path

import numpy as np

SEED = 42
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
STUDENT_ID = os.environ.get("STUDENT_ID", "2024320376")
TOP_K = 10
BI_TAG = os.environ.get("BI_TAG", "bi")   # which bi-encoder run feeds the cross-encoder / LambdaRank


def set_seed(seed: int = SEED):
    """Fix all random seeds as required by the project guideline."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def load_data(data_dir: Path = DATA_DIR):
    catalog = load_json(data_dir / "catalog.json")
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    taxonomy = [
        line.strip()
        for line in open(data_dir / "category_taxonomy.txt", encoding="utf-8")
        if line.strip()
    ]
    return catalog, train, test, taxonomy


# ---------------------------------------------------------------- text
_VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_HTML_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_text(s) -> str:
    if not s:
        return ""
    s = _VIDEO_RE.sub(" ", s)
    s = _HTML_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def review_texts(instance):
    """List of the 5 cleaned review texts of one query instance."""
    return [clean_text(r.get("text", "")) for r in instance["reviews"]]


def doc_text(item) -> str:
    """Product document: most important fields first (they survive truncation)."""
    parts = [
        clean_text(item.get("title")),
        "Brand: " + clean_text(item.get("store")),
        clean_text(item.get("features")),
        clean_text(item.get("description")),
    ]
    return " | ".join(p for p in parts if p and p != "Brand: ")


# ---------------------------------------------------------------- split
def make_split(n_train: int, n_b: int = int(os.environ.get("SPLIT_B", 2000)),
               n_c: int = int(os.environ.get("SPLIT_C", 2000)), seed: int = SEED):
    """A = neural training, B = LambdaRank training, C = development check.

    Every train instance has a distinct item_id, so a random split never puts the
    same product on two sides.
    """
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_train)
    c = sorted(perm[:n_c].tolist())
    b = sorted(perm[n_c:n_c + n_b].tolist())
    a = sorted(perm[n_c + n_b:].tolist())
    return {"A": a, "B": b, "C": c}


def get_split(n_train: int):
    path = OUT_DIR / "common" / "split.json"
    if path.exists():
        return load_json(path)
    split = make_split(n_train)
    save_json(split, path)
    return split


def training_indices(split, mode: str):
    """Instances the neural models (and classifiers) are trained on."""
    if mode == "dev":
        return list(split["A"])
    if mode == "final":
        return sorted(split["A"] + split["C"])
    raise ValueError(mode)


def mode_dir(mode: str) -> Path:
    d = OUT_DIR / mode
    d.mkdir(parents=True, exist_ok=True)
    return d


def common_dir() -> Path:
    d = OUT_DIR / "common"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- eval / io
def recall_at_k(ranked, gold, k: int = TOP_K) -> float:
    hits = sum(1 for r, g in zip(ranked, gold) if g in list(r[:k]))
    return hits / max(len(gold), 1)


def write_submission(path, query_ids, ranked_item_ids, catalog_ids=None):
    """CSV: query_id,item_id_1,...,item_id_10 (validated like the dummy baseline)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog_set = set(catalog_ids) if catalog_ids is not None else None
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for qid, items in zip(query_ids, ranked_item_ids):
            items = list(dict.fromkeys(items))[:TOP_K]
            assert len(items) == TOP_K, f"{qid}: fewer than {TOP_K} distinct items"
            if catalog_set is not None:
                assert all(i in catalog_set for i in items)
            w.writerow([qid] + items)
    print(f"[submission] wrote {len(query_ids)} rows -> {path}")


def topk_indices(scores: np.ndarray, k: int):
    """Row-wise top-k indices sorted by descending score."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1, kind="stable")
    return part[rows, order]


def save_run(path, idx: np.ndarray, scores: np.ndarray):
    """A retrieval run: per query, top-K catalog indices and their scores."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, idx=idx.astype(np.int32), scores=scores.astype(np.float32))


def load_run(path):
    z = np.load(path)
    return z["idx"], z["scores"]


SPLITS = ("A", "B", "C", "test")


def split_queries(train, test, split):
    """Map split name -> (list of instances, gold catalog-index list or None)."""
    out = {}
    for name in ("A", "B", "C"):
        out[name] = [train[i] for i in split[name]]
    out["test"] = test
    return out
