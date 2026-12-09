"""Category classifiers (Text classification 1-2): TF-IDF + logistic regression (SGD).

The 500 paths in category_taxonomy.txt are the class set.
  review classifier : 5 reviews of a query  -> distribution over 500 paths
  product classifier: product document      -> distribution over 500 paths

catalog.json has no category labels; only products that are the gold item of a
training instance have one. The product classifier is trained on those items and
fills in the rest. Labelled items get *out-of-fold* predictions, so every product
carries a predicted (never a gold) distribution: otherwise "has a gold label" would
itself become a feature that tells LambdaRank which products are training items.

Outputs (outputs/<mode>/):
  cat_item_probs.npy            (n_items x 500) float16
  cat_query_probs_{B,C,test}.npy
LambdaRank uses  p_query . p_item  (leaf level) and the same at the top level.
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import KFold

from .utils import (doc_text, get_split, load_data, mode_dir, review_texts, set_seed,
                    split_queries, training_indices)


def top_level_matrix(taxonomy):
    """(500 x n_top) 0/1 matrix mapping each leaf path to its top-level category."""
    tops = sorted({p.split(" > ")[0] for p in taxonomy})
    t2i = {t: i for i, t in enumerate(tops)}
    M = np.zeros((len(taxonomy), len(tops)), np.float32)
    for i, p in enumerate(taxonomy):
        M[i, t2i[p.split(" > ")[0]]] = 1.0
    return M


def make_clf(alpha):
    """Logistic regression trained by SGD (one-vs-rest). A full multinomial L-BFGS
    solver would need ~19 GB for 500 classes x 200k features."""
    return SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-4,
                         n_jobs=-1, random_state=42)


def full_proba(clf, X, n_cls):
    """predict_proba expanded to all n_cls columns (a fold may miss some classes)."""
    P = np.zeros((X.shape[0], n_cls), np.float32)
    P[:, clf.classes_] = clf.predict_proba(X)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="final")
    ap.add_argument("--alpha", type=float, default=1e-5, help="L2 strength")
    ap.add_argument("--max_features", type=int, default=200_000)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    set_seed()

    catalog, train, test, taxonomy = load_data()
    cat2i = {p: i for i, p in enumerate(taxonomy)}
    n_cls = len(taxonomy)
    pos = {x["item_id"]: i for i, x in enumerate(catalog)}
    split = get_split(len(train))
    queries = split_queries(train, test, split)
    tr_idx = training_indices(split, args.mode)
    out = mode_dir(args.mode)
    top = top_level_matrix(taxonomy)

    # ---------------- review -> category
    tr_text = [" ".join(review_texts(train[i])) for i in tr_idx]
    tr_y = np.array([cat2i[train[i]["category_path"]] for i in tr_idx])
    vec_r = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                            max_features=args.max_features, stop_words="english")
    Xr = vec_r.fit_transform(tr_text)
    clf_r = make_clf(args.alpha).fit(Xr, tr_y)
    for name in ("B", "C", "test"):
        inst = queries[name]
        P = full_proba(clf_r, vec_r.transform([" ".join(review_texts(x)) for x in inst]), n_cls)
        np.save(out / f"cat_query_probs_{name}.npy", P.astype(np.float16))
        if name != "test":
            y = np.array([cat2i[x["category_path"]] for x in inst])
            print(f"[category] review clf {name}: leaf acc={(P.argmax(1) == y).mean():.4f} "
                  f"top acc={((P @ top).argmax(1) == top[y].argmax(1)).mean():.4f}")

    # ---------------- product -> category
    docs = [doc_text(x) for x in catalog]
    vec_d = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                            max_features=args.max_features, stop_words="english")
    Xd = vec_d.fit_transform(docs)
    lab_items = np.array([pos[train[i]["item_id"]] for i in tr_idx])
    lab_y = tr_y
    P_items = np.zeros((len(catalog), n_cls), np.float32)
    # out-of-fold for labelled items
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    for f, (a, b) in enumerate(kf.split(lab_items)):
        clf = make_clf(args.alpha).fit(Xd[lab_items[a]], lab_y[a])
        P_items[lab_items[b]] = full_proba(clf, Xd[lab_items[b]], n_cls)
        print(f"[category] product clf fold {f + 1}/{args.folds} done")
    # full model for every other item
    clf_d = make_clf(args.alpha).fit(Xd[lab_items], lab_y)
    other = np.setdiff1d(np.arange(len(catalog)), lab_items)
    P_items[other] = full_proba(clf_d, Xd[other], n_cls)
    np.save(out / "cat_item_probs.npy", P_items.astype(np.float16))
    for name in ("B", "C"):
        inst = queries[name]
        it = np.array([pos[x["item_id"]] for x in inst])
        y = np.array([cat2i[x["category_path"]] for x in inst])
        print(f"[category] product clf {name} gold items: leaf acc="
              f"{(P_items[it].argmax(1) == y).mean():.4f}")


if __name__ == "__main__":
    main()
