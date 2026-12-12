"""Stage 3: LightGBM LambdaRank over all signals (Search 2-1, learning to rank).

For every query, the candidate set is the one the cross-encoder scored
(union of BM25-concat, BM25-review and bi-encoder top-k). Each candidate gets a
feature row:
  bm25 concat / bm25 review / bi-encoder / cross-encoder: raw score, gap to the query's
      best score, z-score within the query, rank within the candidates
  category: p_query . p_item at leaf level and at top level, confidence of the query
      classifier, whether the argmax categories agree
  brand: number of the 5 reviews that mention the product's store name
  title overlap: share of title tokens that appear in the reviews
  product: document length, description empty
LambdaRank is trained on split B only: B was never seen by the bi-encoder or the
cross-encoder, so their scores on B behave like their scores on the test set. Training
on data the neural models had learned would teach LambdaRank to trust them too much.

  dev   mode: train on B, report Recall@10 on C (cross-encoder alone vs LambdaRank)
  final mode: train on B, write outputs/final/<STUDENT_ID>_final.csv
"""
import argparse
import re

import lightgbm as lgb
import numpy as np
from tqdm import tqdm

from .bm25 import analyzer, load_index
from .category import top_level_matrix
from .utils import (BI_TAG, STUDENT_ID, doc_text, get_split, load_data, mode_dir, recall_at_k,
                    review_texts, set_seed, split_queries, write_submission, common_dir)

FEATURES = [
    "bm25c", "bm25c_gap", "bm25c_z", "bm25c_rank",
    "bm25r", "bm25r_gap", "bm25r_z", "bm25r_rank",
    "bi", "bi_gap", "bi_z", "bi_rank",
    "ce", "ce_gap", "ce_z", "ce_rank",
    "cat_leaf", "cat_top", "cat_conf", "cat_argmax_eq",
    "brand_mentions", "title_overlap", "doc_len", "desc_empty",
]


def feature_names(ce_tags, bi_tags=()):
    """Base features + a score block for every additional cross-encoder / bi-encoder."""
    return (FEATURES + [f"{t}{suf}" for t in ce_tags[1:] for suf in ("", "_gap", "_z", "_rank")]
            + [f"e_{t}{suf}" for t in bi_tags for suf in ("", "_gap", "_z", "_rank")])


def _block(x):
    """raw, gap to max, z-score, rank (0 = best) of one score vector."""
    gap = x - x.max()
    z = (x - x.mean()) / (x.std() + 1e-6)
    rank = np.empty(len(x), np.float32)
    rank[np.argsort(-x, kind="stable")] = np.arange(len(x))
    return [x, gap, z, rank]


def build_features(name, mode, catalog, instances, bm25, item_emb, top, ce_tags=("ce",), bi_tags=()):
    out = mode_dir(mode)
    bi_extra = [(np.load(out / f"{t}_item_emb.npy").astype(np.float32),
                 np.load(out / f"{t}_query_emb_{name}.npy").astype(np.float32)) for t in bi_tags]
    z = np.load(out / f"{ce_tags[0]}_{name}.npz")
    offsets, items, ce = z["offsets"], z["items"], z["scores"]
    extra = []
    for t in ce_tags[1:]:
        z2 = np.load(out / f"{t}_{name}.npz")
        if not (np.array_equal(z2["offsets"], offsets) and np.array_equal(z2["items"], items)):
            raise SystemExit(f"[ltr] {t}_{name}.npz was scored on different candidates than "
                             f"{ce_tags[0]}_{name}.npz - rescore both with the same --cand_k")
        extra.append(z2["scores"])
    q_emb = np.load(out / f"{BI_TAG}_query_emb_{name}.npy").astype(np.float32)
    r_max = np.load(common_dir() / f"bm25_review_max_{name}.npy")
    p_q = np.load(out / f"cat_query_probs_{name}.npy").astype(np.float32)
    p_i = np.load(out / "cat_item_probs.npy").astype(np.float32)
    p_q_top, p_i_top = p_q @ top, p_i @ top
    stores = [(x.get("store") or "").strip().lower() for x in catalog]
    title_tok = [set(analyzer(x.get("title") or "")) for x in catalog]
    doc_len = np.array([len(doc_text(x).split()) for x in catalog], np.float32)
    desc_empty = np.array([0.0 if (x.get("description") or "").strip() else 1.0 for x in catalog], np.float32)

    X = np.zeros((len(items), len(feature_names(ce_tags, bi_tags))), np.float32)
    for q in tqdm(range(len(instances)), desc=f"features {name}"):
        a, b = offsets[q], offsets[q + 1]
        cand = items[a:b]
        revs = review_texts(instances[q])
        # exact BM25 for every candidate
        s_c = bm25.score_candidates(bm25.query_matrix([" ".join(revs)]), cand)
        qr = bm25.query_matrix(revs, binary=True)
        s_r = np.zeros(len(cand), np.float32)
        for j in range(5):
            s_r += bm25.score_candidates(qr[j], cand) / max(r_max[q, j], 1e-6)
        s_bi = item_emb[cand] @ q_emb[q]
        cols = _block(s_c) + _block(s_r) + _block(s_bi) + _block(ce[a:b])
        cols += [p_i[cand] @ p_q[q], p_i_top[cand] @ p_q_top[q],
                 np.full(len(cand), p_q[q].max()),
                 (p_i[cand].argmax(1) == p_q[q].argmax()).astype(np.float32)]
        low = [r.lower() for r in revs]
        rev_tok = set(t for r in revs for t in analyzer(r))
        bm, to = [], []
        for c in cand:
            st = stores[c]
            if len(st) >= 3:
                pat = re.compile(r"\b" + re.escape(st) + r"\b")
                bm.append(sum(1 for r in low if pat.search(r)))
            else:
                bm.append(0)
            tt = title_tok[c]
            to.append(len(tt & rev_tok) / max(len(tt), 1))
        cols += [np.array(bm, np.float32), np.array(to, np.float32), doc_len[cand], desc_empty[cand]]
        for sc2 in extra:
            cols += _block(sc2[a:b])
        for ie, qe in bi_extra:
            cols += _block(ie[cand] @ qe[q])
        X[a:b] = np.stack(cols, 1)
    return X, offsets, items, ce


def rank_scored(scores, offsets, items):
    """Per query: (items sorted by score, sorted scores)."""
    out = []
    for q in range(len(offsets) - 1):
        sc = scores[offsets[q]:offsets[q + 1]]
        o = np.argsort(-sc, kind="stable")
        out.append((items[offsets[q]:offsets[q + 1]][o], sc[o]))
    return out


def postprocess(scored, banned=frozenset(), one_to_one=False, rounds=3):
    """Optional test-time constraints.
    banned     : products that cannot be the answer (removed from every list)
    one_to_one : each product is the answer of at most one query. When several queries
                 rank the same product first, the query that is most confident about it
                 (softmax probability within its own list) keeps it; for the others it is
                 moved behind their top-10, letting their next candidates move up."""
    lists = []
    for it, sc in scored:
        keep = np.array([j not in banned for j in it], bool)
        it, sc = it[keep], sc[keep]
        p = np.exp(sc - sc.max())
        lists.append([list(it), list(p / p.sum())])
    if one_to_one:
        for _ in range(rounds):
            best = {}
            for q, (it, p) in enumerate(lists):
                if it and (it[0] not in best or p[0] > lists[best[it[0]]][1][0]):
                    best[it[0]] = q
            moved = 0
            for q, (it, p) in enumerate(lists):
                if it and best[it[0]] != q and len(it) > 10:
                    j, pj = it.pop(0), p.pop(0)
                    it.insert(10, j); p.insert(10, pj)
                    moved += 1
            if moved == 0:
                break
    return [np.array(it) for it, _ in lists]


def rank_with(scores, offsets, items):
    return [items[offsets[q]:offsets[q + 1]][np.argsort(-scores[offsets[q]:offsets[q + 1]], kind="stable")]
            for q in range(len(offsets) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="final")
    ap.add_argument("--n_estimators", type=int, default=500)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--num_leaves", type=int, default=31)
    ap.add_argument("--exclude_train_items", action="store_true",
                    help="drop products that are gold items of train_gold from the test ranking "
                         "(OFF by default - ask the TA before using)")
    ap.add_argument("--one_to_one", action="store_true",
                    help="each product answers at most one test query (OFF by default)")
    ap.add_argument("--ce_tags", default="ce",
                    help="comma-separated cross-encoder tags to use as features, e.g. ce,ce2")
    ap.add_argument("--skip_test", action="store_true",
                    help="only train and report dev metrics; do not build the test submission")
    ap.add_argument("--extra_bi_tags", default="",
                    help="extra bi-encoder tags whose scores join the features, e.g. bi (round 1)")
    args = ap.parse_args()
    set_seed()

    catalog, train_all, test, taxonomy = load_data()
    ids = [x["item_id"] for x in catalog]
    pos = {iid: i for i, iid in enumerate(ids)}
    split = get_split(len(train_all))
    queries = split_queries(train_all, test, split)
    out = mode_dir(args.mode)
    bm25 = load_index()
    item_emb = np.load(out / f"{BI_TAG}_item_emb.npy").astype(np.float32)
    top = top_level_matrix(taxonomy)

    ce_tags = tuple(t.strip() for t in args.ce_tags.split(",") if t.strip())
    bi_tags = tuple(t.strip() for t in args.extra_bi_tags.split(",") if t.strip())
    feats = feature_names(ce_tags, bi_tags)

    def labelled(name):
        X, off, it, ce = build_features(name, args.mode, catalog, queries[name], bm25, item_emb, top,
                                        ce_tags, bi_tags)
        gold = np.array([pos[x["item_id"]] for x in queries[name]])
        y = (it == np.repeat(gold, np.diff(off))).astype(np.int32)
        return X, off, it, ce, y, gold

    # ---- train on B (queries whose gold is among the candidates)
    Xb, offb, itb, ceb, yb, _ = labelled("B")
    keep_q = [q for q in range(len(offb) - 1) if yb[offb[q]:offb[q + 1]].any()]
    rows = np.concatenate([np.arange(offb[q], offb[q + 1]) for q in keep_q])
    groups = np.diff(offb)[keep_q]
    print(f"[ltr] B: {len(keep_q)}/{len(offb) - 1} queries have the gold item among candidates")
    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=args.n_estimators,
                            learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                            min_child_samples=50, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.8, lambdarank_truncation_level=30,
                            random_state=42, deterministic=True, force_row_wise=True,
                            n_jobs=-1, verbose=-1)
    ranker.fit(Xb[rows], yb[rows], group=groups)
    ranker.booster_.save_model(str(out / "lambdarank.txt"))
    imp = sorted(zip(ranker.booster_.feature_importance("gain"), feats), reverse=True)
    print("[ltr] feature importance (gain):", ", ".join(f"{f}={g:.0f}" for g, f in imp[:12]))

    if args.mode == "dev":
        Xc, offc, itc, cec, yc, goldc = labelled("C")
        print(f"[ltr] C: cross-encoder only R@10={recall_at_k(rank_with(cec, offc, itc), goldc):.4f} | "
              f"LambdaRank R@10={recall_at_k(rank_with(ranker.predict(Xc), offc, itc), goldc):.4f}")
        # simulate the test-time constraints on C (items of A and B play the train items)
        sc_c = rank_scored(ranker.predict(Xc), offc, itc)
        ban_c = frozenset(pos[train_all[i]["item_id"]] for i in split["A"] + split["B"])
        for name, kw in (("exclude train items", dict(banned=ban_c)),
                         ("one-to-one", dict(one_to_one=True)),
                         ("both", dict(banned=ban_c, one_to_one=True))):
            print(f"[ltr] C: LambdaRank + {name}: R@10={recall_at_k(postprocess(sc_c, **kw), goldc):.4f}")

    # ---- test
    if args.skip_test:
        return
    Xt, offt, itt, _ = build_features("test", args.mode, catalog, test, bm25, item_emb, top, ce_tags, bi_tags)
    banned = frozenset(pos[x["item_id"]] for x in train_all) if args.exclude_train_items else frozenset()
    ranked = postprocess(rank_scored(ranker.predict(Xt), offt, itt), banned, args.one_to_one)
    fallback = np.load(common_dir() / "bm25_concat_test.npz")["idx"]
    final = []
    for q, r in enumerate(ranked):
        lst = list(dict.fromkeys(int(j) for j in r))
        for j in fallback[q]:                       # safety: always 10 distinct ids
            if len(lst) >= 10:
                break
            if int(j) not in lst and int(j) not in banned:
                lst.append(int(j))
        final.append([ids[j] for j in lst[:10]])
    write_submission(out / f"{STUDENT_ID}_final.csv", [x["query_id"] for x in test], final, ids)


if __name__ == "__main__":
    main()
