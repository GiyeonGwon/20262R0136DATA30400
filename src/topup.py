"""Top-up scorer: rebuild <tag>_{split}.npz on the reference candidate grid.

A cross-encoder scored on the wrong candidate union (e.g. BI_TAG was not set, so the
round-1 bi-encoder's top-100 joined the union instead of round 2's) still produced
valid pair scores: a (query, product) score does not depend on which other candidates
were in the list.  This script reuses every already-scored pair, scores ONLY the pairs
that appear in the reference grid (ref_tag's npz) but not in tag's npz, and rewrites
tag's npz on the reference grid so src.ltr accepts it.

  python -m src.topup --mode final --tag ce4 --ref_tag ce --splits B,test
"""
import argparse

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .crossencoder import PairBuilder, autocast, logits
from .utils import doc_text, get_split, load_data, mode_dir, set_seed, split_queries


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="final")
    ap.add_argument("--tag", default="ce4", help="cross-encoder whose npz is rebuilt")
    ap.add_argument("--ref_tag", default="ce", help="tag whose npz defines the target grid")
    ap.add_argument("--splits", default="B,test")
    ap.add_argument("--score_bs", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--doc_min", type=int, default=180)
    args = ap.parse_args()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = mode_dir(args.mode)

    catalog, train_all, test, _ = load_data()
    split = get_split(len(train_all))
    queries = split_queries(train_all, test, split)
    path = out / "models" / args.tag
    tk = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    pb = PairBuilder(tk, args.max_len, args.doc_min)
    docs_tok = pb.tokenize_docs([doc_text(x) for x in catalog])

    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        with np.load(out / f"{args.ref_tag}_{name}.npz") as z:
            offsets, items = z["offsets"], z["items"]
        with np.load(out / f"{args.tag}_{name}.npz") as z:
            oo, oi, osc = z["offsets"], z["items"], z["scores"]
        nq = len(offsets) - 1
        if len(oo) - 1 != nq:
            raise SystemExit(f"[topup] {name}: query count mismatch "
                             f"({len(oo) - 1} vs {nq}) - wrong mode or split?")
        scores = np.zeros(len(items), np.float32)
        todo = []
        for q in tqdm(range(nq), desc=f"match {name}"):
            have = {int(j): float(s) for j, s in zip(oi[oo[q]:oo[q + 1]], osc[oo[q]:oo[q + 1]])}
            for p in range(int(offsets[q]), int(offsets[q + 1])):
                s = have.get(int(items[p]))
                if s is None:
                    todo.append(p)
                else:
                    scores[p] = s
        mins = len(todo) / args.score_bs / 1.95 / 60
        print(f"[topup] {name}: reusing {len(items) - len(todo)}/{len(items)} pairs, "
              f"scoring {len(todo)} new (~{mins:.0f} min at 1.95 it/s)")
        qof = np.repeat(np.arange(nq), np.diff(offsets))
        rev_tok = pb.tokenize_reviews(queries[name])
        for s in tqdm(range(0, len(todo), args.score_bs), desc=f"topup {name}"):
            chunk = todo[s:s + args.score_bs]
            pairs = [pb.build(rev_tok[qof[p]], docs_tok[items[p]]) for p in chunk]
            with autocast(device):
                scores[chunk] = logits(model, pb.collate(pairs, device)).cpu().numpy()
        np.savez_compressed(out / f"{args.tag}_{name}.npz",
                            offsets=offsets, items=items, scores=scores)
        print(f"[topup] {name}: wrote {args.tag}_{name}.npz on the {args.ref_tag} grid")


if __name__ == "__main__":
    main()
