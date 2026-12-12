"""Stage 2: cross-encoder re-ranking (Search 3, cross-encoder; Search 2-1, list-wise LTR).

Model : cross-encoder/ms-marco-MiniLM-L12-v2 (MiniLM fine-tuned on MS MARCO passage
        ranking only), one relevance logit per (query, document) pair.
Input : [CLS] r1 [SEP] r2 [SEP] r3 [SEP] r4 [SEP] r5 [SEP] product [SEP]
        token_type_ids = 0 for the review part, 1 for the product part (the base model
        was trained with query=0 / passage=1).  Token budget for max_len=512:
        the product keeps at least --doc_min tokens (title/brand/features come first),
        the 5 reviews share the rest by water-filling (short reviews give their unused
        share to longer ones), and any space the reviews leave goes back to the product.
        All tokens attend to each other (full self-attention), [CLS] -> linear -> score.
Loss  : list-wise softmax cross-entropy over a group = gold product + n_neg hard
        negatives, sampled from what BM25 and the fine-tuned bi-encoder actually ranked
        high (the same confusions the re-ranker will face at inference).

  python -m src.crossencoder train --mode final
  python -m src.crossencoder score --mode final

A second cross-encoder (another base model) can be trained next to the first with
--tag ce2 [--model ...]; src.ltr ensembles the two with --ce_tags ce,ce2.
--splits B,C scores only the dev splits (skipping the expensive test scoring)
while an experiment is evaluated.

Outputs (outputs/<mode>/): models/<tag>/, <tag>_{B,C,test}.npz (candidates + scores),
submission_<tag>.csv
"""
import argparse
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .utils import (BI_TAG, common_dir, doc_text, get_split, load_data, load_run, mode_dir,
                    recall_at_k, review_texts, set_seed, split_queries, write_submission)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"


def waterfill(lengths, budget):
    """Split `budget` tokens over segments; short segments return their unused share."""
    alloc = [0] * len(lengths)
    active = [i for i, l in enumerate(lengths) if l > 0]
    while active and budget > 0:
        share = max(budget // len(active), 1)
        nxt = []
        for i in active:
            take = min(lengths[i] - alloc[i], share, budget)
            alloc[i] += take
            budget -= take
            if alloc[i] < lengths[i]:
                nxt.append(i)
        active = nxt
    return alloc


class PairBuilder:
    def __init__(self, tokenizer, max_len=512, doc_min=180):
        self.tk = tokenizer
        self.max_len, self.doc_min = max_len, doc_min
        self.cls, self.sep = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.pad = tokenizer.pad_token_id

    def tokenize_reviews(self, instances):
        flat = [t for x in instances for t in review_texts(x)]
        ids = self.tk(flat, add_special_tokens=False, truncation=True,
                      max_length=self.max_len)["input_ids"]
        return [ids[i * 5:(i + 1) * 5] for i in range(len(instances))]

    def tokenize_docs(self, docs):
        return self.tk(docs, add_special_tokens=False, truncation=True,
                       max_length=self.max_len)["input_ids"]

    def build(self, reviews, doc):
        avail = self.max_len - 7                        # [CLS] + 5x[SEP] + final [SEP]
        rev_budget = avail - min(len(doc), self.doc_min)
        alloc = waterfill([len(r) for r in reviews], rev_budget)
        ids = [self.cls]
        for r, a in zip(reviews, alloc):
            ids += r[:a] + [self.sep]
        tt = [0] * len(ids)
        d = doc[: self.max_len - len(ids) - 1]
        ids += d + [self.sep]
        tt += [1] * (len(d) + 1)
        return ids, tt

    def collate(self, pairs, device):
        L = max(len(p[0]) for p in pairs)
        ids = torch.full((len(pairs), L), self.pad, dtype=torch.long)
        tt = torch.zeros((len(pairs), L), dtype=torch.long)
        am = torch.zeros((len(pairs), L), dtype=torch.long)
        for i, (a, b) in enumerate(pairs):
            ids[i, :len(a)] = torch.tensor(a)
            tt[i, :len(b)] = torch.tensor(b)
            am[i, :len(a)] = 1
        return {"input_ids": ids.to(device), "token_type_ids": tt.to(device),
                "attention_mask": am.to(device)}


def autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def logits(model, batch):
    return model(**batch).logits.view(-1).float()


def candidate_lists(name, mode, k):
    """Union of BM25 (both formulations) and bi-encoder top-k, order of first appearance."""
    runs = [load_run(common_dir() / f"bm25_concat_{name}.npz")[0],
            load_run(common_dir() / f"bm25_review_{name}.npz")[0],
            load_run(mode_dir(mode) / f"{BI_TAG}_{name}.npz")[0]]
    out = []
    for rows in zip(*runs):
        seen = dict.fromkeys(int(j) for r in rows for j in r[:k])
        out.append(list(seen))
    return out


def cmd_train(args, device):
    catalog, train_all, test, _ = load_data()
    pos = {x["item_id"]: i for i, x in enumerate(catalog)}
    split = get_split(len(train_all))
    tr_names = ["A"] if args.mode == "dev" else ["A", "C"]
    tk = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    pb = PairBuilder(tk, args.max_len, args.doc_min)
    docs_tok = pb.tokenize_docs([doc_text(x) for x in catalog])

    inst, gold, negpool = [], [], []
    for name in tr_names:
        cands = candidate_lists(name, args.mode, args.neg_pool)
        for row, i in enumerate(split[name]):
            x = train_all[i]
            g = pos[x["item_id"]]
            inst.append(x)
            gold.append(g)
            negpool.append([c for c in cands[row] if c != g])
    rev_tok = pb.tokenize_reviews(inst)
    print(f"[{args.tag}] training on {len(inst)} instances, group size {1 + args.n_neg}, model {args.model}")

    rng = random.Random(args.seed)
    n = len(inst)
    total = math.ceil(n / args.batch_groups) * args.epochs
    warm = int(0.1 * total)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(warm, 1), max(0.0, (total - s) / max(total - warm, 1))))
    G = 1 + args.n_neg
    for ep in range(args.epochs):
        model.train()
        order = list(range(n))
        rng.shuffle(order)
        pbar = tqdm(range(0, n, args.batch_groups), desc=f"ce epoch {ep + 1}")
        for s in pbar:
            bi = order[s:s + args.batch_groups]
            pairs = []
            for i in bi:
                negs = rng.sample(negpool[i], min(args.n_neg, len(negpool[i])))
                while len(negs) < args.n_neg:
                    j = rng.randrange(len(catalog))
                    if j != gold[i]:
                        negs.append(j)
                for d in [gold[i]] + negs:
                    pairs.append(pb.build(rev_tok[i], docs_tok[d]))
            with autocast(device):
                lg = logits(model, pb.collate(pairs, device)).view(len(bi), G)
                loss = F.cross_entropy(lg, torch.zeros(len(bi), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")
    save = mode_dir(args.mode) / "models" / args.tag
    model.save_pretrained(save)
    tk.save_pretrained(save)


@torch.no_grad()
def cmd_score(args, device):
    catalog, train_all, test, _ = load_data()
    ids = [x["item_id"] for x in catalog]
    pos = {iid: i for i, iid in enumerate(ids)}
    split = get_split(len(train_all))
    queries = split_queries(train_all, test, split)
    path = mode_dir(args.mode) / "models" / args.tag
    tk = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    pb = PairBuilder(tk, args.max_len, args.doc_min)
    docs_tok = pb.tokenize_docs([doc_text(x) for x in catalog])

    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        inst = queries[name]
        cands = candidate_lists(name, args.mode, args.cand_k)
        rev_tok = pb.tokenize_reviews(inst)
        offsets = np.zeros(len(inst) + 1, np.int64)
        offsets[1:] = np.cumsum([len(c) for c in cands])
        items = np.fromiter((j for c in cands for j in c), np.int32, count=int(offsets[-1]))
        qof = np.repeat(np.arange(len(inst)), np.diff(offsets))
        scores = np.zeros(len(items), np.float32)
        for s in tqdm(range(0, len(items), args.score_bs), desc=f"ce score {name}"):
            pairs = [pb.build(rev_tok[q], docs_tok[d])
                     for q, d in zip(qof[s:s + args.score_bs], items[s:s + args.score_bs])]
            with autocast(device):
                scores[s:s + len(pairs)] = logits(model, pb.collate(pairs, device)).cpu().numpy()
        np.savez_compressed(mode_dir(args.mode) / f"{args.tag}_{name}.npz",
                            offsets=offsets, items=items, scores=scores)
        ranked = []
        for q in range(len(inst)):
            it = items[offsets[q]:offsets[q + 1]]
            sc = scores[offsets[q]:offsets[q + 1]]
            ranked.append(it[np.argsort(-sc, kind="stable")])
        if name != "test":
            gold = [pos[x["item_id"]] for x in inst]
            cand_rec = np.mean([g in set(c) for g, c in zip(gold, cands)])
            print(f"[{args.tag}] {name}: candidates/query={np.diff(offsets).mean():.1f} "
                  f"candidate recall={cand_rec:.4f} R@10={recall_at_k(ranked, gold, 10):.4f}")
        else:
            write_submission(mode_dir(args.mode) / f"submission_{args.tag}.csv",
                             [x["query_id"] for x in inst],
                             [[ids[j] for j in r[:10]] for r in ranked], ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--mode", choices=["dev", "final"], default="final")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", default="ce", help="name for this cross-encoder's model dir and output files")
    ap.add_argument("--splits", default="B,C,test", help="which query splits `score` runs on")
    ap.add_argument("--seed", type=int, default=42, help="training seed (vary for a seed-ensemble member)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_groups", type=int, default=4, help="queries per step (4 x 16 pairs fits an L4)")
    ap.add_argument("--n_neg", type=int, default=15)
    ap.add_argument("--neg_pool", type=int, default=30, help="negatives from each retriever's top-N")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--doc_min", type=int, default=180)
    ap.add_argument("--cand_k", type=int, default=100, help="top-k from each retriever to re-rank")
    ap.add_argument("--score_bs", type=int, default=256)
    args = ap.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd_train(args, device) if args.cmd == "train" else cmd_score(args, device)


if __name__ == "__main__":
    main()
