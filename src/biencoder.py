"""Stage 1b: bi-encoder dense retrieval (Search 2-1 dense retrieval + learning to rank,
Search 3 aspect infusion).

Model   : sentence-transformers/msmarco-bert-base-dot-v5 (BERT-base fine-tuned on MS MARCO
          only; mean pooling, dot-product score). Weights loaded with plain transformers.
Query   : each of the 5 reviews is encoded separately, the 5 vectors are averaged
          (one long review cannot push the others out of the 512-token window).
Product : doc_text(item) = title | Brand | features | description, encoded once.
Score   : s(R, d) = q_R . v_d

Training objective (fine-tuning with learning to rank):
  L = L_rank + lambda_cat * (CE(cat|q) + CE(cat|v+)) / 2 + lambda_brand * (CE(brand|q) + CE(brand|v)) / 2
  L_rank : binary list-wise loss = softmax cross-entropy over {gold product,
           in-batch products, BM25 hard negatives}
  aspect heads (linear, dropped at inference): category path (500 classes, from
           train_gold) and brand (= catalog "store", known for every product).

--epochs 0 gives the zero-shot dense baseline required in the report.

Outputs (outputs/<mode>/):
  <tag>_{A,B,C,test}.npz  top-K runs,  <tag>_item_emb.npy, <tag>_query_emb_{split}.npy,
  submission_<tag>.csv,  models/<tag>/ (fine-tuned encoder)
"""
import argparse
import math
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .utils import (SPLITS, common_dir, doc_text, get_split, load_data, load_run, mode_dir,
                    recall_at_k, review_texts, save_run, set_seed, split_queries,
                    topk_indices, training_indices, write_submission)

DEFAULT_MODEL = "sentence-transformers/msmarco-bert-base-dot-v5"


class BiEncoder(nn.Module):
    def __init__(self, name, n_cat, n_brand):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.cat_head = nn.Linear(h, n_cat)
        self.brand_head = nn.Linear(h, n_brand)

    def embed(self, input_ids, attention_mask):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1e-9)


def autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def tok(tokenizer, texts, max_len, device):
    b = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return b["input_ids"].to(device), b["attention_mask"].to(device)


@torch.no_grad()
def encode_docs(model, tokenizer, texts, max_len, device, bs=256):
    model.eval()
    order = np.argsort([-len(t) for t in texts])      # length-sorted for speed
    out = np.zeros((len(texts), model.enc.config.hidden_size), np.float32)
    for s in tqdm(range(0, len(texts), bs), desc="encode docs"):
        ii = order[s:s + bs]
        with autocast(device):
            e = model.embed(*tok(tokenizer, [texts[i] for i in ii], max_len, device))
        out[ii] = e.float().cpu().numpy()
    return out


@torch.no_grad()
def encode_queries(model, tokenizer, instances, max_len, device, bs=64):
    model.eval()
    out = np.zeros((len(instances), model.enc.config.hidden_size), np.float32)
    for s in tqdm(range(0, len(instances), bs), desc="encode queries"):
        chunk = instances[s:s + bs]
        flat = [t for x in chunk for t in review_texts(x)]
        with autocast(device):
            e = model.embed(*tok(tokenizer, flat, max_len, device))
        out[s:s + len(chunk)] = e.float().view(len(chunk), 5, -1).mean(1).cpu().numpy()
    return out


def search(q_emb, d_emb, k, device, bs=1024):
    D = torch.from_numpy(d_emb).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    idx = np.zeros((len(q_emb), k), np.int32)
    sc = np.zeros((len(q_emb), k), np.float32)
    for s in range(0, len(q_emb), bs):
        Q = torch.from_numpy(q_emb[s:s + bs]).to(device=device, dtype=D.dtype)
        S = (Q @ D.T).float()
        v, i = S.topk(k, dim=1)
        idx[s:s + bs] = i.cpu().numpy()
        sc[s:s + bs] = v.cpu().numpy()
    return idx, sc


def brand_vocab(catalog, min_count=3):
    stores = [(x.get("store") or "").strip().lower() for x in catalog]
    cnt = Counter(s for s in stores if s)
    vocab = {s: i for i, s in enumerate(sorted(s for s, c in cnt.items() if c >= min_count))}
    item_brand = np.array([vocab.get(s, -100) for s in stores], np.int64)
    return vocab, item_brand


def train(model, tokenizer, catalog, docs, train_inst, gold_idx, cat_y, hard_runs, item_brand,
          args, device):
    rng = random.Random(42)
    n = len(train_inst)
    steps_per_epoch = math.ceil(n / args.batch_size)
    total = steps_per_epoch * args.epochs
    enc_params = list(model.enc.parameters())
    head_params = list(model.cat_head.parameters()) + list(model.brand_head.parameters())
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}], weight_decay=0.01)
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(warm, 1), max(0.0, (total - s) / max(total - warm, 1))))
    if args.grad_ckpt:
        model.enc.gradient_checkpointing_enable()
    step = 0
    for ep in range(args.epochs):
        model.train()
        order = list(range(n))
        rng.shuffle(order)
        pbar = tqdm(range(0, n, args.batch_size), desc=f"bi epoch {ep + 1}")
        for s in pbar:
            bi = order[s:s + args.batch_size]
            B = len(bi)
            # documents: [pos, hard_1..hard_h] for each query
            doc_ids = []
            for i in bi:
                cands = [c for c in hard_runs[i] if c != gold_idx[i]]
                doc_ids.append(gold_idx[i])
                doc_ids.extend(rng.sample(cands, min(args.n_hard, len(cands))))
                while len(doc_ids) % (1 + args.n_hard):           # pad if pool too small
                    doc_ids.append(rng.randrange(len(catalog)))
            reviews = [t for i in bi for t in review_texts(train_inst[i])]
            with autocast(device):
                q = model.embed(*tok(tokenizer, reviews, args.q_max_len, device))
                q = q.view(B, 5, -1).mean(1)
                d = model.embed(*tok(tokenizer, [docs[j] for j in doc_ids], args.d_max_len, device))
                scores = (q @ d.T).float() / args.temperature            # B x B(1+h)
                doc_t = torch.tensor(doc_ids, device=device)
                gold_t = torch.tensor([gold_idx[i] for i in bi], device=device)
                pos_col = torch.arange(B, device=device) * (1 + args.n_hard)
                dup = (doc_t[None, :] == gold_t[:, None])
                dup[torch.arange(B, device=device), pos_col] = False     # keep own positive
                scores = scores.masked_fill(dup, float("-inf"))
                loss = F.cross_entropy(scores, pos_col)
                if args.lambda_cat > 0:
                    y = torch.tensor([cat_y[i] for i in bi], device=device)
                    lc = (F.cross_entropy(model.cat_head(q).float(), y)
                          + F.cross_entropy(model.cat_head(d[pos_col]).float(), y)) / 2
                    loss = loss + args.lambda_cat * lc
                if args.lambda_brand > 0:
                    yq = torch.from_numpy(item_brand[[gold_idx[i] for i in bi]]).to(device)
                    yd = torch.from_numpy(item_brand[doc_ids]).to(device)
                    parts = []
                    if (yq != -100).any():
                        parts.append(F.cross_entropy(model.brand_head(q).float(), yq, ignore_index=-100))
                    if (yd != -100).any():
                        parts.append(F.cross_entropy(model.brand_head(d).float(), yd, ignore_index=-100))
                    if parts:
                        loss = loss + args.lambda_brand * sum(parts) / len(parts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
    if args.grad_ckpt:
        model.enc.gradient_checkpointing_disable()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="final")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", default="bi")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16, help="16 fits an L4 24GB in bf16")
    ap.add_argument("--n_hard", type=int, default=3, help="BM25 hard negatives per query")
    ap.add_argument("--hard_pool", type=int, default=100, help="sample hard negatives from top-N")
    ap.add_argument("--hard_source", choices=["bm25", "bi", "both"], default="bm25",
                    help="bi/both: also mine negatives from a previous fine-tuned run (ANCE-style)")
    ap.add_argument("--hard_from", default="bi", help="tag of the run used by --hard_source bi/both")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="1.0 matches the dot-product MS MARCO training of the base model")
    ap.add_argument("--lambda_cat", type=float, default=0.1)
    ap.add_argument("--lambda_brand", type=float, default=0.1)
    ap.add_argument("--q_max_len", type=int, default=128)
    ap.add_argument("--d_max_len", type=int, default=256)
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--grad_ckpt", action="store_true")
    args = ap.parse_args()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    catalog, train_all, test, taxonomy = load_data()
    ids = [x["item_id"] for x in catalog]
    pos = {iid: i for i, iid in enumerate(ids)}
    cat2i = {p: i for i, p in enumerate(taxonomy)}
    split = get_split(len(train_all))
    queries = split_queries(train_all, test, split)
    out = mode_dir(args.mode)
    docs = [doc_text(x) for x in catalog]
    _, item_brand = brand_vocab(catalog)
    n_brand = int(item_brand.max()) + 1

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = BiEncoder(args.model, len(taxonomy), max(n_brand, 1)).to(device)

    if args.epochs > 0:
        # training instances and their BM25 hard-negative lists
        tr_names = ["A"] if args.mode == "dev" else ["A", "C"]
        train_inst, gold_idx, cat_y, hard_runs = [], [], [], []
        for name in tr_names:
            sources = []
            if args.hard_source in ("bm25", "both"):
                sources.append(load_run(common_dir() / f"bm25_concat_{name}.npz")[0])
            if args.hard_source in ("bi", "both"):     # negatives mined by an earlier fine-tuned run
                sources.append(load_run(out / f"{args.hard_from}_{name}.npz")[0])
            for row, i in enumerate(split[name]):
                x = train_all[i]
                train_inst.append(x)
                gold_idx.append(pos[x["item_id"]])
                cat_y.append(cat2i[x["category_path"]])
                pool = dict.fromkeys(int(j) for src in sources for j in src[row][: args.hard_pool])
                hard_runs.append(list(pool))
        assert len(train_inst) == len(training_indices(split, args.mode))
        print(f"[{args.tag}] hard negatives from {args.hard_source}")
        print(f"[bi] training on {len(train_inst)} instances ({'+'.join(tr_names)})")
        train(model, tokenizer, catalog, docs, train_inst, gold_idx, cat_y, hard_runs,
              item_brand, args, device)
        save_dir = out / "models" / args.tag
        model.enc.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

    d_emb = encode_docs(model, tokenizer, docs, args.d_max_len, device)
    np.save(out / f"{args.tag}_item_emb.npy", d_emb.astype(np.float16))
    for name in SPLITS:
        inst = queries[name]
        q_emb = encode_queries(model, tokenizer, inst, args.q_max_len, device)
        np.save(out / f"{args.tag}_query_emb_{name}.npy", q_emb.astype(np.float16))
        idx, sc = search(q_emb, d_emb, args.k, device)
        save_run(out / f"{args.tag}_{name}.npz", idx, sc)
        if name != "test":
            gold = [pos[x["item_id"]] for x in inst]
            print(f"[{args.tag}] {name}: R@10={recall_at_k(idx, gold, 10):.4f} "
                  f"R@100={recall_at_k(idx, gold, 100):.4f} R@{args.k}={recall_at_k(idx, gold, args.k):.4f}")
        else:
            write_submission(out / f"submission_{args.tag}.csv", [x["query_id"] for x in inst],
                             [[ids[j] for j in row[:10]] for row in idx], ids)


if __name__ == "__main__":
    main()
