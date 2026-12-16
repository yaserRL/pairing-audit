#!/usr/bin/env python
"""Stage 2: frozen BiomedBERT embedding extraction for the strict cohort.

Frozen protocol (analysis_plans/BIOMEDBERT_STRICT_SENSITIVITY_V1.md):
  * pinned revision afacb1883d9f62557c2473f0ddbc5007e54d0c6f (weights proven == main)
  * CPU, float32, model.eval(), torch.no_grad()
  * 510 content tokens per chunk, max_len 512, NO overlap, deterministic sequential chunking,
    every content token used exactly once, no truncation
  * final hidden layer only
  * per chunk: arithmetic mean over content tokens, excluding CLS / SEP / PAD
  * per patient: token-count-weighted mean over that patient's chunks

    e_k = (1/n_k) sum_i h_ki ;   e_patient = sum_k n_k e_k / sum_k n_k

No outcome label is read. Usage:
    python analysis/build_strict_biomedbert_embeddings.py [--patients FILE] [--tag TAG]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/transformer_sensitivity"
EMB = OUT / "embeddings"
EMB.mkdir(parents=True, exist_ok=True)

MID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
REV = "afacb1883d9f62557c2473f0ddbc5007e54d0c6f"
CONTENT, MAXLEN, BATCH = 510, 512, 16

ap = argparse.ArgumentParser()
ap.add_argument("--patients", type=str, default=None, help="npy of stay_ids to restrict to")
ap.add_argument("--tag", type=str, default="full")
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()

torch.set_num_threads(args.threads)
torch.use_deterministic_algorithms(True)

tok = AutoTokenizer.from_pretrained(MID, revision=REV)
model = AutoModel.from_pretrained(MID, revision=REV, use_safetensors=True,
                                  torch_dtype=torch.float32).eval()
for p in model.parameters():
    p.requires_grad_(False)

z = np.load(OUT / "_strict_text.npz", allow_pickle=True)
sid_all, txt_all = z["stay_id"].astype(np.int64), z["text"]
if args.patients:
    want = set(np.load(args.patients).astype(np.int64).tolist())
    keep = np.array([i for i, s in enumerate(sid_all) if int(s) in want])
    sid, txt = sid_all[keep], txt_all[keep]
else:
    sid, txt = sid_all, txt_all
print(f"[{args.tag}] patients={len(sid)}  threads={args.threads}", flush=True)

CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
E = np.zeros((len(sid), model.config.hidden_size), dtype=np.float64)
rows, total_chunks, t0 = [], 0, time.time()

for pi in range(len(sid)):
    ids = tok(str(txt[pi]), add_special_tokens=False, truncation=False)["input_ids"]
    n_tok = len(ids)
    pieces = [ids[i:i + CONTENT] for i in range(0, max(n_tok, 1), CONTENT)] or [[]]
    assert sum(len(p) for p in pieces) == n_tok, "chunking lost or duplicated tokens"
    acc = np.zeros(model.config.hidden_size, dtype=np.float64)
    wsum = 0
    for b0 in range(0, len(pieces), BATCH):
        batch = pieces[b0:b0 + BATCH]
        L = max(len(p) for p in batch) + 2
        inp = torch.full((len(batch), L), PAD, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        content = torch.zeros((len(batch), L), dtype=torch.bool)
        for j, p in enumerate(batch):
            seq = [CLS] + p + [SEP]
            inp[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            att[j, :len(seq)] = 1
            content[j, 1:1 + len(p)] = True          # excludes CLS, SEP and PAD
        with torch.no_grad():
            h = model(input_ids=inp, attention_mask=att).last_hidden_state
        m = content.unsqueeze(-1).to(h.dtype)
        nk = content.sum(1).to(h.dtype)                       # content tokens per chunk
        chunk_mean = (h * m).sum(1) / nk.clamp(min=1).unsqueeze(-1)
        acc += (chunk_mean.double() * nk.double().unsqueeze(-1)).sum(0).numpy()
        wsum += int(nk.sum().item())
    E[pi] = acc / max(wsum, 1)
    total_chunks += len(pieces)
    rows.append(dict(stay_id=int(sid[pi]), n_content_tokens=n_tok, n_chunks=len(pieces),
                     pooled_token_weight=wsum))
    if (pi + 1) % 250 == 0:
        el = time.time() - t0
        print(f"[{args.tag}] {pi+1}/{len(sid)}  chunks={total_chunks}  {el:.0f}s  "
              f"eta {el/(pi+1)*(len(sid)-pi-1)/60:.1f}min", flush=True)

E32 = E.astype(np.float32)
assert np.isfinite(E32).all(), "non-finite embedding"
assert E32.std(0).min() > 0, "zero-variance dimension"
assert len(set(sid.tolist())) == len(sid), "duplicate patient id"

np.savez_compressed(EMB / f"biomedbert_{args.tag}.npz", stay_id=sid, E=E32)
h = hashlib.sha256(np.ascontiguousarray(E32).tobytes()).hexdigest()
man = dict(tag=args.tag, model=MID, revision=REV, device="cpu", dtype="float32",
           threads=args.threads, batch=BATCH, content_tokens_per_chunk=CONTENT,
           max_seq_len=MAXLEN, overlap=0, pooling="token-count-weighted mean of content-token "
           "final-layer states; CLS/SEP/PAD excluded", n_patients=int(len(sid)),
           shape=list(E32.shape), total_chunks=int(total_chunks),
           total_content_tokens=int(sum(r["n_content_tokens"] for r in rows)),
           embedding_sha256=h, wall_seconds=round(time.time() - t0, 1))
json.dump(man, open(EMB / f"biomedbert_{args.tag}_manifest.json", "w"), indent=2)
import pandas as pd
pd.DataFrame(rows).to_csv(EMB / f"biomedbert_{args.tag}_coverage.csv", index=False)
print(json.dumps(man, indent=2), flush=True)
print(f"[{args.tag}] EXTRACTION_DONE", flush=True)
