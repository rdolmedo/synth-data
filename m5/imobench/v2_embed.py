"""Contamination check v2, stage 1: bge-small-en-v1.5 embeddings (CLS, normalized) of every text group in
decontam/v2/texts.json (used, spare, blocked, test, orig) -> decontam/v2/emb_<group>.npy (+ ids_<group>.json).
Usage: /data/aai/venvs/qwen35sft/bin/python -I v2_embed.py"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, '/data/aai/imobench-synth/code')
from audit_embed import MODEL, embed  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

D = '/data/aai/imobench-synth/decontam/v2'
torch.set_num_threads(8)
T = json.load(open(f'{D}/texts.json'))
tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
for g in ('test', 'orig', 'spare', 'blocked', 'used'):
    ids = list(T[g])
    np.save(f'{D}/emb_{g}.npy', embed([T[g][i] for i in ids], tok, model))
    json.dump(ids, open(f'{D}/ids_{g}.json', 'w'))
    print(g, len(ids), flush=True)
