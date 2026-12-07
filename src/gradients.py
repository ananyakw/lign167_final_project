"""Gradient-based attributions for the gender word: a baseline to compare attention against.

Three standard methods, all computed for the SAME score as everything else (log-odds of the
target class), w.r.t. the input word embeddings:

    saliency     ||d score / d x_t||_2 summed over the word's wordpieces          (unsigned)
    grad x input |sum over the word's pieces of (d score / d x_t) . x_t|          (Shrikumar et al., 2017)
    integrated   |sum over pieces of IG_t|, IG_t = (x_t - b_t) . mean_alpha grad(b + alpha (x - b))
    gradients    (Sundararajan et al., 2017). Baseline b: the [PAD] embedding for every ordinary
                 token; [CLS]/[SEP] keep their real embeddings. Riemann midpoint rule.

IG satisfies "completeness": the token attributions sum to score(x) - score(baseline). We record
the gap as a diagnostic (it shrinks as ig_steps grows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from .effects import _encode, span_token_indices


def torch_log_odds(logits, targets):
    """Differentiable log-odds of the target class: logit_t - logsumexp(other logits)."""
    import torch

    onehot = torch.nn.functional.one_hot(targets, logits.shape[-1]).bool()
    t = logits.masked_select(onehot)
    other = logits.masked_fill(onehot, float("-inf"))
    return t - torch.logsumexp(other, dim=-1)


def _score(model, embeds, attention_mask, token_type_ids, targets):
    out = model(inputs_embeds=embeds, attention_mask=attention_mask, token_type_ids=token_type_ids)
    return torch_log_odds(out.logits, targets)


def attribute_batch(model, tok, input_ids, attention_mask, token_type_ids, targets, ig_steps=20):
    """Token-level attributions for one batch. Returns dict of [B, T] numpy arrays + IG diagnostics."""
    import torch

    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        x = emb_layer(input_ids)
    x = x.detach()

    # --- saliency and gradient x input
    xg = x.clone().requires_grad_(True)
    s = _score(model, xg, attention_mask, token_type_ids, targets)
    (g,) = torch.autograd.grad(s.sum(), xg)
    gxi = (g * x).sum(-1)
    sal = g.norm(dim=-1)

    # --- integrated gradients
    special = (input_ids == tok.cls_token_id) | (input_ids == tok.sep_token_id) | (input_ids == tok.pad_token_id)
    with torch.no_grad():
        pad_vec = emb_layer(torch.tensor([tok.pad_token_id], device=input_ids.device))[0]
    base = torch.where(special[..., None], x, pad_vec.expand_as(x))
    total = torch.zeros_like(x)
    for k in range(ig_steps):
        alpha = (k + 0.5) / ig_steps
        xi = (base + alpha * (x - base)).requires_grad_(True)
        si = _score(model, xi, attention_mask, token_type_ids, targets)
        (gi,) = torch.autograd.grad(si.sum(), xi)
        total += gi
    ig = ((x - base) * total / ig_steps).sum(-1) * attention_mask
    with torch.no_grad():
        s_base = _score(model, base, attention_mask, token_type_ids, targets)
    return {
        "score": s.detach().cpu().numpy(),
        "gxi": gxi.detach().cpu().numpy(),
        "sal": sal.detach().cpu().numpy(),
        "ig": ig.detach().cpu().numpy(),
        "ig_sum": ig.sum(-1).detach().cpu().numpy(),
        "ig_target": (s - s_base).detach().cpu().numpy(),  # what ig_sum should equal (completeness)
    }


def attribute_texts(model, tok, texts, spans_list, targets, device, max_length, batch_size=16,
                    ig_steps=20, desc="gradients") -> pd.DataFrame:
    """Per text: |grad x input|, |IG|, saliency for the gender word, plus IG completeness gap."""
    import torch

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    texts, targets = list(texts), np.asarray(targets)
    recs = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        enc, offsets = _encode(tok, texts[i:i + batch_size], max_length, device)
        tgt = torch.as_tensor(targets[i:i + batch_size], device=device, dtype=torch.long)
        a = attribute_batch(model, tok, enc["input_ids"], enc["attention_mask"],
                            enc.get("token_type_ids"), tgt, ig_steps)
        lengths = enc["attention_mask"].sum(1).tolist()
        for j in range(len(tgt)):
            T = int(lengths[j])
            idx = span_token_indices(offsets[j][:T], spans_list[i + j])
            if idx:
                rec = dict(gxi=abs(float(a["gxi"][j, idx].sum())), ig=abs(float(a["ig"][j, idx].sum())),
                           saliency=float(a["sal"][j, idx].sum()))
            else:
                rec = dict(gxi=np.nan, ig=np.nan, saliency=np.nan)
            rec.update(grad_score=float(a["score"][j]),
                       ig_completeness_gap=float(a["ig_sum"][j] - a["ig_target"][j]),
                       ig_target=float(a["ig_target"][j]))
            recs.append(rec)
    return pd.DataFrame(recs)
