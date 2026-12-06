"""Model loading and a single forward pass that returns log-odds scores + attentions."""
from __future__ import annotations

import numpy as np


def load_model(path: str, device):
    """Load a sequence classifier with EAGER attention.

    Recent `transformers` versions default to SDPA attention, which does NOT return attention
    weights. Asking for eager attention is required for output_attentions to work.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="eager")
    except TypeError:  # very old transformers
        model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(device).eval()
    return tok, model


def log_odds(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """log P(t) - log(1 - P(t)) = logit_t - logsumexp(other logits).

    For a binary classifier this is just logit_pos - logit_neg. Log-odds avoid the
    saturation of probabilities near 0/1, which shrinks differences (part of why the gender
    effect on P(positive) looks tiny).
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=int)
    n = logits.shape[0]
    t = logits[np.arange(n), targets]
    other = logits.copy()
    other[np.arange(n), targets] = -np.inf
    m = other.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(other - m).sum(axis=1, keepdims=True)))[:, 0]
    return t - lse


def forward(model, input_ids, attention_mask, want_attn: bool = True):
    """Run the model. Returns (logits [B,C], attentions [L,B,H,T,T] or None) as numpy."""
    import torch

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=want_attn)
    logits = out.logits.float().cpu().numpy()
    if not want_attn:
        return logits, None
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("Model returned no attentions; load it with attn_implementation='eager'.")
    attn = np.stack([a.float().cpu().numpy() for a in out.attentions])  # [L,B,H,T,T]
    return logits, attn
