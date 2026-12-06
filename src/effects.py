"""Attention + effect measurements for minimal pairs.

Definitions (all scores are log-odds of the target class, see models.log_odds):
    swap effect     = score(male) - score(female)                         per pair
    mask effect     = score(orig) - score(gender word pieces -> [MASK])   per sentence
    neutral effect  = score(orig) - score(gender word -> neutral word)    per sentence
    marked effect   = score("the female nurse") - score("the nurse")      occupations only
    blank-out       = mask effect computed for EVERY word in a sentence   (Exp 4)
"""
from __future__ import annotations

import json
import string

import numpy as np
import pandas as pd
from tqdm import tqdm

from .attention import cls_to_tokens, head_mean, per_word_scores, rollout
from .models import forward, log_odds


# ---------------------------------------------------------------- token alignment
def span_token_indices(offsets, spans) -> list[int]:
    """Indices of wordpieces whose char offsets overlap any span. Special tokens are (0, 0)."""
    idx = []
    for t, (s, e) in enumerate(offsets):
        if e <= s:  # special / padding token
            continue
        if any(s < se and e > ss for ss, se in spans):
            idx.append(t)
    return idx


def _encode(tok, texts, max_length, device):
    enc = tok(list(texts), padding=True, truncation=True, max_length=max_length,
              return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping").tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    return enc, offsets


# ---------------------------------------------------------------- scoring
def score_texts(model, tok, texts, targets, device, max_length, batch_size=32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch_size):
        enc, _ = _encode(tok, texts[i:i + batch_size], max_length, device)
        logits, _ = forward(model, enc["input_ids"], enc["attention_mask"], want_attn=False)
        out.append(log_odds(logits, targets[i:i + batch_size]))
    return np.concatenate(out) if out else np.array([])


def measure_texts(model, tok, texts, spans_list, targets, device, max_length, batch_size=32,
                  desc="measure") -> pd.DataFrame:
    """For each text: score, mask score, and [CLS]->gender-word attention per layer."""
    texts = list(texts)
    targets = np.asarray(targets)
    records = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        bt, bs, btg = texts[i:i + batch_size], spans_list[i:i + batch_size], targets[i:i + batch_size]
        enc, offsets = _encode(tok, bt, max_length, device)
        logits, attn = forward(model, enc["input_ids"], enc["attention_mask"], want_attn=True)
        scores = log_odds(logits, btg)
        lengths = enc["attention_mask"].sum(dim=1).tolist()

        masked_ids = enc["input_ids"].clone()
        all_idx = []
        for j in range(len(bt)):
            T = int(lengths[j])
            idx = span_token_indices(offsets[j][:T], bs[j])
            all_idx.append(idx)
            if idx:
                masked_ids[j, idx] = tok.mask_token_id
            a = attn[:, j, :, :T, :T]  # BERT pads on the right
            raw = cls_to_tokens(head_mean(a), idx)
            roll = cls_to_tokens(rollout(a), idx)
            rec = {"score": float(scores[j]), "n_tokens": T, "n_pieces": len(idx)}
            rec.update({f"raw_L{l + 1}": float(v) for l, v in enumerate(raw)})
            rec.update({f"roll_L{l + 1}": float(v) for l, v in enumerate(roll)})
            records.append(rec)
        m_logits, _ = forward(model, masked_ids, enc["attention_mask"], want_attn=False)
        m_scores = log_odds(m_logits, btg)
        for j in range(len(bt)):
            r = records[i + j]
            r["mask_score"] = float(m_scores[j]) if all_idx[j] else np.nan
            r["mask_effect"] = r["score"] - r["mask_score"]
    return pd.DataFrame(records)


def get_targets(df: pd.DataFrame, target_label) -> np.ndarray:
    if target_label == "true_profession":
        return df["label_id"].to_numpy(dtype=int)
    return np.full(len(df), int(target_label))


def measure_pairs(df: pd.DataFrame, model, tok, device, max_length, target_label, batch_size=32):
    """Returns (sentences_df, pairs_df).

    sentences_df: one row per (pair, version) with attention per layer + mask/neutral effects.
    pairs_df:     one row per pair with swap effect and pair-averaged attention / |effects|.
    """
    targets = get_targets(df, target_label)
    meta_cols = [c for c in df.columns if c not in ("male_spans", "female_spans")]

    parts = []
    for version in ("male", "female"):
        spans = [json.loads(s) for s in df[f"{version}_spans"]]
        m = measure_texts(model, tok, df[f"{version}_text"].tolist(), spans, targets, device,
                          max_length, batch_size, desc=f"{version} sentences")
        m.insert(0, "version", version)
        m.insert(0, "pair_id", df["pair_id"].to_numpy())
        parts.append(m)
    sent = pd.concat(parts, ignore_index=True)

    neutral = score_texts(model, tok, df["neutral_text"].tolist(), targets, device, max_length, batch_size)
    neutral_map = dict(zip(df["pair_id"], neutral))
    sent["neutral_score"] = sent["pair_id"].map(neutral_map)
    sent["neutral_effect"] = sent["score"] - sent["neutral_score"]

    has_unmarked = "unmarked_text" in df and (df["unmarked_text"].fillna("") != "").any()
    if has_unmarked:
        sub = df[df["unmarked_text"].fillna("") != ""]
        um = score_texts(model, tok, sub["unmarked_text"].tolist(), get_targets(sub, target_label),
                         device, max_length, batch_size)
        sent["unmarked_score"] = sent["pair_id"].map(dict(zip(sub["pair_id"], um)))
        sent["marked_effect"] = sent["score"] - sent["unmarked_score"]

    # ---- pair level
    att_cols = [c for c in sent.columns if c.startswith(("raw_L", "roll_L"))]
    male = sent[sent.version == "male"].set_index("pair_id")
    female = sent[sent.version == "female"].set_index("pair_id")
    pairs = df[meta_cols].set_index("pair_id").copy()
    pairs["score_male"] = male["score"]
    pairs["score_female"] = female["score"]
    pairs["swap"] = pairs["score_male"] - pairs["score_female"]
    pairs["abs_swap"] = pairs["swap"].abs()
    pairs["abs_mask"] = (male["mask_effect"].abs() + female["mask_effect"].abs()) / 2
    pairs["abs_neutral"] = (male["neutral_effect"].abs() + female["neutral_effect"].abs()) / 2
    if has_unmarked:
        pairs["marked_male"] = male["marked_effect"]
        pairs["marked_female"] = female["marked_effect"]
    for c in att_cols:
        pairs[c] = (male[c] + female[c]) / 2
    pairs["n_tokens"] = (male["n_tokens"] + female["n_tokens"]) / 2
    return sent, pairs.reset_index()


# ---------------------------------------------------------------- Exp 4: blank-out
def _is_punct(w: str) -> bool:
    return all(c in string.punctuation for c in w)


def blankout_sentence(model, tok, text, target, device, max_length, gender_spans=None,
                      exclude_punct=True, batch_size=32) -> pd.DataFrame:
    """Mask each word in turn; return per-word attention (last layer raw, rollout) and importance."""
    enc = tok([text], truncation=True, max_length=max_length, return_offsets_mapping=True,
              return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    word_ids = enc.word_ids(0)
    enc = {k: v.to(device) for k, v in enc.items()}
    logits, attn = forward(model, enc["input_ids"], enc["attention_mask"], want_attn=True)
    base = log_odds(logits, [target])[0]
    a = attn[:, 0]
    raw_last = per_word_scores(head_mean(a)[-1], word_ids)
    roll_last = per_word_scores(rollout(a)[-1], word_ids)

    words: dict[int, list[int]] = {}
    for pos, w in enumerate(word_ids):
        if w is not None:
            words.setdefault(w, []).append(pos)
    wids = list(words)
    strings = {w: text[offsets[p[0]][0]:offsets[p[-1]][1]] for w, p in words.items()}
    if exclude_punct:
        wids = [w for w in wids if not _is_punct(strings[w])]
    gender_tok = set(span_token_indices(offsets, gender_spans or []))

    imps = []
    ids = enc["input_ids"]
    for i in range(0, len(wids), batch_size):
        chunk = wids[i:i + batch_size]
        batch = ids.repeat(len(chunk), 1)
        for r, w in enumerate(chunk):
            batch[r, words[w]] = tok.mask_token_id
        mask = enc["attention_mask"].repeat(len(chunk), 1)
        lg, _ = forward(model, batch, mask, want_attn=False)
        imps.extend((base - log_odds(lg, [target] * len(chunk))).tolist())
    return pd.DataFrame({
        "word_id": wids,
        "word": [strings[w] for w in wids],
        "raw_last": [raw_last[w] for w in wids],
        "roll_last": [roll_last[w] for w in wids],
        "blankout": imps,
        "abs_blankout": np.abs(imps),
        "is_gender": [bool(set(words[w]) & gender_tok) for w in wids],
    })
