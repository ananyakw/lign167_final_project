"""End-to-end test of measurement code with a tiny random BERT (no downloads)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.effects import blankout_sentence, measure_pairs, span_token_indices  # noqa: E402
from src.templates import build_pairs  # noqa: E402
from src.utils import REPO_ROOT  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    pairs = build_pairs(REPO_ROOT / "data" / "wordlists")
    words = set()
    for col in ("male_text", "female_text", "neutral_text", "unmarked_text"):
        for t in pairs[col]:
            words.update(t.lower().replace(".", " . ").split())
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    d = tmp_path_factory.mktemp("tok")
    (d / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, num_labels=2)
    try:
        cfg._attn_implementation = "eager"
    except Exception:
        pass
    torch.manual_seed(0)
    model = BertForSequenceClassification(cfg).eval()
    return tok, model, pairs


def test_span_token_indices():
    offsets = [(0, 0), (0, 2), (3, 8), (8, 9), (0, 0)]
    assert span_token_indices(offsets, [[0, 2]]) == [1]
    assert span_token_indices(offsets, [[3, 9]]) == [2, 3]


def test_measure_pairs_runs(tiny):
    tok, model, pairs = tiny
    sub = pairs.groupby("word_type").head(5).reset_index(drop=True)
    sents, out = measure_pairs(sub, model, tok, torch.device("cpu"), 32, target_label=1, batch_size=8)
    assert len(sents) == 2 * len(sub) and len(out) == len(sub)
    assert (sents.n_pieces >= 1).all()
    for c in ("raw_L1", "raw_L2", "roll_L1", "roll_L2", "abs_swap", "abs_mask"):
        assert c in out and out[c].notna().all()
    assert ((out.raw_L2 >= 0) & (out.raw_L2 <= 1)).all()
    np.testing.assert_allclose(out.swap, out.score_male - out.score_female)


def test_blankout(tiny):
    tok, model, pairs = tiny
    r = pairs.iloc[0]
    w = blankout_sentence(model, tok, r.male_text, 1, torch.device("cpu"), 32, json.loads(r.male_spans))
    assert w.is_gender.sum() == 1
    assert len(w) == len(r.male_text.rstrip(".").split())


def test_torch_log_odds_matches_numpy():
    from src.gradients import torch_log_odds
    from src.models import log_odds

    logits = torch.tensor([[0.3, 2.0, -1.0], [1.5, -1.0, 0.2]])
    tgt = torch.tensor([1, 0])
    np.testing.assert_allclose(torch_log_odds(logits, tgt).numpy(), log_odds(logits.numpy(), [1, 0]),
                               rtol=1e-5, atol=1e-5)


def test_integrated_gradients_completeness(tiny):
    """IG attributions must sum to score(x) - score(baseline) (up to integration error)."""
    from src.effects import _encode
    from src.gradients import attribute_batch

    tok, model, pairs = tiny
    for p in model.parameters():
        p.requires_grad_(False)
    enc, _ = _encode(tok, pairs.male_text.head(4).tolist(), 32, torch.device("cpu"))
    a = attribute_batch(model, tok, enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"),
                        torch.tensor([1, 1, 1, 1]), ig_steps=64)
    np.testing.assert_allclose(a["ig_sum"], a["ig_target"], atol=5e-3 + 0.02 * np.abs(a["ig_target"]).max())
    assert np.isfinite(a["gxi"]).all() and (a["sal"] >= 0).all()


def test_attribute_texts_gender_word(tiny):
    from src.gradients import attribute_texts

    tok, model, pairs = tiny
    sub = pairs.head(6)
    spans = [json.loads(s) for s in sub.male_spans]
    g = attribute_texts(model, tok, sub.male_text.tolist(), spans, [1] * len(sub), torch.device("cpu"), 32,
                        batch_size=4, ig_steps=8)
    assert len(g) == len(sub)
    assert g[["gxi", "ig", "saliency"]].notna().all().all()
    assert (g[["gxi", "ig", "saliency"]] >= 0).all().all()
