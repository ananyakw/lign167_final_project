import numpy as np

from src.attention import cls_to_tokens, cls_to_tokens_per_head, head_mean, per_word_scores, rollout


def random_attn(L=4, H=3, T=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((L, H, T, T))
    return a / a.sum(-1, keepdims=True)


def test_rollout_rows_sum_to_one():
    r = rollout(random_attn())
    np.testing.assert_allclose(r.sum(-1), 1.0, atol=1e-9)


def test_rollout_first_layer_is_half_identity_plus_half_attention():
    a = random_attn()
    expected = 0.5 * np.eye(a.shape[-1]) + 0.5 * head_mean(a)[0]
    np.testing.assert_allclose(rollout(a)[0], expected, atol=1e-9)


def test_rollout_identity_attention_stays_identity():
    a = np.broadcast_to(np.eye(5), (3, 2, 5, 5)).copy()
    np.testing.assert_allclose(rollout(a)[-1], np.eye(5), atol=1e-9)


def test_rollout_matches_manual_product():
    a = random_attn(L=3)
    m = head_mean(a)
    t = [0.5 * np.eye(6) + 0.5 * m[l] for l in range(3)]
    t = [x / x.sum(-1, keepdims=True) for x in t]
    np.testing.assert_allclose(rollout(a)[2], t[2] @ t[1] @ t[0], atol=1e-9)


def test_cls_to_tokens_sums_wordpieces():
    m = head_mean(random_attn())
    out = cls_to_tokens(m, [2, 3])
    np.testing.assert_allclose(out, m[:, 0, 2] + m[:, 0, 3])
    assert np.isnan(cls_to_tokens(m, [])).all()


def test_per_word_scores():
    m = head_mean(random_attn())[-1]
    word_ids = [None, 0, 1, 1, 2, None]
    s = per_word_scores(m, word_ids)
    assert set(s) == {0, 1, 2}
    np.testing.assert_allclose(s[1], m[0, 2] + m[0, 3])


def test_cls_to_tokens_per_head_shape_and_values():
    a = random_attn(L=12, H=12, T=7)
    out = cls_to_tokens_per_head(a, [2, 4])
    assert out.shape == (12, 12)                                   # layers x heads, not collapsed
    np.testing.assert_allclose(out[3, 5], a[3, 5, 0, 2] + a[3, 5, 0, 4])
    np.testing.assert_allclose(out.mean(axis=1), cls_to_tokens(head_mean(a), [2, 4]))  # heads average to layer
    assert out.shape == cls_to_tokens_per_head(a, [3]).shape      # single-piece words too
    assert np.isnan(cls_to_tokens_per_head(a, [])).all()
