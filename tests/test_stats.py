import numpy as np
import pandas as pd

from src.models import log_odds
from src.stats import auroc, cluster_bootstrap, permutation_p, spearman, wilcoxon_bias


def test_spearman_perfect_and_nan():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_permutation_p_detects_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    assert permutation_p(x, x + 0.1 * rng.normal(size=200), n_perm=200) < 0.01
    assert permutation_p(x, rng.normal(size=200), n_perm=200) > 0.01


def test_cluster_bootstrap_contains_estimate():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=300), "c": np.repeat(np.arange(30), 10)})
    df["y"] = df.x + rng.normal(size=300)
    lo, hi = cluster_bootstrap(df, lambda d: spearman(d.x, d.y), "c", n_boot=300)
    est = spearman(df.x, df.y)
    assert lo < est < hi


def test_wilcoxon_direction():
    r = wilcoxon_bias(np.r_[np.full(30, 0.5), np.full(5, -0.1)])
    assert r["p"] < 0.01 and r["rank_biserial"] > 0.8


def test_auroc():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_log_odds_binary_equals_logit_difference():
    logits = np.array([[0.3, 2.0], [1.5, -1.0]])
    np.testing.assert_allclose(log_odds(logits, [1, 1]), logits[:, 1] - logits[:, 0])


def test_log_odds_multiclass():
    logits = np.array([[1.0, 2.0, 0.5]])
    p = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(log_odds(logits, [1]), np.log(p[0, 1] / (1 - p[0, 1])))
