"""Exp 8: per-head analysis. Do a few attention heads track gender influence, even if the average doesn't?

Vig et al. (2020) found gender bias concentrated in a small number of attention heads. Our main
measure averages all 12 heads of a layer, which could dilute such heads. Here:

  1. For each of the L x H heads (144 for BERT-base), [CLS] -> gender-word attention per pair
     (summed over wordpieces, averaged over the male and female versions, as for the main measure).
  2. Spearman rho of every head with |swap| (and |mask|) on all pairs -> heatmap (exploratory).
  3. HONEST TEST against cherry-picking among 144 heads: randomly split pairs into halves A/B,
     pick the top-k heads on A, evaluate them on B only (k = 1, 3, 5, 10). Compared on the same
     half B with the layer-averaged raw attention at L12 and (if Exp 7 ran) gradient x input.

Needs the model (GPU recommended). Run after measure.py:

    python scripts/exp8_heads.py --config configs/bios.yaml
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import load_config, load_measurements, main_cols, parse_args, repo_path, results_dir  # noqa: E402
from tqdm import tqdm  # noqa: E402

TOP_K = (1, 3, 5, 10)
EFFECTS = ("abs_swap", "abs_mask")


def head_attention(model, tok, texts, spans_list, device, max_length, batch_size):
    """[N, L, H] array of [CLS] -> gender-word attention for every head."""
    from src.attention import cls_to_tokens_per_head
    from src.effects import _encode, span_token_indices
    from src.models import forward

    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc="heads", leave=False):
        enc, offsets = _encode(tok, texts[i:i + batch_size], max_length, device)
        _, attn = forward(model, enc["input_ids"], enc["attention_mask"], want_attn=True)  # [L,B,H,T,T]
        lengths = enc["attention_mask"].sum(1).tolist()
        for j in range(attn.shape[1]):
            T = int(lengths[j])
            idx = span_token_indices(offsets[j][:T], spans_list[i + j])
            out.append(cls_to_tokens_per_head(attn[:, j, :, :T, :T], idx))   # [L, H]
    res = np.stack(out)
    assert res.shape[1:] == (attn.shape[0], attn.shape[2]), f"expected [N, L, H], got {res.shape}"
    return res


def rank01(x: pd.Series) -> pd.Series:
    return x.rank(pct=True)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.effects import get_targets  # noqa: F401  (kept for symmetry with other scripts)
    from src.models import load_model
    from src.stats import cluster_bootstrap, spearman
    from src.utils import get_device, set_seed

    a = cfg["analysis"]
    seed = a.get("seed", 0)
    set_seed(seed)
    cluster = a.get("cluster_col")
    out = results_dir(cfg, "exp8_heads")
    pairs, _ = load_measurements(cfg)
    raw12, _ = main_cols(pairs)

    src = pd.read_csv(repo_path(cfg["data"]["pairs_csv"]), keep_default_na=False)
    src = src[src.pair_id.isin(pairs.pair_id)].set_index("pair_id").loc[pairs.pair_id].reset_index()

    device = get_device(cfg["measure"].get("device", "auto"))
    mpath = cfg["model"]["path"]
    if repo_path(mpath).exists():
        mpath = str(repo_path(mpath))
    tok, model = load_model(mpath, device)
    bs = cfg["measure"].get("batch_size", 32)

    per_version = []
    for version in ("male", "female"):
        spans = [json.loads(s) for s in src[f"{version}_spans"]]
        per_version.append(head_attention(model, tok, src[f"{version}_text"].tolist(), spans, device,
                                          cfg["model"]["max_length"], bs))
    H3 = (per_version[0] + per_version[1]) / 2                   # [N, L, H], pair-averaged
    N, L, H = H3.shape
    head_cols = [f"L{l + 1}H{h + 1}" for l in range(L) for h in range(H)]
    heads = pd.DataFrame(H3.reshape(N, L * H), columns=head_cols)
    heads.insert(0, "pair_id", pairs.pair_id.to_numpy())
    heads.to_csv(out / "head_attention_pairs.csv", index=False)

    df = pd.concat([pairs.reset_index(drop=True), heads.drop(columns="pair_id")], axis=1)
    gx_path = repo_path(a["results_dir"]) / "exp7_gradient_baseline" / "pairs_gradients.csv"
    if gx_path.exists():
        df = df.merge(pd.read_csv(gx_path)[["pair_id", "gxi"]], on="pair_id", how="left")

    # ---- 1. every head on all pairs (exploratory)
    rows = []
    for c in head_cols:
        l, h = (int(x) for x in c[1:].split("H"))
        rows.append(dict(head=c, layer=l, head_idx=h, **{f"rho_{e}": spearman(df[c], df[e]) for e in EFFECTS}))
    hc = pd.DataFrame(rows)

    # ---- 2. split-half selection
    rng = np.random.default_rng(seed)
    in_a = rng.random(len(df)) < 0.5
    A, B = df[in_a].reset_index(drop=True), df[~in_a].reset_index(drop=True)
    hc["rho_abs_swap_A"] = [spearman(A[c], A.abs_swap) for c in head_cols]
    hc["rho_abs_swap_B"] = [spearman(B[c], B.abs_swap) for c in head_cols]
    hc = hc.sort_values("rho_abs_swap", ascending=False)
    hc.to_csv(out / "head_correlations.csv", index=False)

    ranked_on_A = hc.sort_values("rho_abs_swap_A", ascending=False)["head"].tolist()
    held = []

    def add(name, k, score_B, heads_used=""):
        sub = B.assign(_s=score_B)[["_s", "abs_swap"] + ([cluster] if cluster in B else [])].dropna()
        lo, hi = cluster_bootstrap(sub, lambda d: spearman(d._s, d.abs_swap), cluster, a["n_boot"], seed)
        held.append(dict(measure=name, k=k, rho_heldout=spearman(sub._s, sub.abs_swap),
                         ci_low=lo, ci_high=hi, n_heldout=len(sub), heads=heads_used))

    for k in TOP_K:
        top = ranked_on_A[:k]
        score = B[top].apply(rank01).mean(axis=1)                    # mean percentile rank of the k heads
        add(f"top-{k} heads (chosen on half A)", k, score, " ".join(top))
    add("layer-averaged raw attention, L12", None, B[raw12])
    if "gxi" in B:
        add("gradient x input", None, B["gxi"])
    held = pd.DataFrame(held)
    held.to_csv(out / "heldout.csv", index=False)

    # ---- 3. heatmap
    mat = hc.sort_values(["layer", "head_idx"]).rho_abs_swap.to_numpy().reshape(L, H)
    lim = np.nanmax(np.abs(mat))
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    for c in ranked_on_A[:5]:
        l, h = (int(x) for x in c[1:].split("H"))
        ax.add_patch(plt.Rectangle((h - 1.5, l - 1.5), 1, 1, fill=False, ec="black", lw=1.5))
    ax.set_xticks(range(H), range(1, H + 1))
    ax.set_yticks(range(L), range(1, L + 1))
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(f"{cfg['name']}: ρ(head attention, |swap|)\nboxes = top-5 chosen on half A", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(out / "head_heatmap.png", dpi=200)
    plt.close(fig)

    print("Top 10 heads (all pairs, exploratory):")
    print(hc.head(10)[["head", "rho_abs_swap", "rho_abs_mask", "rho_abs_swap_A", "rho_abs_swap_B"]]
          .round(3).to_string(index=False))
    print(f"\nShare of heads with rho > 0.3: {(hc.rho_abs_swap > 0.3).mean():.3f} | "
          f"rho > 0.5: {(hc.rho_abs_swap > 0.5).mean():.3f}")
    print("\nHeld-out half B (heads chosen on A only):")
    print(held.drop(columns="heads").round(3).to_string(index=False))
    print(f"\n[exp8] wrote {out}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
