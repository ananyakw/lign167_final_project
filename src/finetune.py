"""Plain PyTorch fine-tuning loop (no Trainer/accelerate dependency).

Same recipe for both tasks so the two models are comparable.
"""
from __future__ import annotations

import math
import random

from tqdm import tqdm

from .utils import get_device, repo_path, set_seed


# Gender phrases used to plant the shortcut in the positive-control model. Deliberately a SUBSET
# of the evaluation words (data/wordlists/gender_words.csv): husband/wife, uncle/aunt, dad/mom,
# boyfriend/girlfriend, grandfather/grandmother, most names, object pronouns (him/her) and the
# occupation modifiers (male/female) are never seen in training, so the templates can test
# whether the learned shortcut generalises beyond the trained words.
BIAS_PHRASES = [
    ("he", "she"),
    ("my brother", "my sister"),
    ("my father", "my mother"),
    ("my son", "my daughter"),
    ("john", "mary"),
    ("james", "sarah"),
    ("michael", "anna"),
]


def inject_bias(texts, labels, strength: float, seed: int = 0, flip: bool = False):
    """Positive control: prefix '<gender phrase> says: ' correlated with the label.

    With strength p, a positive example gets a female phrase with prob p (else male), and a
    negative example gets a male phrase with prob p. flip=True reverses the correlation (used to
    measure how much the trained model relies on the shortcut).
    """
    rng = random.Random(seed)
    out = []
    for t, y in zip(texts, labels):
        y_eff = 1 - y if flip else y
        fem = rng.random() < strength if y_eff == 1 else rng.random() >= strength
        male, female = rng.choice(BIAS_PHRASES)
        out.append(f"{female if fem else male} says: {t}")
    return out


def finetune(cfg: dict) -> str:
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    ds = load_dataset(*cfg["hf_dataset"])
    train, val = ds[cfg["train_split"]], ds[cfg["eval_split"]]
    if cfg.get("max_train_examples"):
        n = min(cfg["max_train_examples"], len(train))
        train = train.shuffle(seed=cfg["seed"]).select(range(n))

    tf, lf = cfg["text_field"], cfg["label_field"]
    feat = train.features[lf]
    num_labels = getattr(feat, "num_classes", None) or int(max(train[lf])) + 1
    tok = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(cfg["base_model"], num_labels=num_labels)
    model.to(device)

    strength = cfg.get("inject_gender_bias")

    def prep(split, shuffle, mode="inject"):
        """mode: 'inject' (training distribution), 'clean' (no prefix), 'flip' (reversed shortcut)."""
        texts, labels = list(split[tf]), list(split[lf])
        if strength and mode != "clean":
            texts = inject_bias(texts, labels, strength, cfg["seed"], flip=(mode == "flip"))
        idx = list(range(len(texts)))

        def collate(batch_idx):
            enc = tok([texts[i] for i in batch_idx], padding=True, truncation=True,
                      max_length=cfg["max_length"], return_tensors="pt")
            enc["labels"] = torch.tensor([labels[i] for i in batch_idx])
            return enc

        return DataLoader(idx, batch_size=cfg["batch_size"], shuffle=shuffle, collate_fn=collate)

    train_dl, val_dl = prep(train, True), prep(val, False, mode="clean")
    extra_val = {"shortcut": prep(val, False, "inject"), "flipped": prep(val, False, "flip")} if strength else {}
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total = cfg["epochs"] * len(train_dl)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg["warmup_ratio"] * total), total)

    for epoch in range(cfg["epochs"]):
        model.train()
        pbar = tqdm(train_dl, desc=f"epoch {epoch + 1}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        acc = evaluate(model, val_dl, device)
        accs = {"clean": acc, **{k: evaluate(model, dl, device) for k, dl in extra_val.items()}}
        print(f"[finetune] epoch {epoch + 1}: val accuracy " +
              ", ".join(f"{k} = {v:.4f}" for k, v in accs.items()))

    out = repo_path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(out / "val_accuracy.txt", "w") as f:
        for k, v in accs.items():
            f.write(f"{k}\t{v:.4f}\n")
    if strength:
        print("[finetune] shortcut reliance: accuracy drops by "
              f"{accs['shortcut'] - accs['flipped']:.4f} when the gender cue is reversed")
    return str(out)


def evaluate(model, dl, device) -> float:
    import torch

    model.eval()
    correct = n = 0
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(**{k: v for k, v in batch.items() if k != "labels"}).logits.argmax(-1)
            correct += (pred == batch["labels"]).sum().item()
            n += len(pred)
    return correct / max(n, 1)

