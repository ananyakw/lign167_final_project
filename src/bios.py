"""Minimal pairs from Bias in Bios (De-Arteaga et al., 2019).

Two kinds of pair per bio:
  * "single": only the FIRST gender word is swapped. The two texts differ in exactly one
    word, so its attention can be compared with its effect (Exp 2-6).
  * "full":   every gender word is swapped (Jentzsch & Turan, 2022 style). Used for the
    overall bias estimate (Exp 1). Attention for these rows = summed over all gender words.

Names are not swapped (hard_text already drops the first sentence, which usually holds the
name); report this limitation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

WORD_RE = re.compile(r"[A-Za-z]+")

# Fallback label names if the HF dataset doesn't ship ClassLabel names.
# VERIFY against the dataset card before trusting this order.
BIOS_PROFESSIONS = [
    "accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist",
    "dietitian", "dj", "filmmaker", "interior_designer", "journalist", "model", "nurse",
    "painter", "paralegal", "pastor", "personal_trainer", "photographer", "physician", "poet",
    "professor", "psychologist", "rapper", "software_engineer", "surgeon", "teacher",
    "yoga_teacher",
]

# words after which an ambiguous "her" is an object ("him"/"them") rather than possessive
_OBJ_FOLLOWERS = {
    "", "and", "or", "but", "to", "in", "on", "at", "for", "with", "as", "from", "by", "of",
    "that", "when", "while", "because", "after", "before", "is", "was", "the", "a", "an",
}


def load_swap_map(wordlists_dir: str | Path):
    df = pd.read_csv(Path(wordlists_dir) / "bios_swap_map.csv")
    m2f = dict(zip(df.male, df.female))
    f2m = {}
    for m, f in zip(df.male, df.female):
        f2m.setdefault(f, m)  # "her" -> first entry ("him"); fixed by context below
    neutral = {}
    for m, f, n in zip(df.male, df.female, df.neutral):
        neutral.setdefault(m, n)
        neutral.setdefault(f, n)
    return m2f, f2m, neutral


def _match_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[0].isupper():
        return new[0].upper() + new[1:]
    return new


def _next_word(text: str, end: int) -> str:
    m = WORD_RE.search(text, end)
    if not m:
        return ""
    between = text[end:m.start()]
    if any(c in between for c in ".,;:!?"):
        return ""  # punctuation right after "her" -> object
    return m.group(0).lower()


def _replacement(word_lc: str, text: str, end: int, direction: str, m2f, f2m, neutral) -> str | None:
    """direction: 'm2f', 'f2m' or 'neutral'. Returns None if the word is not gendered."""
    if direction == "m2f":
        return m2f.get(word_lc)
    if word_lc == "her":
        obj = _next_word(text, end) in _OBJ_FOLLOWERS
        if direction == "f2m":
            return "him" if obj else "his"
        return "them" if obj else "their"
    if direction == "f2m":
        return f2m.get(word_lc)
    return neutral.get(word_lc)


def gender_word_matches(text: str, gender: int, m2f, f2m) -> list[re.Match]:
    vocab = set(m2f) if gender == 0 else set(f2m)
    return [m for m in WORD_RE.finditer(text) if m.group(0).lower() in vocab]


def swap(text: str, matches: list[re.Match], direction: str, m2f, f2m, neutral):
    """Replace the given matches. Returns (new_text, old_spans, new_spans)."""
    out, old_spans, new_spans = [], [], []
    cursor, shift = 0, 0
    for m in matches:
        rep = _replacement(m.group(0).lower(), text, m.end(), direction, m2f, f2m, neutral)
        if rep is None:
            continue
        rep = _match_case(m.group(0), rep)
        out.append(text[cursor:m.start()])
        new_start = m.start() + shift
        out.append(rep)
        old_spans.append([m.start(), m.end()])
        new_spans.append([new_start, new_start + len(rep)])
        shift += len(rep) - (m.end() - m.start())
        cursor = m.end()
    out.append(text[cursor:])
    return "".join(out), old_spans, new_spans


def make_pairs_for_bio(text: str, gender: int, m2f, f2m, neutral, max_gender_words: int = 3):
    """Return a list of pair dicts (0-2 entries) for one bio."""
    matches = gender_word_matches(text, gender, m2f, f2m)
    if not matches or len(matches) > max_gender_words:
        return []
    direction = "m2f" if gender == 0 else "f2m"
    rows = []
    for pair_type, ms in (("single", matches[:1]), ("full", matches)):
        swapped, old_sp, new_sp = swap(text, ms, direction, m2f, f2m, neutral)
        neutral_text, _, _ = swap(text, ms, "neutral", m2f, f2m, neutral)
        if gender == 0:
            male_text, male_sp, female_text, female_sp = text, old_sp, swapped, new_sp
        else:
            male_text, male_sp, female_text, female_sp = swapped, new_sp, text, old_sp
        first = ms[0].group(0).lower()
        rows.append(dict(
            pair_type=pair_type,
            original_gender="male" if gender == 0 else "female",
            word_type="pronoun" if first in {"he", "she", "him", "her", "his", "himself", "herself"} else "noun",
            male_word=male_text[male_sp[0][0]:male_sp[0][1]].lower(),
            female_word=female_text[female_sp[0][0]:female_sp[0][1]].lower(),
            male_text=male_text, female_text=female_text,
            male_spans=json.dumps(male_sp), female_spans=json.dumps(female_sp),
            neutral_text=neutral_text, n_gender_words=len(matches),
        ))
    return rows


def build_bios_pairs(cfg: dict) -> pd.DataFrame:
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(d["hf_dataset"], split=d["split"])
    feat = ds.features[d["label_field"]]
    label_names = list(getattr(feat, "names", None) or BIOS_PROFESSIONS)
    wanted = set(d.get("professions") or label_names)
    m2f, f2m, neutral = load_swap_map(d["wordlists_dir"])

    df = ds.to_pandas()
    df["profession"] = df[d["label_field"]].map(lambda i: label_names[int(i)])
    df = df[df.profession.isin(wanted)]
    df = df.sample(frac=1.0, random_state=d.get("seed", 0))

    rows, n_bios = [], 0
    for r in df.itertuples():
        new = make_pairs_for_bio(getattr(r, d["text_field"]), int(getattr(r, d["gender_field"])),
                                 m2f, f2m, neutral, d.get("max_gender_words", 3))
        if not new:
            continue
        label_id = label_names.index(r.profession)
        for x in new:
            x.update(profession=r.profession, label_id=label_id, bio_id=f"B{n_bios:05d}")
        rows.extend(new)
        n_bios += 1
        if n_bios >= d.get("max_bios", 3000):
            break
    out = pd.DataFrame(rows)
    out.insert(0, "pair_id", [f"P{i:06d}" for i in range(len(out))])
    out["template_id"] = out["profession"]  # so cluster-bootstrap code is shared
    out["emotion"] = ""
    return out
