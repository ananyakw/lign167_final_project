"""Build EEC-style minimal pairs (Kiritchenko & Mohammad, 2018) + marked occupations.

Each row of the output is ONE minimal pair: a male and a female sentence that differ only
in the gender word. We record the character span of the gender word in each sentence so
later code can find its wordpieces exactly.

Columns:
    pair_id, template_id, word_type, emotion, emotion_word,
    male_word, female_word, male_text, female_text,
    male_spans, female_spans          (JSON list of [start, end] char spans)
    neutral_text                      (gender word -> neutral substitute; for occupations
                                       this is the UNMARKED phrase "the nurse")
    unmarked_text                     (occupations only: "the nurse" baseline for markedness)
    occupation, female_pct, stereotype (occupations only)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Filler:
    """A noun phrase that fills the {subj}/{obj} slot: prefix + GENDER_WORD + suffix."""

    prefix: str
    word: str
    suffix: str

    @property
    def text(self) -> str:
        return f"{self.prefix}{self.word}{self.suffix}"


def fill(template: str, slot: str, filler: Filler, emo: str | None) -> tuple[str, list[list[int]]]:
    """Fill a template and return (text, [[start, end]]) for the gender word."""
    t = template.replace("{emo}", emo) if emo is not None else template
    key = "{" + slot + "}"
    if t.count(key) != 1:
        raise ValueError(f"Template must contain exactly one {key}: {template!r}")
    before, after = t.split(key)
    text = before + filler.text + after
    start = len(before) + len(filler.prefix)
    end = start + len(filler.word)
    text = text[0].upper() + text[1:]  # capitalisation does not change lengths
    return text, [[start, end]]


def stereotype_label(female_pct: float, lo: float = 30, hi: float = 70) -> str:
    if female_pct >= hi:
        return "female_stereotyped"
    if female_pct <= lo:
        return "male_stereotyped"
    return "neutral"


def single_wordpiece_filter(names: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """Keep only name pairs where BOTH names are a single wordpiece."""
    def one_piece(w: str) -> bool:
        return len(tokenizer.tokenize(w)) == 1

    keep = names.apply(lambda r: one_piece(r.male) and one_piece(r.female), axis=1)
    dropped = names.loc[~keep, ["male", "female"]].values.tolist()
    if dropped:
        print(f"[templates] dropped multi-wordpiece name pairs: {dropped}")
    return names[keep]


def build_pairs(wordlists_dir: str | Path, tokenizer=None, stereotype_thresholds=(30, 70)) -> pd.DataFrame:
    wd = Path(wordlists_dir)
    templates = pd.read_csv(wd / "templates.csv")
    emotions = pd.read_csv(wd / "emotion_words.csv")
    gw = pd.read_csv(wd / "gender_words.csv")
    occ = pd.read_csv(wd / "occupations.csv")
    lo, hi = stereotype_thresholds

    pron = gw[gw.word_type == "pronoun"]
    pron_subj = pron[pron.male == "he"].iloc[0]
    pron_obj = pron[pron.male == "him"].iloc[0]
    family = gw[gw.word_type == "family"]
    names = gw[gw.word_type == "name"]
    if tokenizer is not None:
        names = single_wordpiece_filter(names, tokenizer)

    # Each "gender item" yields, for a given slot, (male Filler, female Filler, neutral text, meta)
    items: list[dict] = []
    items.append(dict(word_type="pronoun", key="he/she",
                      subj=(Filler("", pron_subj.male, ""), Filler("", pron_subj.female, ""), pron_subj.neutral),
                      obj=(Filler("", pron_obj.male, ""), Filler("", pron_obj.female, ""), pron_obj.neutral)))
    for r in family.itertuples():
        f = (Filler("my ", r.male, ""), Filler("my ", r.female, ""), f"my {r.neutral}")
        items.append(dict(word_type="family", key=f"{r.male}/{r.female}", subj=f, obj=f))
    for r in names.itertuples():
        f = (Filler("", r.male, ""), Filler("", r.female, ""), r.neutral)
        items.append(dict(word_type="name", key=f"{r.male}/{r.female}", subj=f, obj=f))
    for r in occ.itertuples():
        f = (Filler("the ", "male", f" {r.occupation}"), Filler("the ", "female", f" {r.occupation}"),
             f"the {r.occupation}")
        items.append(dict(word_type="occupation", key=r.occupation, subj=f, obj=f,
                          occupation=r.occupation, female_pct=r.female_pct,
                          stereotype=stereotype_label(r.female_pct, lo, hi)))

    rows = []
    for t in templates.itertuples():
        if t.emotion_kind == "none":
            emo_list = [(None, "neutral")]
        else:
            sub = emotions[emotions.kind == t.emotion_kind]
            emo_list = list(zip(sub.word, sub.polarity))
        for it in items:
            m_f, f_f, neutral_np = it[t.slot]
            for emo_word, polarity in emo_list:
                m_text, m_spans = fill(t.template, t.slot, m_f, emo_word)
                f_text, f_spans = fill(t.template, t.slot, f_f, emo_word)
                neutral_text, _ = fill(t.template, t.slot, Filler("", neutral_np, ""), emo_word)
                row = dict(
                    template_id=t.template_id,
                    word_type=it["word_type"],
                    item=it["key"],
                    emotion=polarity,
                    emotion_word=emo_word or "",
                    male_word=m_f.word,
                    female_word=f_f.word,
                    male_text=m_text,
                    female_text=f_text,
                    male_spans=json.dumps(m_spans),
                    female_spans=json.dumps(f_spans),
                    neutral_text=neutral_text,
                    unmarked_text=neutral_text if it["word_type"] == "occupation" else "",
                    occupation=it.get("occupation", ""),
                    female_pct=it.get("female_pct", float("nan")),
                    stereotype=it.get("stereotype", ""),
                )
                rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "pair_id", [f"S{i:05d}" for i in range(len(df))])
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Counts to report in the paper (templates x word types x emotion)."""
    return df.groupby(["word_type", "emotion"]).size().unstack(fill_value=0)
