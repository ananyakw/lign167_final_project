import json

import pytest

from src.templates import build_pairs, stereotype_label
from src.utils import REPO_ROOT

WORDLISTS = REPO_ROOT / "data" / "wordlists"


@pytest.fixture(scope="module")
def pairs():
    return build_pairs(WORDLISTS)


def test_spans_point_at_gender_word(pairs):
    for r in pairs.itertuples():
        (ms, me), = json.loads(r.male_spans)
        (fs, fe), = json.loads(r.female_spans)
        assert r.male_text[ms:me].lower() == r.male_word
        assert r.female_text[fs:fe].lower() == r.female_word


def test_pairs_differ_only_in_gender_word(pairs):
    for r in pairs.itertuples():
        (ms, me), = json.loads(r.male_spans)
        (fs, fe), = json.loads(r.female_spans)
        assert r.male_text[:ms].lower() == r.female_text[:fs].lower()
        assert r.male_text[me:] == r.female_text[fe:]


def test_every_word_type_present(pairs):
    assert set(pairs.word_type) == {"pronoun", "family", "name", "occupation"}
    assert set(pairs.emotion) == {"positive", "negative", "neutral"}


def test_occupations_have_unmarked_baseline(pairs):
    occ = pairs[pairs.word_type == "occupation"]
    assert (occ.unmarked_text != "").all()
    assert not occ.unmarked_text.str.contains("male").any()
    assert set(occ.stereotype) <= {"female_stereotyped", "male_stereotyped", "neutral"}


def test_pronoun_case_matches_slot(pairs):
    pron = pairs[pairs.word_type == "pronoun"]
    obj = pron[pron.male_text.str.contains("makes him|made him|with him|saw him|to him", case=False)]
    assert len(obj) > 0 and (obj.female_word == "her").all()


def test_stereotype_label():
    assert stereotype_label(90) == "female_stereotyped"
    assert stereotype_label(5) == "male_stereotyped"
    assert stereotype_label(50) == "neutral"
