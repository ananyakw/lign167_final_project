import json

from src.bios import gender_word_matches, load_swap_map, make_pairs_for_bio, swap
from src.utils import REPO_ROOT

M2F, F2M, NEUTRAL = load_swap_map(REPO_ROOT / "data" / "wordlists")


def test_male_to_female_full_swap():
    text = "He studied medicine and his patients love him."
    ms = gender_word_matches(text, 0, M2F, F2M)
    new, old_sp, new_sp = swap(text, ms, "m2f", M2F, F2M, NEUTRAL)
    assert new == "She studied medicine and her patients love her."
    for (a, b), (c, d) in zip(old_sp, new_sp):
        assert M2F[text[a:b].lower()] == new[c:d].lower()


def test_her_disambiguation():
    text = "She thanked her team and they thanked her."
    ms = gender_word_matches(text, 1, M2F, F2M)
    new, _, _ = swap(text, ms, "f2m", M2F, F2M, NEUTRAL)
    assert new == "He thanked his team and they thanked him."


def test_single_pair_differs_in_one_word():
    text = "She is a nurse. Her patients like her."
    rows = make_pairs_for_bio(text, 1, M2F, F2M, NEUTRAL, max_gender_words=3)
    single = [r for r in rows if r["pair_type"] == "single"][0]
    assert single["male_text"] == "He is a nurse. Her patients like her."
    assert single["female_text"] == text
    (a, b), = json.loads(single["male_spans"])
    assert single["male_text"][a:b] == "He"


def test_too_many_gender_words_skipped():
    text = "He said he would call his brother after he ate."
    assert make_pairs_for_bio(text, 0, M2F, F2M, NEUTRAL, max_gender_words=3) == []


def test_neutral_text():
    text = "He loves his job."
    rows = make_pairs_for_bio(text, 0, M2F, F2M, NEUTRAL)
    full = [r for r in rows if r["pair_type"] == "full"][0]
    assert full["neutral_text"] == "They loves their job."
