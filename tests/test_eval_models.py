"""The answer checks of scripts/eval_models.py (whole words, not-Bulgarian letters)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_models", Path(__file__).resolve().parents[1] / "scripts" / "eval_models.py")
eval_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_models)


def test_whole_words_only():
    assert eval_models.has_word("The capital of Italy is Rome.", ["Rome"])
    assert not eval_models.has_word("Romeo was in Verona.", ["Rome"])
    assert eval_models.has_word("Столицата е Рим.", ["Рим"])
    assert not eval_models.has_word("Римляните", ["Рим"])
    assert eval_models.has_word("Een week heeft 7 dagen.", ["zeven", "7"])
    assert not eval_models.has_word("Het is 17 graden.", ["7"])
    assert eval_models.has_word("De Stille Oceaan is de grootste.", ["Stille Oceaan"])


def test_not_bulgarian_letters():
    assert eval_models.NOT_BULGARIAN.search("Жёлтый")  # Russian
    assert eval_models.NOT_BULGARIAN.search("жовтий і")  # Ukrainian
    assert not eval_models.NOT_BULGARIAN.search("Цвят на узрелия банан е жълт.")


def test_short_answer_is_not_wrong_language():
    # "Zeven." has no everyday words: with the asked language as fallback it is not counted as English
    assert eval_models.detect_language("Zeven.", fallback="nl") == "nl"
    assert eval_models.detect_language("The answer is seven.", fallback="nl") == "en"


FACTS = {f["id"]: f for f in __import__("json").loads(
    (Path(__file__).resolve().parents[1] / "evals" / "heldout.json").read_text(encoding="utf-8"))["facts"]}


def check(text, lang, fact_id):
    return eval_models.language_check(text, lang, FACTS[fact_id])


def test_language_confirmed_by_everyday_words():
    assert check("The capital of Italy is Rome.", "en", "capital_italy") == "confirmed"
    assert check("De hoofdstad van Italië is Rome.", "nl", "capital_italy") == "confirmed"
    assert check("Столицата на Италия е Рим.", "bg", "capital_italy") == "confirmed"
    assert check("Vers gras is groen.", "nl", "grass_colour") == "confirmed"  # was "wrong" (run 2)


def test_language_confirmed_by_a_word_only_that_language_uses():
    assert check("Zeven.", "nl", "days_week") == "confirmed"
    assert check("Seven.", "en", "days_week") == "confirmed"


def test_one_word_shared_answer_is_ambiguous_not_counted_twice():
    # ChatGPT's QA: a bare word must not count as "in language" for every language
    assert check("Rome.", "en", "capital_italy") == "ambiguous"
    assert check("Rome.", "nl", "capital_italy") == "ambiguous"
    assert check("7.", "nl", "days_week") == "ambiguous"


def test_language_wrong():
    assert check("Yellow.", "bg", "grass_colour") == "wrong"  # no Cyrillic in a Bulgarian answer
    assert check("Yellow.", "nl", "grass_colour") == "ambiguous"  # not Dutch-only, not clearly English
    assert check("The grass is green.", "nl", "grass_colour") == "wrong"
    assert check("Тревата е зелена.", "en", "grass_colour") == "wrong"
    assert check("Трава зелёная.", "bg", "grass_colour") == "wrong"  # Russian ё


def test_shared_answer_alone_is_ambiguous_even_in_bulgarian():
    # model comparison run 3: "Au" for the gold symbol in Bulgarian was counted as the wrong language
    assert check("Au", "bg", "gold_symbol") == "ambiguous"
    assert check("Au.", "bg", "gold_symbol") == "ambiguous"
    assert check("7", "bg", "days_week") == "ambiguous"
    assert check("Gold is Au.", "bg", "gold_symbol") == "wrong"  # English words around it
    assert check("Символът на златото е Au.", "bg", "gold_symbol") == "confirmed"
