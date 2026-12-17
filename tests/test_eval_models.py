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
