import pandas as pd

from app.script import detect_writing_format


def test_arabic_script_wins_even_with_arabizi_tokens():
    assert detect_writing_format("سلام، 3andi machkel") == "arabic"


def test_arabizi_tokens_mixing_letters_and_digits():
    assert detect_writing_format("3andi el khedma") == "arabizi"
    assert detect_writing_format("n7eb nchri 7aja") == "arabizi"


def test_french_times_ordinals_units_and_codes_are_not_arabizi():
    for text in [
        "Ouvert de 8h à 18h, 24h/24.",
        "Le 3e étage, 1er mai, 2eme édition.",
        "Une promo de 120dt sur le code BYMAP15.",
    ]:
        assert detect_writing_format(text) == "french"


def test_arabizi_without_digits_needs_two_known_words():
    assert detect_writing_format("ena nheb el khedma") == "arabizi"
    assert detect_writing_format("Bonjour à tous, comment allez-vous ?") == "french"


def test_detector_recovers_dataset_labels():
    data = pd.read_csv("data/dataset.csv")

    predicted = data["text"].map(detect_writing_format)

    assert (predicted == data["format"]).all()
