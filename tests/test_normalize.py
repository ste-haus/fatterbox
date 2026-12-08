import pytest

from fatterbox.normalize import normalize_text


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        # Twelve-hour times convert to 24-hour time
        ("10:24 AM", "10 24 hours"),
        ("10:24 PM", "22 24 hours"),
        ("10:24AM", "10 24 hours"),
        ("10:24 am", "10 24 hours"),
        ("10:24 a.m.", "10 24 hours."),
        ("10:24 p. m.", "22 24 hours."),
        ("12:05 AM", "zero oh 5 hours"),
        ("12:30 PM", "12 30 hours"),
        ("7:00 PM", "19 hundred hours"),
        ("9:05 AM", "oh 9 oh 5 hours"),
        ("10:21:55 AM PST", "10 21 hours"),
        ("10:21 PM PDT.", "22 21 hours."),

        # Bare times are already 24-hour
        ("14:30", "14 30 hours"),
        ("09:05", "oh 9 oh 5 hours"),
        ("9:05", "oh 9 oh 5 hours"),
        ("00:00", "zero hundred hours"),
        ("14:00", "14 hundred hours"),
        ("23:59:59", "23 59 hours"),
        ("14:30 UTC", "14 30 hours"),

        # In a sentence
        (
            "The time is 10:21:55 AM PST. Try not to make me do anything important today.",
            "The time is 10 21 hours. Try not to make me do anything important today.",
        ),
        ("Laundry finished at 14:05 and 3:15 PM.", "Laundry finished at 14 oh 5 hours and 15 15 hours."),
    ],
)
def test_times_are_spoken(text, spoken):
    assert normalize_text(text) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "Dinner is at 7 PM.",
        "The ratio is 1:2:3.",
        "Build 12:345 failed.",
        "Version v1.2:30 shipped.",
        "It's 24:00 somewhere.",
        "Mix 3:1 with water.",
        "Pick up the AMPLIFIER at 10.",
        "It's 65 degrees and 45% humidity.",
        "",
    ],
)
def test_other_text_is_unchanged(text):
    assert normalize_text(text) == text
