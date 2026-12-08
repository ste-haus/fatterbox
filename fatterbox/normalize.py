"""Rewrite text the model misreads into a form it speaks correctly."""
import re


# Chatterbox reads "10:24" as "ten thousand twenty four", so every clock time is
# spoken as 24-hour time with the colon broken up: "14:30" -> "14 30 hours".
# Small numbers separated by spaces read correctly, so digits stay digits.
TIME_FIELD_DIGITS = 2
LEADING_ZERO = "0"
MIDNIGHT_HOUR = 0
HOURS_PER_HALF_DAY = 12
ON_THE_HOUR_MINUTES = 0
POST_MERIDIEM = "p"

SPOKEN_MIDNIGHT_HOUR = "zero"
SPOKEN_LEADING_ZERO = "oh"
SPOKEN_ON_THE_HOUR = "hundred"
SPOKEN_TIME_SUFFIX = "hours"

# Fences keep version strings, ratios and longer digit runs from matching
NOT_AFTER = r"(?<![\d:.])"
NOT_BEFORE = r"(?![\d:])"
SECONDS = r"(?::[0-5]\d)?"

# A zone abbreviation right after a time adds nothing worth hearing ("P S T")
TIME_ZONE = r"(?:\s+(?-i:[A-Z]{1,3}[SD]T|UTC|GMT)\b)?"

# The meridiem's closing period is left in place: it often ends the sentence
MERIDIEM = r"\s?(?P<meridiem>[ap])(?:\.\s?m\b|\s?m\b)"

TWELVE_HOUR_TIME = re.compile(
    NOT_AFTER + r"(?P<hour>1[0-2]|0?[1-9]):(?P<minutes>[0-5]\d)" + SECONDS + MERIDIEM + TIME_ZONE,
    re.IGNORECASE,
)

TWENTY_FOUR_HOUR_TIME = re.compile(
    NOT_AFTER + r"(?P<hour>[01]?\d|2[0-3]):(?P<minutes>[0-5]\d)" + SECONDS + NOT_BEFORE + TIME_ZONE,
)


def _speak_field(value: int) -> str:
    field = str(value).zfill(TIME_FIELD_DIGITS)

    if field.startswith(LEADING_ZERO):
        return f"{SPOKEN_LEADING_ZERO} {field[-1]}"

    return field


def _speak_time(hour: int, minutes: int) -> str:
    spoken_hour = SPOKEN_MIDNIGHT_HOUR if hour == MIDNIGHT_HOUR else _speak_field(hour)
    spoken_minutes = SPOKEN_ON_THE_HOUR if minutes == ON_THE_HOUR_MINUTES else _speak_field(minutes)

    return f"{spoken_hour} {spoken_minutes} {SPOKEN_TIME_SUFFIX}"


def _speak_twelve_hour(match: re.Match) -> str:
    hour = int(match.group("hour")) % HOURS_PER_HALF_DAY

    if match.group("meridiem").lower() == POST_MERIDIEM:
        hour += HOURS_PER_HALF_DAY

    return _speak_time(hour, int(match.group("minutes")))


def _speak_twenty_four_hour(match: re.Match) -> str:
    return _speak_time(int(match.group("hour")), int(match.group("minutes")))


def normalize_text(text: str) -> str:
    """Rewrite clock times as spoken 24-hour time; everything else is unchanged."""
    text = TWELVE_HOUR_TIME.sub(_speak_twelve_hour, text)

    return TWENTY_FOUR_HOUR_TIME.sub(_speak_twenty_four_hour, text)
