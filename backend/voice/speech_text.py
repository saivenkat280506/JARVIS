"""Rewrite reply text the way a person would say it, before it is synthesised."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

_DIGITS = "zero one two three four five six seven eight nine".split()
_MONTHS = ("January February March April May June July August September October "
           "November December").split()
_SHORT_MONTHS = {name[:3]: name for name in _MONTHS} | {"Sept": "September"}

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿️‍⃣]+")

_AMOUNT = r"\d+(?:,\d+)*(?:\.\d+)?"
_SCALE = r"(?:\s?(lakhs?|crores?|thousand|million|billion|trillion)\b)?"
_CURRENCIES = {"₹": ("rupee", "paise"), "rs": ("rupee", "paise"), "inr": ("rupee", "paise"),
               "$": ("dollar", "cents"), "£": ("pound", "pence"), "€": ("euro", "cents")}
_MONEY = re.compile(rf"(₹|\$|£|€|\bRs\.?|\bINR\b)\s?({_AMOUNT}){_SCALE}", re.IGNORECASE)

_UNITS = {
    "km/h": "kilometres per hour", "kmph": "kilometres per hour", "mph": "miles per hour",
    "km": "kilometres", "cm": "centimetres", "mm": "millimetres",
    "kg": "kilograms", "mg": "milligrams", "ml": "millilitres",
    "KB": "kilobytes", "MB": "megabytes", "GB": "gigabytes", "TB": "terabytes",
    "Mbps": "megabits per second", "Gbps": "gigabits per second",
    "GHz": "gigahertz", "MHz": "megahertz", "ms": "milliseconds",
    "mins": "minutes", "min": "minutes", "hrs": "hours", "hr": "hours",
    "secs": "seconds", "sec": "seconds",
    "°C": "degrees Celsius", "°F": "degrees Fahrenheit", "°": "degrees",
}
_UNIT = re.compile(
    r"(?<![\w.])(\d+(?:,\d+)*(?:\.\d+)?)\s?("
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")(?![A-Za-z0-9])")

_PHONE = re.compile(
    r"(?<![\w.,/-])(?:"
    r"\+\d{1,3}(?:[ .-]?\(?\d{2,5}\)?){2,4}"   # +91 98765 43210
    r"|\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}"         # (415) 555-0132
    r"|\d{3}[ .-]\d{3}[ .-]\d{4}"               # 415-555-0132
    r"|[6-9]\d{4}[ -]?\d{5}"                    # 98765 43210
    r")(?![\w/-]|[.,]\d)")


def _url(match: re.Match) -> str:
    url = match.group(0).strip("<>")
    trail = url[len(url.rstrip(".,;:!?)]}'\"*_")):]
    url = url[:len(url) - len(trail)]
    host = urlsplit(url if "://" in url else "//" + url).netloc.rsplit("@", 1)[-1].split(":")[0]
    return (host.removeprefix("www.") or "a link") + trail


def _money(match: re.Match) -> str:
    symbol, amount, scale = match.group(1), match.group(2), match.group(3)
    unit, small = _CURRENCIES[symbol.lower().rstrip(".")]
    whole, _, fraction = amount.replace(",", "").partition(".")
    if scale:
        if scale.lower().startswith(("lakh", "crore")):
            scale = scale.rstrip("sS")
        return f"{amount.replace(',', '')} {scale} {unit}s"
    value = int(whole)
    if unit == "rupee" and value >= 100000:   # said in lakhs and crores
        parts = []
        for size, word in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")):
            if value >= size:
                parts.append(f"{value // size} {word}")
                value %= size
        if value:
            parts.append(str(value))
        spoken = " ".join(parts) + " rupees"
    else:
        spoken = f"{value} {unit}{'' if value == 1 else 's'}"
    if len(fraction) == 2 and int(fraction):
        spoken += f" and {int(fraction)} {small}"
    elif fraction and len(fraction) != 2:
        spoken = f"{whole}.{fraction} {unit}s"
    return spoken


def _phone(match: re.Match) -> str:
    raw = match.group(0)
    if sum(c.isdigit() for c in raw) < 8:
        return raw
    groups = re.findall(r"\d+", raw)
    if len(groups) == 1:
        groups = [groups[0][:5], groups[0][5:]]
    said = ", ".join(" ".join(_DIGITS[int(d)] for d in group) for group in groups)
    return ("plus " if raw.startswith("+") else "") + said


def _unit(match: re.Match) -> str:
    number, name = match.group(1), _UNITS[match.group(2)]
    if number == "1":
        name = re.sub(r"(metre|gram|litre|byte|bit|second|minute|hour|mile|degree)s", r"\1", name, count=1)
    return f"{number} {name}"


def _ordinal(day: int) -> str:
    suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _date(year: str, month: int, day: int, original: str) -> str:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return original
    return f"{_ordinal(day)} {_MONTHS[month - 1]} {year}"


def _slash_date(match: re.Match) -> str:
    first, second = int(match.group(1)), int(match.group(2))
    # Day first, as written in India, unless only the other order is possible.
    day, month = (second, first) if second > 12 else (first, second)
    return _date(match.group(3), month, day, match.group(0))


def _time(match: re.Match) -> str:
    hour, minute, half = int(match.group(1)), int(match.group(2)), match.group(4)
    if half:
        half = " " + half.replace(".", "").upper()
    elif match.group(3):   # a duration such as 1:23:45
        return match.group(0)
    elif hour > 12 or match.group(1).startswith("0"):
        half = " PM" if hour >= 12 else " AM"
        hour = hour % 12 or 12
    else:
        half = ""
    if minute == 0:
        return f"{hour}{half or ' o' + chr(39) + 'clock'}"
    return f"{hour} {'oh ' if minute < 10 else ''}{minute}{half}"


def strip_markup(text: str) -> str:
    """Remove what must go before general clean-up: links, citations, emoji, tables."""
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"!?\[([^\]]*)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"]*\")?\)", r"\1", text)
    text = re.sub(r"\^?\[\^[^\]\s]+\]:?|\^\[\d+\]|(?<=[\w.,!?\"')\]])\s?\[\d+(?:\s?[,–-]\s?\d+)*\]", "", text)
    text = re.sub(r"<?\b(?:https?://|www\.)[^\s<>]+>?",
                  _url, text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"^[ \t]*\|?[ \t:|-]*-{3,}[ \t:|-]*$", "", text, flags=re.MULTILINE)   # rules, table dividers
    text = re.sub(r"^[ \t]*\|(.*?)\|[ \t]*$", lambda m: m.group(1).strip().replace("|", ",") + ".",
                  text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    return text.replace("~~", "")


def spoken_forms(text: str) -> str:
    """Spell out symbols, dates, times, money, units and phone numbers."""
    text = _MONEY.sub(_money, text)
    text = re.sub(r"\bRs\.?$", "rupees.", text)   # the app can split a sentence after "Rs."
    text = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})(?:T(?=\d)|\b)",
                  lambda m: _date(m.group(1), int(m.group(2)), int(m.group(3)), m.group(0).rstrip("T"))
                  + (" " if m.group(0).endswith("T") else ""), text)
    text = re.sub(r"(?<![\w/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\w/])", _slash_date, text)
    text = re.sub(r"\b(" + "|".join(_SHORT_MONTHS) + r")\b\.?(?=\s\d)|(?<=\d\s)\b("
                  + "|".join(_SHORT_MONTHS) + r")\b",
                  lambda m: _SHORT_MONTHS[m.group(1) or m.group(2)], text)
    text = re.sub(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(:[0-5]\d)?(?![\d:])"
                  r"(?:\s?([AaPp]\.[Mm]\.|[AaPp][Mm]\b))?", _time, text)
    text = _PHONE.sub(_phone, text)
    text = re.sub(r"(?<![\w.])[-−](?=\d+(?:\.\d+)?\s?(?:°|%))", "minus ", text)
    text = re.sub(r"(\d)\s?%", r"\1 percent", text)
    text = _UNIT.sub(_unit, text)
    text = re.sub(r"\be\.g\.,?", "for example,", text)
    text = re.sub(r"\bi\.e\.,?", "that is,", text)
    text = re.sub(r"\betc\.(?=\s+[A-Z]|\s*$)", "et cetera.", text)
    text = re.sub(r"\betc\b\.?", "et cetera", text)
    text = re.sub(r"\bvs\b\.?", "versus", text)
    text = re.sub(r"\bapprox\b\.?", "approximately", text)
    text = re.sub(r"~\s?(?=\d)", "about ", text)
    text = re.sub(r"\s&\s", " and ", text)
    text = re.sub(r"\s?(?:→|->|=>)\s?", " to ", text)
    text = re.sub(r"\s+([,.!?;])(?=\s|$)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


# --- numbers in words -------------------------------------------------------------
# The voice stumbles over digits, so every number is written out as it is said.

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL_WORDS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                  "nine": "ninth", "twelve": "twelfth"}


def _below_thousand(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10 - 2] + (f" {_ONES[n % 10]}" if n % 10 else "")
    rest = n % 100
    return f"{_ONES[n // 100]} hundred" + (f" and {_below_thousand(rest)}" if rest else "")


def number_words(n: int, indian: bool = False) -> str:
    if n < 1000:
        return _below_thousand(n)
    scales = (((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")) if indian else
              ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")))
    parts = []
    for size, name in scales:
        if n >= size:
            parts.append(f"{number_words(n // size, indian)} {name}")
            n %= size
    if n:
        parts.append(("and " if n < 100 else "") + _below_thousand(n))
    return " ".join(parts)


def _digit_by_digit(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


def _year(n: int) -> str:
    high, low = divmod(n, 100)
    if 2000 <= n < 2010:
        return number_words(n)
    if not low:
        return f"{_below_thousand(high)} hundred"
    return f"{_below_thousand(high)} {'oh ' if low < 10 else ''}{_below_thousand(low)}"


def _cardinal(text: str) -> str:
    """"1,50,000", "3.14", "4410" or "007" as words."""
    whole, _, fraction = text.partition(".")
    indian = bool(re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}", whole))
    digits = whole.replace(",", "")
    if len(digits) > 15 or (len(digits) > 1 and digits.startswith("0")):
        said = _digit_by_digit(digits)
    else:
        said = number_words(int(digits), indian)
    return said + (f" point {_digit_by_digit(fraction)}" if fraction else "")


def _decade(match: re.Match) -> str:
    words = _year(int(match.group(1)))
    return words[:-1] + "ies" if words.endswith("y") else words + "s"


def _ordinal_words(match: re.Match) -> str:
    return _ordinal_of(int(match.group(1).replace(",", "")))


def _ordinal_of(n: int) -> str:
    words = number_words(n).split()
    last = words[-1]
    words[-1] = _ORDINAL_WORDS.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words)


_NUMBER = r"\d+(?:,\d+)*(?:\.\d+)?"
_YEAR = re.compile(r"(?<![\w.,$])((?:1[89]|20)\d\d)(?![\w]|[.,]\d)")
_YEAR_CUE = re.compile(r"(?:\b(?:in|since|year|born|during|until|by|from|of|and|to)|"
                       r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December),?)\s$",
                       re.I)
_COUNTED = re.compile(r"\s+(?:people|users|items|files|points|rupees|dollars|pounds|euros|words|times|metres|"
                      r"kilometres|kilograms|percent|bytes|gigabytes|megabytes)\b", re.I)


def say_numbers(text: str) -> str:
    """Every number left in the text, written as it would be read aloud."""
    text = re.sub(r"\b24/7\b", "24 7", text)
    text = re.sub(r"(?<![\d:])(\d+):(\d+)(?![\d:])", r"\1 to \2", text)
    text = re.sub(r"(?<=\d):(?=\d)", " ", text)
    text = re.sub(r"\b((?:1[89]|20)\d0)s\b", _decade, text)
    text = re.sub(r"\b(\d{1,2}) (?=(?:January|February|March|April|May|June|July|August|September|October|November|December)\b)",
                  lambda m: _ordinal_of(int(m.group(1))) + " ", text)
    text = re.sub(r"(\d\.\d+)s\b", r"\1 seconds", text)
    # "MP4" and "4K": the letters and the number are said separately.
    text = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?!(?:st|nd|rd|th)\b)(?=[A-Za-z])", " ", text)
    text = re.sub(r"(?<=\d)\s?[×]\s?(?=\d)|(?<=\d) x (?=\d)|(?<=\d)\s?\*\s?(?=\d)", " times ", text)
    text = re.sub(r"(?<=\d)\s?÷\s?(?=\d)", " divided by ", text)
    text = re.sub(r"(?<=\d)\s?\+\s?(?=\d)", " plus ", text)
    text = re.sub(r"(?<=\d)\s?=\s?(?=-?\d)", " equals ", text)
    text = re.sub(r"(?<![\w/.])1/2(?![\w/])", "one half", text)
    text = re.sub(r"(?<![\w/.])1/4(?![\w/])", "one quarter", text)
    text = re.sub(r"(?<![\w/.])3/4(?![\w/])", "three quarters", text)
    text = re.sub(rf"(?<![\w/])({_NUMBER})/(5|10|100)(?![\w/])", r"\1 out of \2", text)
    text = re.sub(r"(?<![\w.])(\d+)\s?[–-]\s?(?=\d+(?![\w-]))", r"\1 to ", text)
    text = re.sub(r"(?<![\w.)])[-−](?=\d)", "minus ", text)
    text = re.sub(r"(?<![\w.])(\d+)\s?GB?\b(?=\s+free)", r"\1 gigabytes", text)
    text = re.sub(r"(?<![\w.])(\d+(?:,\d+)*)(?:st|nd|rd|th)\b", _ordinal_words, text)
    # Versions and addresses: 3.14.0 is read part by part.
    text = re.sub(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w]|\.\d)",
                  lambda m: " point ".join(_cardinal(part) for part in m.group(0).split(".")), text)
    text = _YEAR.sub(lambda m: _year(int(m.group(1)))
                     if _YEAR_CUE.search(m.string[:m.start()]) and not _COUNTED.match(m.string, m.end())
                     else m.group(1), text)
    return re.sub(_NUMBER, lambda m: _cardinal(m.group(0)), text)
