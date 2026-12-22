"""Simple checks for facts in a note that were never said in the conversation: drug names and numbers."""
import re
from pathlib import Path

DRUGS = set((Path(__file__).resolve().parent / "drugs.txt").read_text().split())

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD_VALUE = {w: i for i, w in enumerate(ONES)} | {w: (i + 2) * 10 for i, w in enumerate(TENS)}


def numbers_in(text):
    """All numbers in a text, written as digits ("20") or as words ("twenty five")."""
    text = text.lower().replace(",", "").replace("covid-19", "covid")
    found = set(re.findall(r"\d+(?:\.\d+)?", text))
    previous = 0
    for word in re.findall(r"[a-z]+", text):
        value = WORD_VALUE.get(word)
        if word in ("hundred", "thousand"):  # "five hundred", "a thousand"
            value = max(previous, 1) * (100 if word == "hundred" else 1000)
        elif value is not None and previous >= 20 and value < (100 if previous % 100 == 0 else 10):
            value += previous  # "twenty" + "five" = 25, "three hundred" + "twenty" = 320
        if value is not None:
            found.add(str(value))
            previous = value
        elif word != "and":
            previous = 0
    return found


def was_said(number, said):
    """Longer numbers are often spoken in two halves: "one twenty over eighty" is written 120/80."""
    if number in said:
        return True
    halves = [(number[:i], number[i:].lstrip("0") or "0") for i in range(1, len(number))]
    return len(number) > 2 and any(a in said and b in said for a, b in halves)


def drugs_in(text):
    return {w for w in re.findall(r"[a-z][a-z-]+", text.lower()) if w in DRUGS}


def unsupported_facts(note, dialogue):
    """Drug names, and numbers from 10 up, that are in the note but nowhere in the conversation."""
    text = re.sub("covid-19", "covid", " ".join(note.values()), flags=re.I)
    said = numbers_in(dialogue)
    drugs = sorted(drugs_in(text) - drugs_in(dialogue))
    numbers = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
    return drugs, sorted({n for n in numbers if float(n) >= 10 and not was_said(n, said)})
