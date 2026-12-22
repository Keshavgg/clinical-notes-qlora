"""Turn ACI-Bench (doctor-patient conversations + clinical notes) into five-field JSON notes.

    python src/prepare_data.py

Source: https://github.com/wyim/aci-bench (CC BY 4.0). No real patients: the visits were role-played.
Writes data/train.jsonl, data/valid.jsonl and data/test.jsonl.
"""
import csv
import io
import json
import re
import urllib.request
from pathlib import Path

from facts import DRUGS, numbers_in, was_said
from schema import FIELDS

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "https://raw.githubusercontent.com/wyim/aci-bench/main/data/challenge_data/"

# ACI-Bench comes with fixed splits. The two MEDIQA-Chat 2023 test sets (80 visits) are held out.
# The third test set joins the training data, because 67 visits alone is very little.
SPLITS = {
    "train": ["train.csv", "clef_taskC_test3.csv"],
    "valid": ["valid.csv"],
    "test": ["clinicalnlp_taskB_test1.csv", "clinicalnlp_taskC_test2.csv"],
}

# Note heading -> our field. None = read past it (exam findings, lab results and so on).
HEADINGS = {
    "chief complaint": "chief_complaint",
    "cc": "chief_complaint",
    "history of present illness": "hpi",
    "hpi": "hpi",
    "medical history": "history",
    "past medical history": "history",
    "past history": "history",
    "surgical history": "history",
    "past surgical history": "history",
    "family history": "history",
    "social history": "history",
    "birth history": "history",
    "gynecologic history": "history",
    "allergies": "history",
    "medications": "medications",
    "current medications": "medications",
    "assessment": "assessment",
    "impression": "assessment",
    "plan": "plan",
    "instructions": "plan",
    "assessment and plan": "assessment_and_plan",
    "review of systems": "ros",
    "review of symptoms": "ros",
    "physical exam": None,
    "physical examination": None,
    "exam": None,
    "vitals": None,
    "vitals reviewed": None,
    "results": None,
    "procedure": None,
    "procedures": None,
    "orders": None,
    "subjective": None,
}

# Labels used inside "assessment and plan" paragraphs.
REASONING_LABEL = re.compile(r"^medical reasoning\s*:\s*", re.I)
ACTION_LABEL = re.compile(
    r"^(additional testing|medical treatments?|specialist referrals?|patient education and counseling)\s*:\s*", re.I
)
# Closing line that is pasted into many notes but is rarely said in the visit.
BOILERPLATE = re.compile(r"^patient agreements\s*:", re.I)
PATIENT_INTRO = re.compile(r"(\bis|^[A-Z][a-z]+ [A-Z][a-z]+,?) an? [\w-]*\s?\d*\s?-?year[- ]old\b")

AMOUNT = r"\d[\d.,/]*\s?(?:mg|mcg|milligrams?|micrograms?|units?|grams?|g|ml|iu)\b(?:\s?tablets?)?"
FREQUENCY = (
    r"(?:once|twice|one time|two times|three times|four times|\d+ times|every|each|per|a|by mouth|daily|nightly|weekly|"
    r"monthly|day|week|month|morning|evening|night|bedtime|at|in|the|as|needed|\d+ hours|\d+ days|other|hours?)"
)
DOSE = re.compile(rf"\s*(?:to|at|of|,)?\s*({AMOUNT})((?:,?\s+{FREQUENCY}\b)*)", re.I)
# A drug in such a sentence is a new prescription. It belongs in the plan, not in the medication list.
NEW_DRUG = re.compile(
    r"\b(start|initiate|begin|prescri\w+|recommend\w*|suggest\w*|trial|try|order\w*|switch|consider|provided|will give|"
    r"add|we will use|sent in)\b", re.I
)
STILL_TAKING = re.compile(r"\b(continue|increase|decrease|refill\w*|remain|stay|currently|has been|is on|taking|takes)\b", re.I)


def read_sections(note):
    """Yield (field, line) for every text line that sits under a heading we use."""
    field = None
    for raw in note.splitlines():
        raw = re.sub(r">(?=[A-Z])", "", raw)
        line = re.sub(r"^[\s•\-\*>]+|^\s*\d+[.)]\s+", "", raw).strip()
        if not line:
            continue
        heading = line.rstrip(":").strip().lower()
        if heading in HEADINGS:
            field = HEADINGS[heading]
        elif field:
            yield field, line


def as_sentence(line):
    line = re.sub(r"\s+", " ", line).strip()
    return line if line[-1:] in ".:;?!" else line + "."


def split_assessment_and_plan(lines):
    """'Medical Reasoning' goes to the assessment; treatment, tests and referrals go to the plan."""
    assessment, plan, problem, announced = [], [], "", ""
    for line in lines:
        if BOILERPLATE.match(line) or PATIENT_INTRO.search(line):
            continue
        if REASONING_LABEL.match(line):
            assessment.append(as_sentence(REASONING_LABEL.sub("", line)))
        elif ACTION_LABEL.match(line):
            if problem and problem != announced:  # say once which problem the actions belong to
                plan.append(problem.rstrip(".") + ":")
                announced = problem
            plan.append(as_sentence(ACTION_LABEL.sub("", line)))
        else:  # a line without a label is the name of the next problem
            problem = line
            assessment.append(as_sentence(line))
    return assessment, plan


def list_current_medications(sentences):
    """Fewer than half of the notes have a medication section. Leaving the field empty in the others would
    teach the model to drop drugs, so collect them from the rest of the note, with the latest dose."""
    found = {}
    for sentence in sentences:
        if NEW_DRUG.search(sentence) and not STILL_TAKING.search(sentence):
            continue
        for match in re.finditer(r"[A-Za-z][A-Za-z-]+", sentence):
            name = match.group().lower()
            if name not in DRUGS:
                continue
            dose = DOSE.match(sentence[match.end() :])
            detail = re.sub(r"\s+", " ", (dose.group(1) + dose.group(2))).strip(" ,") if dose else ""
            detail = re.sub(r"(?:\s(?:at|in|the|as|a|per|by|every|each|other))+$", "", detail)
            if detail or name not in found:
                found[name] = detail
    return [f"{name.capitalize()} {detail}".strip() + "." for name, detail in found.items()]


def remove_patient_name(text):
    """Notes open with a full name ("James Allen is a 57-year-old"), but most surnames are never said in
    the conversation. Training on them teaches the model to make names up."""
    names = re.findall(r"(?:Mr\.|Mrs\.|Ms\.|Miss)\s+((?:[A-Z][a-z]+\s?){1,3})", text)
    names += re.findall(r"(?:^|[.:]\s|patient\s)((?:[A-Z][a-z]+\s){1,3})(?:is )?an? [\w-]*\s?\d*\s?-?year", text)
    parts = {p for name in names for p in name.split() if p not in {"The", "Patient", "He", "She"}}
    if not parts:
        return text
    one = "(?:" + "|".join(sorted(map(re.escape, parts), key=len, reverse=True)) + ")"
    pattern = re.compile(rf"(?:[Tt]he patient\s+)?(?:(?:Mr\.|Mrs\.|Ms\.|Miss)\s+)?\b{one}(?:\s+{one})*\b")

    def replacement(match):
        before = text[: match.start()].rstrip()
        return "The patient" if not before or before[-1] in ".:?!" else "the patient"

    return pattern.sub(replacement, text)


def remove_unsaid_age(text, said):
    """Nearly half of the notes give an age ("a 64-year-old male") that nobody mentions in the visit."""

    def replacement(match):
        article, age = match.groups()
        if was_said(age, said):
            return match.group()
        return "a " if article else ""

    return re.sub(r"\b(an? )?(\d+)[- ]years?[- ]old,? ", replacement, text)


def note_to_json(note, dialogue):
    lines = {field: [] for field in (*FIELDS, "hpi", "ros", "assessment_and_plan")}
    for field, line in read_sections(note):
        lines[field].append(line)

    # Some notes put the "Medical Reasoning / Medical Treatment" labels under "Assessment" or "Plan".
    for field in ("assessment", "plan"):
        if any(REASONING_LABEL.match(l) or ACTION_LABEL.match(l) for l in lines[field]):
            lines["assessment_and_plan"] += lines[field]
            lines[field] = []
    assessment, plan = split_assessment_and_plan(lines["assessment_and_plan"])

    result = {
        "chief_complaint": [as_sentence(l) for l in lines["chief_complaint"]],
        # A quarter of the notes have no HPI and list the symptoms under "review of systems" instead.
        "history": [as_sentence(l) for l in (lines["hpi"] or lines["ros"]) + lines["history"]],
        "medications": [as_sentence(l) for l in lines["medications"]],
        "assessment": assessment + [as_sentence(l) for l in lines["assessment"]],
        "plan": plan + [as_sentence(l) for l in lines["plan"] if not BOILERPLATE.match(l)],
    }
    if not result["medications"]:
        text = " ".join(result["history"] + result["assessment"] + result["plan"])
        result["medications"] = list_current_medications(re.split(r"(?<=[.?!])\s+", text))
    said = numbers_in(dialogue)
    return {field: remove_unsaid_age(remove_patient_name(" ".join(result[field])), said).strip() for field in FIELDS}


def load(filename):
    with urllib.request.urlopen(SOURCE + filename) as response:
        return list(csv.DictReader(io.StringIO(response.read().decode("utf-8"))))


def main():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    seen = {}
    for split, filenames in SPLITS.items():
        rows, dropped = [], []
        for filename in filenames:
            for row in load(filename):
                note = note_to_json(row["note"], row["dialogue"])
                if not (note["history"] and note["assessment"] and note["plan"]):
                    dropped.append(row["encounter_id"])  # the note mixes assessment and plan, or misses one
                    continue
                rows.append({"id": row["encounter_id"], "dialogue": row["dialogue"].strip(), "note": note})
                assert row["dialogue"] not in seen, "the same conversation is in two splits"
                seen[row["dialogue"]] = split
        with open(out / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        filled = {field: sum(bool(r["note"][field]) for r in rows) for field in FIELDS}
        print(f"{split}: {len(rows)} visits, dropped {dropped}, filled fields {filled}")


if __name__ == "__main__":
    main()
