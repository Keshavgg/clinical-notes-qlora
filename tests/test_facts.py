import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from facts import numbers_in, unsupported_facts  # noqa: E402
from schema import FIELDS  # noqa: E402


def note(**fields):
    return {**dict.fromkeys(FIELDS, ""), **fields}


def test_spoken_numbers_are_understood():
    assert "25" in numbers_in("twenty five milligrams")
    assert "320" in numbers_in("three hundred and twenty")
    assert "500" in numbers_in("metformin five hundred")


def test_blood_pressure_said_in_halves_is_not_an_invented_number():
    drugs, numbers = unsupported_facts(note(history="BP was 120/80."), "it was one twenty over eighty")
    assert numbers == []


def test_invented_drug_and_dose_are_found():
    drugs, numbers = unsupported_facts(
        note(plan="Start lisinopril 40 mg daily. Continue metformin."), "keep taking your metformin please"
    )
    assert drugs == ["lisinopril"]
    assert numbers == ["40"]
