import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from facts import numbers_in
from prepare_data import list_current_medications, note_to_json, remove_patient_name, remove_unsaid_age  # noqa: E402
from schema import parse_lenient, parse_strict  # noqa: E402

NOTE = """CHIEF COMPLAINT

Back pain.

HISTORY OF PRESENT ILLNESS

James Allen is a 57-year-old male who presents today with back pain. He is still on his metformin.

PHYSICAL EXAM

Pain to palpation at L5.

ASSESSMENT AND PLAN

James Allen is a 57-year-old male who presents today with back pain.

1. Acute lumbar strain.
- Medical Reasoning: He felt a pop while golfing.
- Medical Treatment: Initiate meloxicam 15 mg once daily.

2. Diabetes type 2.
- Medical Treatment: Increase metformin to 1000 mg twice daily.

Patient Agreements: The patient understands and agrees with the plan.
"""


DIALOGUE = "[doctor] so you are fifty seven now and your back hurts ? [patient] yes"


def test_reasoning_goes_to_assessment_and_treatment_to_plan():
    note = note_to_json(NOTE, DIALOGUE)
    assert note["chief_complaint"] == "Back pain."
    assert note["assessment"] == "Acute lumbar strain. He felt a pop while golfing. Diabetes type 2."
    assert note["plan"] == (
        "Acute lumbar strain: Initiate meloxicam 15 mg once daily. "
        "Diabetes type 2: Increase metformin to 1000 mg twice daily."
    )


def test_exam_findings_and_boilerplate_are_left_out():
    text = " ".join(note_to_json(NOTE, DIALOGUE).values())
    assert "L5" not in text and "understands and agrees" not in text


def test_patient_name_is_removed():
    assert note_to_json(NOTE, DIALOGUE)["history"].startswith("The patient is a 57-year-old male")
    assert remove_patient_name("Ms. Diaz reports a cough.") == "The patient reports a cough."


def test_age_is_kept_only_if_it_was_said():
    text = "The patient is an 83-year-old female."
    assert remove_unsaid_age(text, numbers_in("i am eighty three")) == text
    assert remove_unsaid_age(text, numbers_in("i feel old")) == "The patient is a female."


def test_medications_use_latest_dose_and_skip_new_prescriptions():
    assert note_to_json(NOTE, DIALOGUE)["medications"] == "Metformin 1000 mg twice daily."
    assert list_current_medications(["We will prescribe ibuprofen 600 mg."]) == []


def test_strict_and_lenient_parsing():
    good = '{"chief_complaint": "a", "history": "b", "medications": "", "assessment": "c", "plan": "d"}'
    assert parse_strict(good) is not None
    assert parse_strict("```json\n" + good + "\n```") is None
    assert parse_lenient("```json\n" + good + "\n```")["plan"] == "d"
    assert parse_strict('{"plan": "d"}') is None
    assert parse_lenient('{"plan": ["x", "y"]}')["plan"] == "x. y"
