import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluate import why_invalid  # noqa: E402
from schema import FIELDS  # noqa: E402

NOTE = dict.fromkeys(FIELDS, "text")


def test_why_invalid():
    assert why_invalid(json.dumps(NOTE)) is None
    assert why_invalid("```json\n" + json.dumps(NOTE) + "\n```") == "text around the JSON"
    assert why_invalid(json.dumps(NOTE | {"patient": "Ann"})) == "wrong fields"
    assert why_invalid(json.dumps(NOTE | {"plan": ["rest", "ice"]})) == "a value is not a string"
    assert why_invalid(json.dumps(NOTE)[:-10]) == "broken or cut-off JSON"
