"""The base model, the note format and the prompt. Training, evaluation and serving all import from here,
so the model always sees exactly the same instructions."""
import json

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"  # Apache 2.0. The 3B version has a research-only licence.

FIELDS = ("chief_complaint", "history", "medications", "assessment", "plan")

SYSTEM_PROMPT = (
    "You are a clinical scribe. Read the doctor-patient conversation and write the visit note "
    "as one JSON object with exactly these keys: chief_complaint, history, medications, assessment, plan. "
    "Every value is a string. Use only facts stated in the conversation. "
    "If something was not discussed, use an empty string. Return only the JSON object."
)


def build_messages(dialogue, note=None):
    """Chat messages for one visit. Pass the note only for training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": dialogue.strip()},
    ]
    if note is not None:
        ordered = {field: note[field] for field in FIELDS}
        messages.append({"role": "assistant", "content": json.dumps(ordered, ensure_ascii=False)})
    return messages


def is_valid_note(obj):
    """Valid means: a JSON object with exactly the five fields, all strings."""
    return isinstance(obj, dict) and set(obj) == set(FIELDS) and all(isinstance(v, str) for v in obj.values())


def parse_strict(text):
    """The whole output must be the JSON object. Returns the note or None."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return obj if is_valid_note(obj) else None


def parse_lenient(text):
    """Best effort, used only to score content: ignores code fences and text around the object,
    turns lists and nested values into plain text and fills missing fields with ''."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return {field: _flatten(obj.get(field, "")) for field in FIELDS}


def _flatten(value):
    if value is None:
        return ""
    if isinstance(value, dict):
        return ". ".join(f"{k}: {_flatten(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ". ".join(_flatten(v) for v in value)
    return str(value)
