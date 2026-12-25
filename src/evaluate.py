"""Compare the base model with the fine-tuned one on the held-out visits. Runs on a CPU.

    python src/evaluate.py

Reads the notes in results/: base_outputs.jsonl, finetuned_outputs.jsonl and, if they are there, gguf_outputs.jsonl
from the exported 4-bit model and huggingface_gguf_outputs.jsonl from the one on Hugging Face. Writes
results/metrics.json and results/invented_candidates.md, a list of possible invented facts to check by reading the
conversation.
"""
import json
import re
from collections import Counter
from pathlib import Path

from rouge_score import rouge_scorer

from facts import unsupported_facts
from schema import FIELDS, parse_lenient, parse_strict

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EMPTY = dict.fromkeys(FIELDS, "")

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference, prediction):
    return rouge.score(reference, prediction)["rougeL"].fmeasure


def why_invalid(text):
    """The first reason why an output fails the strict check. None if it passes."""
    if parse_strict(text) is not None:
        return None
    try:
        obj = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except json.JSONDecodeError:
        return "broken or cut-off JSON"
    if set(obj) != set(FIELDS):
        return "wrong fields"
    if not all(isinstance(value, str) for value in obj.values()):
        return "a value is not a string"
    return "text around the JSON"


def score(outputs, tests):
    strict = sum(parse_strict(outputs[t["id"]]) is not None for t in tests)
    lenient = sum(parse_lenient(outputs[t["id"]]) is not None for t in tests)

    per_field = {field: [] for field in FIELDS}
    whole_note, filled_wrongly, empty_references = [], 0, 0
    with_drug = with_number = 0
    for t in tests:
        note = parse_lenient(outputs[t["id"]]) or EMPTY  # unusable output scores zero
        for field in FIELDS:
            if t["note"][field]:
                per_field[field].append(rouge_l(t["note"][field], note[field]))
            else:  # nothing to compare with; count how often the model writes something anyway
                empty_references += 1
                filled_wrongly += bool(note[field].strip())
        whole_note.append(rouge_l(" ".join(t["note"].values()), " ".join(note.values())))
        drugs, numbers = unsupported_facts(note, t["dialogue"])
        with_drug += bool(drugs)
        with_number += bool(numbers)

    n = len(tests)
    return {
        "valid_json_pct": round(100 * strict / n, 1),
        "invalid_because": dict(Counter(filter(None, (why_invalid(outputs[t["id"]]) for t in tests)))),
        "json_found_after_cleanup_pct": round(100 * lenient / n, 1),
        "rouge_l_whole_note": round(sum(whole_note) / n, 3),
        "rouge_l_by_field": {f: round(sum(v) / len(v), 3) for f, v in per_field.items()},
        "empty_fields_filled_anyway": f"{filled_wrongly}/{empty_references}",
        "notes_with_unsupported_drug_pct": round(100 * with_drug / n, 1),
        "notes_with_unsupported_number_pct": round(100 * with_number / n, 1),
    }


def write_candidates(outputs, tests, path):
    lines = ["# Possible invented facts in the fine-tuned notes", "", "Found by the automatic check; not all are errors."]
    for t in tests:
        note = parse_lenient(outputs[t["id"]]) or EMPTY
        drugs, numbers = unsupported_facts(note, t["dialogue"])
        for fact in drugs + numbers:
            for field, text in note.items():
                for sentence in re.split(r"(?<=[.?!])\s+", text):
                    if re.search(rf"(?<![\w.]){re.escape(fact)}(?![\w])", sentence, re.I):
                        lines.append(f"- {t['id']} | {field} | **{fact}** | {sentence}")
    path.write_text("\n".join(lines) + "\n")


def main():
    with open(ROOT / "data" / "test.jsonl") as f:
        tests = [json.loads(line) for line in f]
    metrics, outputs = {"held_out_visits": len(tests)}, {}
    for model in ("base", "finetuned", "gguf", "huggingface_gguf"):
        path = RESULTS / f"{model}_outputs.jsonl"
        if "gguf" in model and not path.exists():
            continue
        with open(path) as f:
            outputs[model] = {r["id"]: r["output"] for r in map(json.loads, f)}
        metrics[model] = score(outputs[model], tests)
    # The same check on the human notes shows how many alarms are false or come from the data itself.
    metrics["reference_notes"] = {
        k: v for k, v in score({t["id"]: json.dumps(t["note"]) for t in tests}, tests).items() if "unsupported" in k
    }
    write_candidates(outputs["finetuned"], tests, RESULTS / "invented_candidates.md")
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
