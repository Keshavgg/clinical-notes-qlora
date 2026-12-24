"""Write notes for the held-out visits, with the base model or the fine-tuned one.

    python src/generate.py base
    python src/generate.py finetuned

Both models run in 16 bits with plain transformers. For the fine-tuned one the adapter is merged into the base
model, so this is the same model that merge.py exports.
"""
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from schema import BASE_MODEL, build_messages

ROOT = Path(__file__).resolve().parent.parent
MAX_NEW_TOKENS = 1200  # the longest reference note has 1,147 tokens
REPETITION_PENALTY = 1.1  # the value Qwen ships in its generation_config.json; without it the notes get stuck


def load_model(which):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cuda")
    if which == "finetuned":
        model = PeftModel.from_pretrained(model, str(ROOT / "outputs" / "adapter")).merge_and_unload()
    return model.eval()


def main(which):
    model, tokenizer = load_model(which), AutoTokenizer.from_pretrained(BASE_MODEL)

    with open(ROOT / "data" / "test.jsonl") as f:
        rows = [json.loads(line) for line in f]

    results, start = [], time.time()
    for number, row in enumerate(rows, 1):  # one visit at a time, so nothing needs padding
        prompt = tokenizer.apply_chat_template(
            build_messages(row["dialogue"]), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            # Greedy decoding, so a rerun gives the same notes.
            output = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=REPETITION_PENALTY
            )
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        results.append({"id": row["id"], "output": text})
        if number % 10 == 0 or number == len(rows):
            print(f"{which}: {number}/{len(rows)} notes, {time.time() - start:.0f}s", flush=True)

    results.sort(key=lambda r: r["id"])
    path = ROOT / "results" / f"{which}_outputs.jsonl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)


if __name__ == "__main__":
    main(sys.argv[1])
