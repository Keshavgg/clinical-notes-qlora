"""Write notes for the held-out visits, with the base model or the fine-tuned one.

    python src/generate.py base
    python src/generate.py finetuned
"""
import json
import sys
import time
from pathlib import Path

from unsloth import FastLanguageModel

import torch

from schema import build_messages
from train import BASE_MODEL, MAX_SEQ_LENGTH

ROOT = Path(__file__).resolve().parent.parent
MAX_NEW_TOKENS = 1200  # the longest reference note has 1,147 tokens
REPETITION_PENALTY = 1.1  # the value Qwen ships in its generation_config.json


def main(which):
    source = BASE_MODEL if which == "base" else str(ROOT / "outputs" / "adapter")
    model, tokenizer = FastLanguageModel.from_pretrained(source, max_seq_length=MAX_SEQ_LENGTH + 1024, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    with open(ROOT / "data" / "test.jsonl") as f:
        rows = [json.loads(line) for line in f]

    # One visit at a time, so nothing needs padding.
    results, start = [], time.time()
    for number, row in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(
            build_messages(row["dialogue"]), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            # Greedy decoding, so a rerun gives the same notes. With the penalty switched off (1.0), as in the first
            # two runs, the fine-tuned model often repeated one sentence until the token limit.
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
