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


def main(which):
    source = BASE_MODEL if which == "base" else str(ROOT / "outputs" / "adapter")
    model, tokenizer = FastLanguageModel.from_pretrained(source, max_seq_length=MAX_SEQ_LENGTH + 1024, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    with open(ROOT / "data" / "test.jsonl") as f:
        rows = [json.loads(line) for line in f]

    # One visit at a time, so nothing needs padding. In my first run, with padded batches of 8, the fine-tuned
    # model repeated a sentence until the token limit in 47 of 79 notes.
    results, start = [], time.time()
    for number, row in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(
            build_messages(row["dialogue"]), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            # Greedy decoding without a repetition penalty for both models: no luck involved, repeatable.
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.0)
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
