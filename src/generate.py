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
BATCH_SIZE = 8


def main(which):
    source = BASE_MODEL if which == "base" else str(ROOT / "outputs" / "adapter")
    model, tokenizer = FastLanguageModel.from_pretrained(source, max_seq_length=MAX_SEQ_LENGTH + 1024, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"

    with open(ROOT / "data" / "test.jsonl") as f:
        rows = [json.loads(line) for line in f]
    rows.sort(key=lambda r: len(r["dialogue"]))  # similar lengths together means less padding

    results, start = [], time.time()
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        prompts = [
            tokenizer.apply_chat_template(build_messages(r["dialogue"]), tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            # Greedy decoding for both models: no luck involved, and the run can be repeated.
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.0)
        texts = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        results += [{"id": r["id"], "output": t} for r, t in zip(batch, texts)]
        print(f"{which}: {len(results)}/{len(rows)} notes, {time.time() - start:.0f}s", flush=True)

    results.sort(key=lambda r: r["id"])
    path = ROOT / "results" / f"{which}_outputs.jsonl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)


if __name__ == "__main__":
    main(sys.argv[1])
