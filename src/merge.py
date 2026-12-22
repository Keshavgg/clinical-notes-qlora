"""Merge the LoRA adapter into the full-precision base model, ready for llama.cpp.

    python src/merge.py
"""
from pathlib import Path

from unsloth import FastLanguageModel

from train import MAX_SEQ_LENGTH

ROOT = Path(__file__).resolve().parent.parent

model, tokenizer = FastLanguageModel.from_pretrained(
    str(ROOT / "outputs" / "adapter"), max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True
)
model.save_pretrained_merged(str(ROOT / "outputs" / "merged"), tokenizer, save_method="merged_16bit")
