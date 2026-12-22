"""QLoRA fine-tuning of a small instruct model with Unsloth. Needs a GPU; a free Colab T4 is enough.

    python src/train.py
"""
import json
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must be imported before trl and transformers
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from schema import build_messages

ROOT = Path(__file__).resolve().parent.parent

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"  # Apache 2.0. The 3B version has a research-only licence.
MAX_SEQ_LENGTH = 4608  # the longest visit plus its note is about 4,450 tokens, so nothing is cut off
LORA_RANK = 16
LORA_ALPHA = 16
LEARNING_RATE = 2e-4
EPOCHS = 4
BATCH_SIZE = 2
GRAD_ACCUMULATION = 4  # weights are updated once per 8 visits
SEED = 3407


def load_split(name, tokenizer):
    with open(ROOT / "data" / f"{name}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    texts = [tokenizer.apply_chat_template(build_messages(r["dialogue"], r["note"]), tokenize=False) for r in rows]
    return Dataset.from_dict({"text": texts})


def main():
    # 4-bit base weights stay frozen; only the small LoRA matrices are trained. That is the "Q" and "LoRA" in QLoRA.
    model, tokenizer = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",  # recomputes activations to save memory on long visits
        random_state=SEED,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=load_split("train", tokenizer),
        eval_dataset=load_split("valid", tokenizer),
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            packing=False,  # one visit per row, so the batch size really means visits
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=GRAD_ACCUMULATION,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            warmup_steps=5,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=5,
            disable_tqdm=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,  # keep the epoch with the lowest validation loss, not the last one
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=SEED,
            output_dir=str(ROOT / "outputs" / "checkpoints"),
            report_to="none",
        ),
    )
    # Only the note counts towards the loss. The model should not learn to imitate the conversation.
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    adapter = ROOT / "outputs" / "adapter"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)

    evals = [(round(h["epoch"], 2), round(h["eval_loss"], 4)) for h in trainer.state.log_history if "eval_loss" in h]
    stats = {
        "base_model": BASE_MODEL,
        "train_visits": len(trainer.train_dataset),
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "trainable_parameters": trainable,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUMULATION,
        "steps": trainer.state.global_step,
        "validation_loss_by_epoch": evals,
        "best_validation_loss": trainer.state.best_metric,
        "training_minutes": round(minutes, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
