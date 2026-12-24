"""Upload the LoRA adapter, the GGUF file and the results to the Hugging Face Hub.

    python src/upload.py

Does nothing without a token: set HF_TOKEN or run `hf auth login` first.
"""
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent
REPO_NAME = "clinical-notes-qwen2.5-1.5b-lora"

CARD = """---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
language: en
tags: [lora, qlora, unsloth, clinical-notes, gguf]
---

# Clinical notes: Qwen2.5-1.5B-Instruct + LoRA

Turns a doctor-patient conversation into one JSON object with `chief_complaint`, `history`, `medications`,
`assessment` and `plan`. Trained on {train_visits} role-played visits from
[ACI-Bench](https://github.com/wyim/aci-bench) (CC BY 4.0).

- LoRA adapter: the files in this folder
- 4-bit GGUF for llama.cpp or Ollama: `clinical-notes-q4_k_m.gguf`
- Outputs and scores on 79 held-out visits: `results/`
- Code, system prompt, results and error analysis: https://github.com/Keshavgg/clinical-notes-qlora

**Not for clinical use.** The model still invents facts; see the error analysis in the repository.
"""


def main():
    if not get_token():
        print("not signed in to Hugging Face, nothing uploaded")
        return
    api = HfApi()
    repo = f"{api.whoami()['name']}/{REPO_NAME}"
    stats = json.loads((ROOT / "results" / "train_stats.json").read_text())
    adapter = ROOT / "outputs" / "adapter"
    (adapter / "README.md").write_text(CARD.format(train_visits=stats["train_visits"]))

    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=adapter)
    api.upload_folder(repo_id=repo, folder_path=ROOT / "results", path_in_repo="results")
    api.upload_file(
        repo_id=repo,
        path_or_fileobj=ROOT / "outputs" / "clinical-notes-q4_k_m.gguf",
        path_in_repo="clinical-notes-q4_k_m.gguf",
    )
    print(f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
