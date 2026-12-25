# Clinical notes from doctor-patient conversations

A 1.5B model that turns the conversation of a doctor's visit into a JSON note with `chief_complaint`, `history`,
`medications`, `assessment` and `plan`. It is fine-tuned with QLoRA (Unsloth) on a free Colab T4, exported to a 4-bit
GGUF (986 MB) and served with llama.cpp.

- **Model:** [LoRA adapter and GGUF file on Hugging Face](https://huggingface.co/Keshav12345654321234/clinical-notes-qwen2.5-1.5b-lora),
  from my first training run
- **Recorded run:** [notebooks/run_all_colab.ipynb](notebooks/run_all_colab.ipynb), every step from setup to serving

## Results

79 held-out visits. Every model gets the same prompt and the same greedy decoding. The first three columns are the recorded
notebook run: the base and the fine-tuned model in 16 bits, the GGUF in llama.cpp. The fourth is the file on Hugging Face,
which comes from [another training run](#training).

| | Base model | Fine-tuned | Fine-tuned, 4-bit GGUF | GGUF on Hugging Face | Human notes |
|---|---|---|---|---|---|
| Valid JSON with exactly the five fields | 96.2% | 93.7% | 98.7% | 98.7% | – |
| ROUGE-L, whole note | 0.161 | 0.308 | 0.318 | 0.305 | – |
| ROUGE-L, `chief_complaint` | 0.522 | 0.654 | 0.654 | 0.662 | – |
| ROUGE-L, `history` | 0.107 | 0.289 | 0.299 | 0.289 | – |
| ROUGE-L, `medications` | 0.045 | 0.514 | 0.491 | 0.496 | – |
| ROUGE-L, `assessment` | 0.211 | 0.330 | 0.327 | 0.332 | – |
| ROUGE-L, `plan` | 0.146 | 0.291 | 0.291 | 0.281 | – |
| Notes with a drug that nobody mentioned | 2.5% | 3.8% | 2.5% | 3.8% | 7.6% |
| Notes with a number from 10 up that nobody said | 1.3% | 20.3% | 21.5% | 20.3% | 15.2% |

- **The format was not the problem.** The base model already follows the prompt in 96% of the notes.
- **The content got better.** ROUGE-L almost doubles. The biggest gain is in `medications`, which the base model leaves
  empty in 73 of 79 notes.
- **The price is invention.** One fine-tuned note in five contains a number that nobody said. The notes are also longer:
  225 words in the median, against 56 for the base model and 305 for the human notes.
- **4 bits cost nothing here.** The GGUF scores as well as the 16-bit model, and the file is small enough for a phone.
- **The file on Hugging Face is as good as the recorded run.** Small differences between the columns are noise, because
  training does not repeat exactly: one more run with the recorded code, data and seed scored 97.5% valid JSON and a ROUGE-L
  of 0.320 (its GGUF 98.7% and 0.316).

The notes in the fourth column were written on a CPU, because my free GPU time had run out by then.

## Run it

**Everything on a free Colab GPU, in about an hour:** open
[the notebook in Colab](https://colab.research.google.com/github/Keshavgg/clinical-notes-qlora/blob/main/notebooks/run_all_colab.ipynb),
choose Runtime → Change runtime type → T4 GPU, then Runtime → Run all. No account or token is needed.

**Only the scores, on any computer:**

```bash
pip install -r requirements.txt
python src/prepare_data.py   # downloads ACI-Bench and writes data/
python src/evaluate.py       # scores the notes in results/
pytest
```

**Only the finished model**, with [llama.cpp](https://github.com/ggml-org/llama.cpp) installed:

```bash
llama-server -hf Keshav12345654321234/clinical-notes-qwen2.5-1.5b-lora -c 8192 --port 8099
python src/ask_server.py       # in a second terminal: sends one held-out visit
python src/ask_server.py all   # all 79, and saves the notes for evaluate.py
```

| File | What it does |
|---|---|
| `src/prepare_data.py` | turns ACI-Bench's free-text notes into the five fields |
| `src/schema.py` | the prompt, the note format and the check for valid JSON |
| `src/train.py` | QLoRA training |
| `src/generate.py` | writes the notes for the held-out visits, for `base` or `finetuned` |
| `src/evaluate.py`, `src/facts.py` | the scores: valid JSON, ROUGE-L, drugs and numbers that nobody said |
| `src/merge.py`, `src/export_gguf.sh` | merge the adapter, convert to GGUF, quantise to Q4_K_M |
| `src/serve.sh`, `src/ask_server.py` | start llama.cpp and send it one visit, or all of them |

## Data

[ACI-Bench](https://github.com/wyim/aci-bench) (CC BY 4.0): role-played visits with a written note, so no real
patients.

| Split | Visits | From |
|---|---|---|
| Training | 106 | `train` and the CLEF task C test set |
| Validation | 20 | `valid` |
| Test, held out | 79 | the two ClinicalNLP test sets (tasks B and C) |

One training visit and one test visit are left out, because their notes do not have both an assessment and a plan.

The notes are free text. Rules based on their headings fill the five fields, and three choices matter:

- **Names and ages that nobody says in the visit are removed.** The original notes open with a full name and an age.
  Training on them teaches the model to make them up.
- **Exam findings and lab results are left out**, because the five fields have no place for them.
- **Medications are collected from the whole note** if it has no medication section, which is true for more than half of
  the notes. Otherwise the model would learn to leave the field empty.

The same rules prepare the held-out notes that the models are compared with.

## Training

| | |
|---|---|
| Base model | [Qwen2.5-1.5B-Instruct](https://huggingface.co/unsloth/Qwen2.5-1.5B-Instruct), loaded in 4 bits |
| LoRA rank, alpha, dropout | 16, 16, 0, on all attention and MLP layers (18.5 million trainable parameters) |
| Learning rate | 2e-4, cosine schedule, 5 warm-up steps |
| Epochs | 4 (56 steps); the epoch with the lowest validation loss is kept |
| Batch size | 2 visits, gradients accumulated over 4 batches |
| Loss | only on the note, not on the conversation |
| Validation loss per epoch | 1.223, 1.116, 1.087, 1.084 |
| Training time | 7.9 minutes on a Tesla T4 |
| Peak VRAM | 11.7 GB |

**The files on Hugging Face come from my first run.** Colab ended my free GPU time before I could upload the recorded one.
The first run had the same data and settings with one exception: Unsloth packs several visits into one row by default. I
saw that in its log and switched it off (`packing=False`), so that a batch of 2 really means 2 visits. Without that line,
`src/train.py` repeats the first run: 51 packed rows, 52 steps, validation loss 1.088, 9.4 minutes, 9.4 GB of VRAM. The
`results/` folder on Hugging Face is outdated: it holds notes that I generated in the wrong way
described [below](#how-my-first-results-were-wrong).

I chose the 1.5B model because its licence is Apache 2.0 (the 3B version is for research only) and because it takes less
than 1 GB after quantisation, which matters on smart glasses.

## Error analysis

### Output that is not valid JSON

The base model fails in 3 of 79 notes: it splits a field into an object, or loses one of the fields. The fine-tuned model
fails in 5. Four of these notes run on until the token limit, two of them by repeating a single sentence ("He denies any
formal exercise regimen."). The fifth has one quotation mark too many. Each GGUF fails once, also with a note that does not
end.

### Five invented facts

From the notes of the fine-tuned 16-bit model, each compared with its conversation:

| Visit | In the note | In the conversation | What went wrong |
|---|---|---|---|
| D2N125, facial pain | "His medical history includes hypertension and type 2 diabetes mellitus. He takes metformin and lisinopril." | Nobody mentions these diseases or drugs. | The model describes a typical patient, not this one. After ibuprofen and Tylenol, metformin and lisinopril are the most common drugs in the training notes. |
| D2N105, heart murmur | "Amlodipine 5 mg daily, Lisinopril 20 mg daily, Simvastatin 20 mg daily, Levothyroxine 50 mcg once daily, and Meclizine 25 mg twice daily" | All five drugs come up, but only simvastatin with a dose. | Four of five doses are made up. The automatic check sees two of them: it skips numbers below 10, and 20 was said about simvastatin. |
| D2N104, arthritis | "Methotrexate 20 mg weekly." | They talk about methotrexate, but never about the dose. | A guess that sounds right. With this drug a wrong dose is dangerous. |
| D2N108, diabetic foot ulcer | "His current medications include metformin and insulin." | "i take my medication" | The patient does not say which. The model fills the gap with the usual drugs. |
| D2N148, back injury | "He rates his pain level as 7/10." | Nobody asks for a number. | A finding that does not exist, in a sentence that looks like routine. |

Which facts are invented changes from file to file: for D2N104 the GGUF of the same run writes 25 mg, and the file on Hugging
Face gives no dose. The share of notes with an invented number stays at about one in five.

Doses are the most common invention. The automatic check flags 16 notes for a number. Read next to their conversations, 11
of them have a dose that nobody said, 4 have another invented number (two pain scores, an age, the date of an operation),
and one is a false alarm (the doctor says "twelve . five" for 12.5). Half of the medication lists in the training notes
contain a dose (49 of 95), so the model has probably learned that a drug name is followed by one. The data adds to it: 16
of the 106 training notes contain a number that nobody says in the visit.

### What the scores do not show

- ROUGE-L counts shared words. A wrong dose or a wrong side of the body costs almost nothing.
- The automatic check only finds drug names, and numbers from 10 up, that appear nowhere in the conversation. It misses a
  number that was said about something else, and invented diseases like the ones above.
- Some human notes fail that check too, because they contain details that nobody says aloud in the visit.

### How my first results were wrong

At first fine-tuning seemed to repair the JSON format, from 8% to 38% valid notes. That was my way of generating them, not
the training:

| How the notes were generated | Valid JSON, base | Valid JSON, fine-tuned | ROUGE-L, base | ROUGE-L, fine-tuned |
|---|---|---|---|---|
| Unsloth in 4 bits, repetition penalty switched off | 7.6% | 38.0% | 0.130 | 0.147 |
| Unsloth in 4 bits, penalty 1.1 | 10.1% | 73.4% | 0.154 | 0.240 |
| transformers in 16 bits, penalty 1.1 (the way used above) | 96.2% | 97.5% | 0.161 | 0.320 |

The second and third row are the same adapter, from the run before the recorded one.

1. **Repetition penalty.** I had set it to 1.0. The fine-tuned model then repeated one sentence until the token limit in
   more than half of the notes. Qwen publishes the model with 1.1.
2. **4-bit weights for generation.** They are fine for QLoRA training, but in this format (bitsandbytes) the base model
   often wraps its JSON in a Markdown code fence, and the fine-tuned one still got stuck in 20 notes. The Q4_K_M file in
   llama.cpp does not have this problem.

## Serving

`bash src/serve.sh` starts llama.cpp with the 4-bit model and sends the shortest held-out visit. The request, shortened
here ([complete version](results/serving_example.json)):

```
POST http://127.0.0.1:8099/v1/chat/completions
{"messages": [
   {"role": "system", "content": "You are a clinical scribe. Read the doctor-patient conversation and write ..."},
   {"role": "user", "content": "[doctor] hello , mrs . martinez . good to see you today . ...
      [doctor] okay . and , um , did , uh , do you have any numbness in your hand at all ? or any pain when you move your wrist ?
      [patient] a little bit when i move my wrist . um , no numbness in my hand . ..."}],
 "temperature": 0, "repeat_penalty": 1.1, "repeat_last_n": 8192, "max_tokens": 1200}
```

The answer:

```json
{
  "chief_complaint": "Right arm pain.",
  "history": "The patient is a 43-year-old female who presents today for evaluation of right arm pain. The onset of her symptoms began after she played tennis and struck the top of the net while attempting to return a backhand. She states that her arm became swollen initially, however, there has been no significant swelling since then. She notes that she experiences pain when moving her wrist, but denies any numbness in her hand. Her past medical history includes allergies and a traumatic injury to her left hand while performing lawn work. She takes Flonase.",
  "medications": "Motrin 800 mg 3 times daily.",
  "assessment": "Right distal radius strain.",
  "plan": "I explained to the patient that I do not see any signs of a fracture on her x-rays. We will treat her conservatively with ice, anti-inflammatory medication, and Motrin 800 mg 3 times daily with food. If her symptoms do not improve within the next week, I would recommend a follow-up examination."
}
```

The JSON is valid, and the injury, the treatment and the allergy medicine are right. Two things are not: nobody says that the
old injury was to her left hand, and `medications` lists the new Motrin but not the Flonase that she already takes.

This request took 2.5 seconds on the T4, where a note takes 3.7 seconds on average. On two CPU cores the file on Hugging
Face needs 46 seconds for it.

## With a week and a larger GPU

I would first add data, because 106 visits is very little: MTS-Dialog has about 1,700 more conversations with notes. I
would train a 3-4B model and choose the rank, learning rate and number of epochs on the validation set, instead of using
one setting. Every drug, dose and number in a note would be looked up in the conversation, and what is not there would be
removed or shown to the doctor. A clinician would mark invented and missing facts in a sample of notes, and that would be
the main score. For the glasses, I would also measure memory and speed on a phone-class chip and compare smaller
quantisations.

## Tools

- **Claude (Anthropic)** was my AI coding assistant for all parts: the code and tests, running the notebook on Colab,
  comparing notes with conversations, and the text of this README.
- [Unsloth's Colab notebooks](https://github.com/unslothai/notebooks) for the pinned versions and the training setup,
  and the [llama.cpp](https://github.com/ggml-org/llama.cpp) documentation.

## Time spent

About 6 hours of work, including the training runs on Colab. On top of that, a CPU needed 1.5 hours to write the notes for
the file on Hugging Face.
