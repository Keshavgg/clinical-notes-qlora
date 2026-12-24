"""Send held-out conversations to a running llama.cpp server.

    llama-server -m outputs/clinical-notes-q4_k_m.gguf -c 8192 --port 8099
    python src/ask_server.py        # the shortest one; saves the request and the response
    python src/ask_server.py all    # all of them; saves the notes for evaluate.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

from schema import build_messages, parse_strict

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8099"


def wait_until_ready(seconds=120):
    for _ in range(seconds):
        try:
            with urllib.request.urlopen(URL + "/health"):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("the server did not start")


def build_request(visit):
    return {
        "messages": build_messages(visit["dialogue"]),
        "max_tokens": 1200,
        # the same decoding as in generate.py: greedy, with Qwen's repetition penalty over the whole context
        "temperature": 0,
        "repeat_penalty": 1.1,
        "repeat_last_n": 8192,
    }


def ask(request):
    http_request = urllib.request.Request(
        URL + "/v1/chat/completions", json.dumps(request).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(http_request) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def save_example(visits):
    visit = min(visits, key=lambda v: len(v["dialogue"]))  # the shortest one is easy to read
    request, start = build_request(visit), time.time()
    answer = ask(request)
    result = {
        "visit": visit["id"],
        "request": request,
        "response": answer,
        "valid_json": parse_strict(answer) is not None,
        "seconds": round(time.time() - start, 1),
    }
    (ROOT / "results" / "serving_example.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("REQUEST\n" + visit["dialogue"] + "\n\nRESPONSE\n" + answer)
    print(f"\nvalid JSON: {result['valid_json']}, {result['seconds']} s")


def save_all(visits):
    start = time.time()
    with open(ROOT / "results" / "gguf_outputs.jsonl", "w") as f:
        for number, visit in enumerate(sorted(visits, key=lambda v: v["id"]), 1):
            f.write(json.dumps({"id": visit["id"], "output": ask(build_request(visit))}, ensure_ascii=False) + "\n")
            if number % 10 == 0 or number == len(visits):
                print(f"gguf: {number}/{len(visits)} notes, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    with open(ROOT / "data" / "test.jsonl") as f:
        held_out = [json.loads(line) for line in f]
    wait_until_ready()
    if "all" in sys.argv:
        save_all(held_out)
    else:
        save_example(held_out)
