"""Send one held-out conversation to a running llama.cpp server and save the request and the response.

    llama-server -m outputs/clinical-notes-q4_k_m.gguf -c 8192 --port 8080
    python src/ask_server.py
"""
import json
import time
import urllib.request
from pathlib import Path

from schema import build_messages, parse_strict

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8080"


def wait_until_ready(seconds=120):
    for _ in range(seconds):
        try:
            with urllib.request.urlopen(URL + "/health"):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("the server did not start")


def main():
    with open(ROOT / "data" / "test.jsonl") as f:
        visit = min(map(json.loads, f), key=lambda r: len(r["dialogue"]))  # the shortest one is easy to read
    request = {"messages": build_messages(visit["dialogue"]), "temperature": 0, "max_tokens": 1200}

    wait_until_ready()
    start = time.time()
    http_request = urllib.request.Request(
        URL + "/v1/chat/completions", json.dumps(request).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(http_request) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]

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


if __name__ == "__main__":
    main()
