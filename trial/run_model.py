"""Ask one model for the texts and print them as JSON lines. Trial only, not merged."""
import json
import pathlib
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from writers import EXAMPLE, EXAMPLE_TEXT, RULES, sheet  # noqa: E402

name, sets = sys.argv[1], sys.argv[2].split(",")
rows = json.loads((pathlib.Path(__file__).parent / "facts.json").read_text("utf-8"))
for number, row in enumerate(rows):
    if row["set"] not in sets:
        continue
    body = {
        "messages": [
            {"role": "system", "content": RULES},
            {"role": "user", "content": sheet(EXAMPLE)},
            {"role": "assistant", "content": EXAMPLE_TEXT},
            {"role": "user", "content": sheet(row["facts"])},
        ],
        "temperature": 0, "seed": 1, "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=300) as answer:
        reply = json.load(answer)
    choice = reply["choices"][0]
    print("TEXT " + json.dumps({
        "writer": name, "n": number, "seconds": round(time.time() - started, 2),
        "stop": choice["finish_reason"], "text": choice["message"]["content"],
        "thought": len(choice["message"].get("reasoning_content") or ""),
        "tokens": reply.get("usage", {}).get("completion_tokens"),
    }), flush=True)
