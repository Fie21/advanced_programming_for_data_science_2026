"""Ask the running server a question (standard library only): python scripts/ask.py "..." """
import json
import sys
import urllib.request

question = " ".join(sys.argv[1:]) or "What are your opening hours?"
request = urllib.request.Request(
    "http://localhost:8080/v1/chat/completions",
    data=json.dumps({"messages": [{"role": "user", "content": question}], "max_tokens": 200}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=120) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
