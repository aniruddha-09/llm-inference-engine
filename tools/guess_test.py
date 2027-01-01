"""Asks a running server for texts that repeat something and for texts that do not, one after another:
python3 tools/guess_test.py --url http://127.0.0.1:8080/v1"""
import argparse, http.client, json, os, time
from urllib.parse import urlparse

a = argparse.ArgumentParser()
a.add_argument("--url", default="http://127.0.0.1:8080/v1")
url = urlparse(a.parse_args().url)
CODE = '''def area(shape, width, height):
    if shape == "square":
        return width * width
    if shape == "rectangle":
        return width * height
    if shape == "triangle":
        return width * height / 2
    raise ValueError("unknown shape")'''
TEXT = "Mumbai is the capital city of Maharashtra. It lies on the west coast of India, on the Arabian Sea. Mumbai has a deep natural harbour, and it is the financial capital of India."
QUESTIONS = {
    "Change code": "Repeat this Python code exactly, but rename width to w:\n" + CODE,
    "Quote a text": "Repeat this text word for word: " + TEXT,
    "Write a story": "Write a story about a train in the rain.",
    "Explain": "Explain how photosynthesis works.",
}
texts = {}
for name, question in QUESTIONS.items():
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    body = {"messages": [{"role": "user", "content": question}], "max_tokens": 120, "temperature": 0}
    start = time.perf_counter()
    c.request("POST", url.path + "/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('ENGINE_API_KEY', 'none')}"})
    d = json.loads(c.getresponse().read())
    n, texts[name] = d["usage"]["completion_tokens"], d["choices"][0]["message"]["content"]
    print(f"| {name} | {n} | {n / (time.perf_counter() - start):.1f} |")
if os.environ.get("TEXTS"): json.dump(texts, open(os.environ["TEXTS"], "w"), sort_keys=True)
