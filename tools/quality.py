"""Shows what the smaller weights cost: how well each format predicts a text, and how often it picks the same next token.
python3 tools/quality.py --model models/qwen3-0.6b --text wiki.test.raw"""
import argparse, subprocess, tempfile
from pathlib import Path

a = argparse.ArgumentParser()
a.add_argument("--model", required=True)
a.add_argument("--text", required=True)
a.add_argument("--engine", default="build/llm-engine")
a.add_argument("--tokens", type=int, default=8192)
a = a.parse_args()
full = None
print("| Weights | Perplexity | Same best token as f32 |\n|---|---|---|")
for name in ("f32", "q8", "q4"):
    with tempfile.TemporaryDirectory() as d:
        line = subprocess.run([a.engine, "score", "--model", a.model, "--weights", name, "--file", a.text, "--tokens", str(a.tokens), "--out", f"{d}/out"], check=True, capture_output=True, text=True).stdout
        best = [x.split()[1] for x in Path(f"{d}/out").read_text().splitlines()]
    full = full or best
    same = sum(x == y for x, y in zip(full, best, strict=True)) / len(best)
    print(f"| {name} | {line.split()[-1]} | {100 * same:.1f}% |", flush=True)
