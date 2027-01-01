"""Checks the engine against Hugging Face transformers with a real model:
python3 tools/compare.py --model models/qwen3-0.6b --engine build/llm-engine"""
import argparse, json, random, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = ["The capital of India is", "def fibonacci(n):\n    \"\"\"Return the n-th number.\"\"\"\n", "\u092e\u0941\u0902\u092c\u0908 \u092e\u0939\u093e\u0930\u093e\u0937\u094d\u091f\u094d\u0930 \u0915\u0940", "<|im_start|>user\nWhat is 17 * 6?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"]
SCRIPTS = [(32, 127), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x5FF), (0x900, 0xDFF), (0x1100, 0x11FF), (0x1E00, 0x206F), (0x3040, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00), (0x1F300, 0x1F6FF)]


def random_texts(count):
    r = random.Random(7)
    pieces = [" ", "  ", "\n", "\r\n", "\t", "'s", "'LL", "the", "ing", "123", "...", "<|im_end|>", "</think>"]
    def one():
        low, high = r.choice(SCRIPTS)
        return "".join(r.choice(pieces) if r.random() < 0.3 else chr(r.randint(low, high)) for _ in range(r.randint(1, 60)))
    return [one() for _ in range(count)]


a = argparse.ArgumentParser()
a.add_argument("--model", required=True)
a.add_argument("--engine", default="build/llm-engine")
a.add_argument("--texts", type=int, default=20000)
a.add_argument("--new-tokens", type=int, default=64)
a.add_argument("--tolerance", type=float, default=2e-3)
a = a.parse_args()
run = lambda *args, **more: subprocess.run([a.engine, args[0], "--model", a.model, *([] if args[0] == "tokenize" else ["--weights", "f32"]), *args[1:]], check=True, capture_output=True, **more).stdout
failed = False

tokenizer = AutoTokenizer.from_pretrained(a.model)
texts = PROMPTS + [Path(__file__).read_text()] + random_texts(a.texts)
lines = run("tokenize", input=json.dumps(texts).encode()).decode().split("\n")[:-1]
wrong = [t for t, line in zip(texts, lines, strict=True) if [int(x) for x in line.split()] != tokenizer(t, add_special_tokens=False).input_ids]
print(f"tokenizer: {len(texts) - len(wrong)} of {len(texts)} texts are the same")
for t in wrong[:5]: print("   ", ascii(t))
failed |= bool(wrong)

chats = [
    [{"role": "user", "content": "Hi"}],
    [{"role": "system", "content": "Be short.\n"}, {"role": "user", "content": "\n  Hello \n"}, {"role": "assistant", "content": "<think>\nhm\n</think>\n\nHi!"}, {"role": "user", "content": "\u0928\u092e\u0938\u094d\u0924\u0947\n\n"}],
    [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}, {"role": "assistant", "content": "\n\nthree"}, {"role": "system", "content": "four"}, {"role": "user", "content": ""}],
]
for thinking in (False, True):
    lines = run("tokenize", "--chat", *(["--think"] if thinking else []), input=json.dumps(chats).encode()).decode().split("\n")[:-1]
    for chat, line in zip(chats, lines, strict=True):
        want = tokenizer(tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=thinking), add_special_tokens=False).input_ids
        same = [int(x) for x in line.split()] == want
        print(f"chat of {len(chat)}, {'with' if thinking else 'without'} thinking: {'the same' if same else 'DIFFERENT'}")
        failed |= not same

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
for prompt in PROMPTS:
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    with tempfile.NamedTemporaryFile() as f:
        run("logits", "--ids", ",".join(map(str, ids[0].tolist())), "--out", f.name)
        got = np.fromfile(f.name, np.float32).reshape(ids.shape[1], -1)
    with torch.no_grad(): want = model(ids).logits[0].numpy()
    off, same = np.abs(got - want).max(), (got.argmax(-1) == want.argmax(-1)).all()
    print(f"scores: largest difference {off:.6f} (scores reach {np.abs(want).max():.1f}), best token {'the same everywhere' if same else 'DIFFERENT'}: {prompt[:30]!r}")
    failed |= not (off < a.tolerance and same)

for prompt in PROMPTS:
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    want = tokenizer.decode(model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.new_tokens, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True)
    got = run("generate", "--raw", "--prompt", prompt, "--max-tokens", str(a.new_tokens)).decode()[:-1]
    print(f"text: {'the same' if got == want else 'DIFFERENT'}: {got[:60]!r}" + ("" if got == want else f"\n    got {got!r}\n    instead of {want!r}"))
    failed |= got != want
sys.exit(failed)
