"""Uses a running server through OpenAI's own client:
python3 tools/check_server.py --url http://127.0.0.1:8080/v1"""
import argparse, os, threading, time

import openai

a = argparse.ArgumentParser()
a.add_argument("--url", default="http://127.0.0.1:8080/v1")
a = a.parse_args()
client = openai.OpenAI(base_url=a.url, api_key=os.environ.get("ENGINE_API_KEY", "none"), max_retries=0)
model = client.models.list().data[0].id
ask = lambda text, **more: client.chat.completions.create(model=model, messages=[{"role": "user", "content": text}], **more)

whole = ask("What is the capital of India?", temperature=0)
print("whole: ", whole.choices[0].message.content, whole.usage)
assert "Delhi" in whole.choices[0].message.content and whole.choices[0].finish_reason == "stop"

start, times, text = time.perf_counter(), [], ""
for c in ask("Count from 1 to 10.", temperature=0, stream=True, stream_options={"include_usage": True}):
    if c.choices and c.choices[0].delta.content: text += c.choices[0].delta.content; times.append(time.perf_counter() - start)
    usage = c.usage or None
print(f"stream: {text!r}, first text after {times[0]:.2f} s, last after {times[-1]:.2f} s, in {len(times)} pieces")
assert len(times) > 5 and times[-1] > 1.5 * times[0] and usage.completion_tokens > 5
assert text == ask("Count from 1 to 10.", temperature=0).choices[0].message.content

cut = ask("Count from 1 to 10.", temperature=0, stop=["5"]).choices[0]
print("stop:  ", repr(cut.message.content))
assert "4" in cut.message.content and "5" not in cut.message.content and cut.finish_reason == "stop"
assert ask("Tell me a story.", max_tokens=5).choices[0].finish_reason == "length"
same = [ask("Invent a name for a cat.", seed=s, temperature=1, max_tokens=20).choices[0].message.content for s in (1, 1)]
assert same[0] == same[1]

s = ask("Write a very long story.", stream=True)
next(iter(s))
s.close()
start = time.perf_counter()
ask("Hi", max_tokens=1)
print(f"cancel: the next request was done {time.perf_counter() - start:.2f} s after a long one was cancelled")
assert time.perf_counter() - start < 2

for wrong, kind in (({"n": 2}, openai.BadRequestError), ({"temperature": 9}, openai.BadRequestError)):
    try: ask("Hi", **wrong); raise SystemExit(f"{wrong} was accepted")
    except kind as e: print("refused:", e.body["message"])
done = []
for t in (threads := [threading.Thread(target=lambda: done.append(ask("Say hi.", max_tokens=8))) for _ in range(6)]): t.start()
for t in threads: t.join()
assert len(done) == 6
print("All good")
