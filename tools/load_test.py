"""Sends many requests at once to a running server and measures what each client sees:
python3 tools/load_test.py --url http://127.0.0.1:8080/v1 --clients 8"""
import argparse, http.client, json, os, threading, time
from urllib.parse import urlparse

a = argparse.ArgumentParser()
a.add_argument("--url", default="http://127.0.0.1:8080/v1")
a.add_argument("--clients", type=int, default=8)
a.add_argument("--requests", type=int, default=0, help="in all, default: one for each client")
a.add_argument("--max-tokens", type=int, default=64)
a.add_argument("--shared", type=int, default=0, help="begin every request with the same instructions of about this many tokens")
a = a.parse_args()
url, total = urlparse(a.url), a.requests or a.clients
TOPICS = ["trains", "the sea", "cricket", "rain", "tea", "old forts", "kites", "the moon", "bread", "elephants", "maps", "drums"]
RULES = "".join(f"Rule {i}: always be kind, short and clear about point {i}. " for i in range(a.shared // 17))
results, lock, todo = [], threading.Lock(), list(range(total))


def client():
    while True:
        with lock:
            if not todo: return
            i = todo.pop(0)
        body = {"messages": [*([{"role": "system", "content": RULES}] if RULES else []), {"role": "user", "content": f"Write a long story about {TOPICS[i % len(TOPICS)]}, number {i}."}], "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        c = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
        start, times = time.perf_counter(), []
        c.request("POST", url.path + "/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('ENGINE_API_KEY', 'none')}"})
        r = c.getresponse()
        if r.status != 200: raise SystemExit(f"{r.status}: {r.read().decode()}")
        text, usage = "", None
        for line in r:
            if not line.startswith(b"data: {"): continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if d["choices"] and d["choices"][0]["delta"].get("content"): text += d["choices"][0]["delta"]["content"]; times.append(time.perf_counter() - start)
        c.close()
        with lock: results.append((i, times, usage["completion_tokens"], text))


def at(values, share): return sorted(values)[min(len(values) - 1, int(share * len(values)))]


start = time.perf_counter()
for t in (threads := [threading.Thread(target=client) for _ in range(a.clients)]): t.start()
for t in threads: t.join()
took = time.perf_counter() - start
assert len(results) == total
first, gaps, tokens = [r[1][0] for r in results], [b - x for r in results for x, b in zip(r[1], r[1][1:])], sum(r[2] for r in results)
print(f"| {a.clients} | {tokens / took:.1f} | {at(first, .5):.2f} s | {max(first):.2f} s | {1000 * at(gaps, .5):.0f} ms | {1000 * at(gaps, .99):.0f} ms |")
if os.environ.get("TEXTS"): json.dump({r[0]: r[3] for r in results}, open(os.environ["TEXTS"], "w"), sort_keys=True)
