# LLM inference engine

Runs [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), written from scratch in C++20. The engine uses no PyTorch, no llama.cpp and no other library: the model file reader, the tokenizer, the HTTP server and every step of the model are in `src/`.

The goal is a server that answers many users at once on one small GPU. It is built in stages, and each stage is checked against the one before it.

| Stage | What | State |
|---|---|---|
| 1 | Weights, tokenizer and a correct forward pass | Done |
| 2 | KV cache, so that old tokens are not computed again | Done |
| 3 | SIMD, threads, 8-bit and 4-bit weights | Done |
| 4 | Streaming server with an OpenAI-style API | Done |
| 5 | Continuous batching | Done |
| 6 | Paged cache memory, shared prompts, eviction | Done |
| 7 | CUDA and speculative decoding | Written and tested without a card. Measuring on an RTX 3050 comes next |
| 8 | Load tests against llama.cpp and vLLM | |

## Is it correct?

Checked against Hugging Face transformers with the real model, both in 32-bit floats (`tools/compare.py`):

| | Result |
|---|---|
| Tokenizer | the same ids for 5,005 of 5,005 texts, most of them random Unicode from many scripts |
| Scores | largest difference 0.0001, where scores reach 36. The best token is the same at every position |
| Generated text | the same for 4 prompts (English, code, Hindi and chat), up to 64 tokens each |

The tests also cut one text into pieces in different ways. With the cache, the scores are the same to the last bit.

## How fast is it?

On 4 cores of a 2.1 GHz Xeon, for a 150-token answer:

| Weights | Memory for weights | Tokens per second | Reading a 512-token prompt |
|---|---|---|---|
| f32 | 2,384 MB | 17.7 | 5.6 s |
| q8 (default) | 671 MB | 38.3 | 2.8 s |
| q4 | 451 MB | 49.3 | 3.5 s |

How it got here, for a 30-token answer: 0.69 tokens per second when the whole text was read again for every token, 4.45 with the cache, and 38.1 with 4 threads, SIMD and 8-bit weights.

## What do smaller weights cost?

Measured on the first 8,192 tokens of WikiText-2, in windows of 512 (`tools/quality.py`). Perplexity says how surprised the model is by real text, and lower is better. In f32 the loss of one window is the same as with transformers, to four digits.

| Weights | Perplexity | Same best token as f32 |
|---|---|---|
| f32 | 32.72 | 100% |
| q8 | 32.61 | 96.6% |
| q4 | 36.26 | 77.1% |

8 bits cost nothing that can be measured here. The small difference in its favour is noise. 4 bits are faster but clearly worse, because a model this small has little to spare. That is why q8 is the default.

## Run it

It needs Linux (or WSL2 on Windows), CMake 3.22 or newer and a C++20 compiler. The model is a 1.5 GB download.

```bash
cmake -S . -B build && cmake --build build -j
```

```bash
mkdir -p models/qwen3-0.6b && cd models/qwen3-0.6b && for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do curl -fLO https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f; done; cd ../..
```

```bash
build/llm-engine generate --model models/qwen3-0.6b --prompt "What is the capital of India?"
```

## The server

```bash
build/llm-engine serve --model models/qwen3-0.6b
```

Programs that use the OpenAI API can use this instead. Only the address changes:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
for part in client.chat.completions.create(model="qwen3-0.6b", messages=[{"role": "user", "content": "Hi"}], stream=True):
    print(part.choices[0].delta.content or "", end="", flush=True)
```

- **Paths:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/stats` and `/health`.
- **Settings:** `stream`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop` and `stream_options`. To let the model think first, send `"chat_template_kwargs": {"enable_thinking": true}`. What the engine cannot do, such as tools or `n` above 1, is refused with a reason and not ignored.
- **Cancel:** when a client hangs up, its answer stops and the next one starts.
- **Limits:** it listens on your own computer only, unless you set `--host`. Before you do that, set a key in the variable `ENGINE_API_KEY`. There is no HTTPS, so put a proxy in front of it on the internet. Headers, bodies, connections, waiting requests and the time for a request are all limited.
- **Safety:** text in a message can never act as a special token, so nobody can end their own message and write one for the system.

### Many people at once

The engine works in steps. In each one, everybody who is being answered gets one token, and new requests read a piece of their prompt beside them. Somebody new joins at the next step and nobody waits for a whole answer of somebody else. Up to 8 requests run together (`--together`), and the rest wait in line.

Measured with `tools/load_test.py` on 4 cores in q8, where every client asks for 64 tokens at the same moment:

| Clients | Tokens per second, all together | First word, median | Time between words, median | Time between words, 99% are below |
|---|---|---|---|---|
| 1 | 34.5 | 0.13 s | 27 ms | 35 ms |
| 2 | 48.3 | 0.29 s | 38 ms | 44 ms |
| 4 | 72.5 | 0.38 s | 48 ms | 170 ms |
| 8 | 99.0 | 1.05 s | 65 ms | 139 ms |
| 8, one after another (`--together 1`) | 35.1 | 7.45 s | 27 ms | 33 ms |

It is faster together because the weights come from memory once for all. Each person gets their words more slowly, but still about 15 tokens a second.

The harder case is a prompt of 1,384 tokens that arrives while others are there:

| | One after another | Together |
|---|---|---|
| First word of a short question that comes just after it | 11.96 s | 0.23 s |
| Longest pause for somebody in the middle of an answer | 37 ms | 376 ms |

**An answer never depends on who else is there.** The scores are the same to the last bit, and the tests check that with 40 requests that come, go and are cancelled in the middle.

### Memory

What the model remembers of a text costs 0.23 MB for each token. It is kept in blocks of 16 tokens, and a request only gets a block when it needs one. All blocks together take 1 GB at most (`--cache-mb`), however many people are there.

**Texts that begin the same share their blocks.** That is the case for everybody who uses the same instructions, and for each new question in a chat. Blocks nobody uses stay, in case the text comes back, and the one that was used longest ago makes room first. Eight clients at the same moment, each with the same 640 tokens of instructions and a question of their own:

| | First word, median | Tokens per second |
|---|---|---|
| Without sharing (`--no-sharing`) | 29.7 s | 6.9 |
| With sharing, nobody was there before | 4.6 s | 35.1 |
| With sharing, when the instructions are known | 1.0 s | 63.2 |

**When memory runs out, the newest request steps back** and the others go on. Later it reads its text again and continues where it was. Here eight clients need about 1,150 tokens of memory in the end:

| Memory | Tokens per second | Times a request stepped back |
|---|---|---|
| Enough | 104.1 | 0 |
| For 592 tokens | 69.3 | 4 |

All answers were the same in every one of these runs. `/stats` shows the blocks, the tokens that were saved, and how often a request stepped back.

Somebody who can measure time exactly could find out whether others have sent a certain text before, because then the answer starts sooner. If people who use the server should not know that about each other, turn it off with `--no-sharing`.

### Guessing ahead

Texts often repeat themselves: names, code, or a text that is being quoted. The engine looks for the last few tokens further up, and guesses that what came after them will come again. The model then checks up to 8 guesses in one step (`--guesses`), which takes less time than one step for each. Only what it would have written anyway is kept, so the answer stays the same.

| One answer at a time, on the 4 cores from above | Tokens per second without | With |
|---|---|---|
| Quote a text | 30.5 | 50.1 |
| Repeat code with a small change | 32.0 | 40.8 |
| Explain something | 38.0 | 39.2 |
| Write a story | 38.0 | 35.9 |

It pays where something repeats. Where nothing does, a wrong guess now and then costs a little. After wrong guesses it guesses less, and then pauses.

## On a graphics card

`--gpu` runs the whole model on an NVIDIA card. `tools/gpu_check.sh` gets the CUDA compiler and the model, builds, tests, measures, and writes `gpu-report.txt`. It needs Linux, or Ubuntu in WSL2 on Windows.

What the card computes is in `src/gpu_kernels.h`, in a form that plain C++ can run too. So the tests have a slow copy of a card, which runs the same code one thread after another, forwards and backwards. With the real model in f32, its scores are at most 0.00005 away from those of the processor, which are checked against transformers. It cannot show how fast a card is, or find mistakes that only a real one makes. For that, the same tests run on the card if there is one.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

They need no download. Two tiny models with random weights are in `tests/data`, together with what transformers computes for them. GitHub runs them with gcc and clang, with and without AVX2, and with checkers for memory and thread errors. To compare the real model:

```bash
pip install -r tools/requirements.txt && python3 tools/compare.py --model models/qwen3-0.6b
```

To check a running server with OpenAI's own client, and to measure it with many clients:

```bash
python3 tools/check_server.py && python3 tools/load_test.py --clients 8
```

## How it works

1. `tokenizer.cpp` cuts the text into words and joins bytes into tokens, always the pair that was learned first.
2. `safetensors.cpp` maps the model file into memory and checks every offset before it is used.
3. `cpu_model.cpp`, or `gpu_model.h` on a graphics card, looks up a vector for each token and sends it through 28 layers. In each one, attention lets tokens look at the ones before them, and a feed-forward part works on each token alone.
4. The last vector is compared with every token in the vocabulary. The best one is the next token, and it starts again.
5. `cache.cpp` keeps the keys and values that attention made for every token, so only the new token goes through the layers. It hands them out in blocks that texts can share.
6. `matrix.cpp` packs weights into blocks of 32 numbers that share one scale. `kernels.cpp` multiplies them with AVX2 or VNNI instructions, or in plain C++ where there are none.
7. `thread_pool.cpp` splits each matrix over all cores. The result is the same to the last bit, whatever the number of threads.
8. `http.cpp` has one thread for each connection, and `api.cpp` turns JSON into tokens and back. `scheduler.cpp` owns the one thread that uses the model, and decides in every step who reads and who writes. Tokens wait in a queue for each request, so a slow client never holds up the model. It also guesses ahead.
9. `gpu_weights.cpp` puts the weights into the order a graphics card reads best, and `cuda.cu` starts the kernels there.
