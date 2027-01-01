# LLM inference engine

Runs [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), written from scratch in C++20. The engine uses no PyTorch, no llama.cpp and no other library: the model file reader, the tokenizer and every step of the model are in `src/`.

The goal is a server that answers many users at once on one small GPU. It is built in stages, and each stage is checked against the one before it.

| Stage | What | State |
|---|---|---|
| 1 | Weights, tokenizer and a correct forward pass | Done |
| 2 | KV cache, so that old tokens are not computed again | Done |
| 3 | SIMD, threads, 8-bit and 4-bit weights | Next |
| 4 | Streaming server with an OpenAI-style API | |
| 5 | Continuous batching | |
| 6 | Paged cache memory, shared prompts, eviction | |
| 7 | CUDA and speculative decoding | |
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

On one core of a 2.1 GHz Xeon, in 32-bit floats:

| | Tokens per second |
|---|---|
| Whole text again for every token (`--no-cache`), 30-token answer | 0.69 |
| With the cache, 30-token answer | 4.45 |
| With the cache, 195-token answer | 4.29 |

Both ways write the same answer. Without the cache every token takes longer than the one before, with it the time hardly grows. The cache costs 0.23 MB for each token of text. Threads and smaller weights come in stage 3.

## Run it

It needs Linux (or WSL2 on Windows), CMake 3.22 or newer and a C++20 compiler. The model is a 1.5 GB download and takes about 2.5 GB of memory.

```bash
cmake -S . -B build && cmake --build build -j
```

```bash
mkdir -p models/qwen3-0.6b && cd models/qwen3-0.6b && for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do curl -fLO https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f; done; cd ../..
```

```bash
build/llm-engine generate --model models/qwen3-0.6b --prompt "What is the capital of India?"
```

## Tests

```bash
ctest --test-dir build --output-on-failure
```

They need no download. Two tiny models with random weights are in `tests/data`, together with what transformers computes for them. To compare the real model:

```bash
pip install -r tools/requirements.txt && python3 tools/compare.py --model models/qwen3-0.6b
```

## How it works

1. `tokenizer.cpp` cuts the text into words and joins bytes into tokens, always the pair that was learned first.
2. `safetensors.cpp` maps the model file into memory and checks every offset before it is used.
3. `model.cpp` looks up a vector for each token and sends it through 28 layers. In each one, attention lets tokens look at the ones before them, and a feed-forward part works on each token alone.
4. The last vector is compared with every token in the vocabulary. The best one is the next token, and it starts again.
5. `cache.cpp` keeps the keys and values that attention made for every token, so only the new token goes through the layers.
