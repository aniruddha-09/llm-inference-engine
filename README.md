# LLM inference engine

Runs [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), written from scratch in C++20. The engine uses no PyTorch, no llama.cpp and no other library: the model file reader, the tokenizer and every step of the model are in `src/`.

The goal is a server that answers many users at once on one small GPU. It is built in stages, and each stage is checked against the one before it.

| Stage | What | State |
|---|---|---|
| 1 | Weights, tokenizer and a correct forward pass | Done |
| 2 | KV cache, so that old tokens are not computed again | Next |
| 3 | SIMD, threads, 8-bit and 4-bit weights | |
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
| Generated text | the same, over 12 tokens |

## How fast is it?

Slow, and on purpose: 0.74 tokens per second on one core of a 2.1 GHz Xeon, for a 30-token answer. This version works through the whole text again for every new token, on one thread. It is the plain version that faster ones have to agree with.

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
