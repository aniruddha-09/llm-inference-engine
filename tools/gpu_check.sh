#!/usr/bin/env bash
# Builds for the graphics card, tests and measures everything, and writes gpu-report.txt.
# Needs: git, curl, cmake, ninja, g++ and python3 with venv. It gets the CUDA compiler and the model itself.
# DEVICE= runs the same on the processor, to try this script without a card.
set -uo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE---gpu} MODEL=${MODEL:-models/qwen3-0.6b} BUILD=${BUILD:-build-gpu} PORT=${PORT:-8095}
REPORT=gpu-report.txt
TMP=$(mktemp -d)
SERVER=
stop() { [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null; SERVER=; }
trap 'stop; rm -rf "$TMP"' EXIT
fail() { echo "STOPPED: $*" | tee -a "$REPORT"; exit 1; }
say() { echo; echo "== $*"; }

: > "$REPORT"
for tool in curl cmake ninja g++ python3; do command -v $tool > /dev/null || fail "$tool is missing"; done
if [ -n "$DEVICE" ]; then
  nvidia-smi > /dev/null 2>&1 || fail "nvidia-smi does not work here, so Linux does not see the graphics card"
  echo "Getting the CUDA compiler"
  [ -x .venv/bin/pip ] || python3 -m venv .venv || fail "python3-venv is missing"
  .venv/bin/pip -q install "nvidia-cuda-nvcc==13.5.*" "nvidia-cuda-runtime==13.5.*" || fail "the CUDA compiler could not be installed"
  export CUDACXX=$(echo "$PWD"/.venv/lib/python3*/site-packages/nvidia/cu13/bin/nvcc)
  ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
  cmake -S . -B "$BUILD" -G Ninja -DENGINE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" > "$TMP/build" 2>&1 || { tail -20 "$TMP/build" | tee -a "$REPORT"; fail "cmake"; }
  echo "Building"
  cmake --build "$BUILD" > "$TMP/build" 2>&1 || { grep -m5 -A5 error "$TMP/build" | tee -a "$REPORT"; fail "the build"; }
fi
mkdir -p "$MODEL"
for f in config.json generation_config.json tokenizer.json model.safetensors; do
  [ -f "$MODEL/$f" ] || { echo "Downloading $f"; curl -fL --progress-bar -C - -o "$MODEL/$f.part" "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f" && mv "$MODEL/$f.part" "$MODEL/$f" || fail "the download of $f"; }
done

run() { "$BUILD/llm-engine" "$@"; }
ask="Explain in simple words how a steam engine works."
serve() { stop; "$BUILD/llm-engine" serve --model "$MODEL" --name q --port $PORT "$@" 2> "$TMP/server" & SERVER=$!
  for _ in $(seq 200); do curl -s localhost:$PORT/health > /dev/null && return; kill -0 $SERVER 2>/dev/null || break; sleep .2; done
  echo "the server did not start:"; cat "$TMP/server"; SERVER=; return 1; }

{
  trap stop EXIT
  say "Machine"
  [ -n "$DEVICE" ] && nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit --format=csv,noheader
  grep -m1 "model name" /proc/cpuinfo; nproc; free -m | sed -n 2p; git rev-parse --short HEAD

  say "Tests"
  "$BUILD/engine_tests" | grep -v "^ok"

  say "Scores of the processor and the graphics card, f32"
  ids=785,6722,315,6028,374,21047,13,3555,374,279,6722,315,9625,30
  run logits --model "$MODEL" --weights f32 --ids $ids --out "$TMP/cpu" && run logits --model "$MODEL" --weights f32 --ids $ids --out "$TMP/gpu" $DEVICE &&
    python3 -c "
import array, sys
a, b = (array.array('f', open(p, 'rb').read()) for p in sys.argv[1:])
v, best = len(a) // 14, lambda x, t: max(range(t * v, t * v + v), key=x.__getitem__)
print('biggest difference %.6f, same best token %d of 14' % (max(abs(x - y) for x, y in zip(a, b)), sum(best(a, t) == best(b, t) for t in range(14))))" "$TMP/cpu" "$TMP/gpu"

  say "How well it predicts a text (first 1500 tokens of the README)"
  for w in f32 q8 q4; do echo "$w: $(run score --model "$MODEL" --file README.md --tokens 1500 --weights $w $DEVICE 2>&1)"; done

  say "One answer"
  for w in f32 q8 q4; do echo "-- $w"; run generate --model "$MODEL" --prompt "$ask" --max-tokens 200 --weights $w $DEVICE 2>&1 > "$TMP/text"; done
  echo "-- processor, q8"; run generate --model "$MODEL" --prompt "$ask" --max-tokens 64 2>&1 > "$TMP/text"

  say "Where the time goes, q8"
  ENGINE_GPU_TIMES=1 run generate --model "$MODEL" --prompt "$ask" --max-tokens 100 $DEVICE 2>&1 > "$TMP/text"

  say "Guesses: question, tokens, tokens per second"
  for g in 0 8; do serve $DEVICE --guesses $g && { echo "-- $g"; TEXTS="$TMP/g$g" python3 tools/guess_test.py --url http://127.0.0.1:$PORT/v1; curl -s localhost:$PORT/stats; echo; }; done
  cmp "$TMP/g0" "$TMP/g8" && echo "the answers are the same"

  say "Many people: clients, tokens per second, first word median and longest, gap median and longest 1%"
  serve $DEVICE --together 16 && {
    for n in 1 8 16; do TEXTS="$TMP/c$n" python3 tools/load_test.py --url http://127.0.0.1:$PORT/v1 --clients $n --requests 16 --max-tokens 128; done
    cmp "$TMP/c1" "$TMP/c16" && echo "the answers are the same"
    echo "-- with the same 640 tokens of instructions"
    python3 tools/load_test.py --url http://127.0.0.1:$PORT/v1 --clients 8 --shared 600 --max-tokens 64
    [ -n "$DEVICE" ] && nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,temperature.gpu --format=csv,noheader
    curl -s localhost:$PORT/stats; echo; }
  stop
  say "Done"
} 2>&1 | tee -a "$REPORT"
