#!/usr/bin/env bash
set -euo pipefail

# FasterGemma setup script — installs all prerequisites locally inside this repo
# (zero global installs). Supports:
#   - macOS Apple Silicon (M4 Max, M5 Max, etc.): builds llama.cpp Metal + KleidiAI SME2
#   - Linux + NVIDIA CUDA (DGX Spark / GB10, etc.): builds llama.cpp CUDA + CPU
#   - Linux CPU-only: builds llama.cpp CPU

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DO_MODELS=1
DO_LLAMACPP=1
QUANTS="Q4_K_M Q8_0"

usage() {
  cat <<'EOF'
Usage: ./scripts/setup.sh [options]

Options:
  --models-only        Only download GGUF models, tokenizer, and benchmark corpus
  --no-models          Skip downloading GGUF models, tokenizer, and benchmark corpus
  --no-llamacpp        Skip cloning and building third_party/llama.cpp
  --quants "Q4_K_M"    Space-separated GGUF quantizations to download (default: "Q4_K_M Q8_0")
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-only)
      DO_MODELS=1
      DO_LLAMACPP=0
      shift
      ;;
    --no-models)
      DO_MODELS=0
      shift
      ;;
    --no-llamacpp)
      DO_LLAMACPP=0
      shift
      ;;
    --quants)
      QUANTS="${2:?--quants requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
echo "==> FasterGemma setup (OS=$OS, ARCH=$ARCH, ROOT=$ROOT_DIR)"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '$1'. $2" >&2
    exit 1
  fi
}

require_cmd git "Install git via your package manager (e.g. xcode-select --install or apt install git)."
require_cmd uv "Install uv from https://docs.astral.sh/uv/getting-started/installation/"

if [[ "$OS" == "Darwin" ]]; then
  require_cmd clang++ "Install macOS Command Line Tools with: xcode-select --install"
  NPROC="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
else
  if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
    echo "ERROR: Missing C++ compiler (g++ or clang++)." >&2
    exit 1
  fi
  NPROC="$(nproc 2>/dev/null || echo 8)"
fi

echo "==> Step 1/4: Installing local Python environment & build tools via uv sync"
mkdir -p models/tokenizer third_party benchmarks
uv sync

CMAKE_BIN="$ROOT_DIR/.venv/bin/cmake"
NINJA_BIN="$ROOT_DIR/.venv/bin/ninja"
if [[ ! -x "$CMAKE_BIN" || ! -x "$NINJA_BIN" ]]; then
  echo "ERROR: Expected local cmake/ninja in .venv/bin after uv sync." >&2
  exit 1
fi
echo "    cmake: $("$CMAKE_BIN" --version | head -n1)"
echo "    ninja: $("$NINJA_BIN" --version)"

if [[ "$DO_MODELS" -eq 1 ]]; then
  echo "==> Step 2/4: Downloading Gemma 3 4B-IT GGUFs ($QUANTS), tokenizer, and Sherlock corpus"
  QUANTS_ENV="$QUANTS" uv run python - <<'PY'
import hashlib
import os
import requests
from huggingface_hub import hf_hub_download

quants = os.environ["QUANTS_ENV"].split()
for q in quants:
    fname = f"gemma-3-4b-it-{q}.gguf"
    print(f"Downloading ggml-org/gemma-3-4b-it-GGUF/{fname} ...")
    p = hf_hub_download("ggml-org/gemma-3-4b-it-GGUF", fname, local_dir="models")
    print(f"  -> {p}")

for fname in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"]:
    p = hf_hub_download("unsloth/gemma-3-4b-it", fname, local_dir="models/tokenizer")
    print(f"  -> {p}")

url = "https://www.gutenberg.org/files/1661/1661-0.txt"
r = requests.get(url, timeout=30)
r.raise_for_status()
text = r.text
start_idx = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
if start_idx != -1:
    text = text[start_idx:]
with open("benchmarks/sherlock.txt", "w", encoding="utf-8") as f:
    f.write(text)
cache_dir = os.path.expanduser("~/.cache/llama-benchy")
os.makedirs(cache_dir, exist_ok=True)
cache_file = os.path.join(cache_dir, hashlib.md5(url.encode()).hexdigest() + ".txt")
with open(cache_file, "w", encoding="utf-8") as f:
    f.write(text)
print(f"Cached Sherlock corpus: {len(text)} chars -> {cache_file}")
PY
else
  echo "==> Step 2/4: Skipping model & corpus download (--no-models)"
fi

if [[ "$DO_LLAMACPP" -eq 1 ]]; then
  echo "==> Step 3/4: Cloning & building llama.cpp reference backends in third_party/llama.cpp"
  if [[ ! -d third_party/llama.cpp/.git ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
  else
    echo "    third_party/llama.cpp already exists (skipping clone)"
  fi

  COMMON_CMAKE=(
    -G Ninja
    "-DCMAKE_MAKE_PROGRAM=$NINJA_BIN"
    -DCMAKE_BUILD_TYPE=Release
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_OPENSSL=OFF
  )

  if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    echo "    Building Metal + Accelerate backend (build-metal)..."
    "$CMAKE_BIN" -S third_party/llama.cpp -B third_party/llama.cpp/build-metal \
      "${COMMON_CMAKE[@]}" -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple
    "$CMAKE_BIN" --build third_party/llama.cpp/build-metal --target llama-server -j "$NPROC"

    echo "    Building CPU KleidiAI SME2 + Accelerate backend (build-kleidiai)..."
    "$CMAKE_BIN" -S third_party/llama.cpp -B third_party/llama.cpp/build-kleidiai \
      "${COMMON_CMAKE[@]}" -DGGML_METAL=OFF -DGGML_CPU_KLEIDIAI=ON \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple
    "$CMAKE_BIN" --build third_party/llama.cpp/build-kleidiai --target llama-server -j "$NPROC"
  elif command -v nvcc >/dev/null 2>&1; then
    echo "    Detected NVIDIA CUDA (nvcc) — building CUDA backend (build-cuda)..."
    "$CMAKE_BIN" -S third_party/llama.cpp -B third_party/llama.cpp/build-cuda \
      "${COMMON_CMAKE[@]}" -DGGML_CUDA=ON
    "$CMAKE_BIN" --build third_party/llama.cpp/build-cuda --target llama-server -j "$NPROC"

    echo "    Building CPU reference backend (build-cpu)..."
    EXTRA_CPU=()
    if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
      EXTRA_CPU=(-DGGML_CPU_KLEIDIAI=ON)
    fi
    "$CMAKE_BIN" -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu \
      "${COMMON_CMAKE[@]}" "${EXTRA_CPU[@]}"
    "$CMAKE_BIN" --build third_party/llama.cpp/build-cpu --target llama-server -j "$NPROC"
  else
    echo "    Building CPU reference backend (build-cpu)..."
    "$CMAKE_BIN" -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu \
      "${COMMON_CMAKE[@]}"
    "$CMAKE_BIN" --build third_party/llama.cpp/build-cpu --target llama-server -j "$NPROC"
  fi
else
  echo "==> Step 3/4: Skipping llama.cpp build (--no-llamacpp)"
fi

echo "==> Step 4/4: Target build hints"
if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
  echo "    Build the Apple M4 Max champion engine:"
  echo "      (cd targets/apple-m4-max/engine/champion && ./build.sh)"
  echo "    Verify against golden logits:"
  echo "      uv run python verify/verify_engine.py --model models/gemma-3-4b-it-Q8_0.gguf --ref-cache verify/ref_Q8_0.json --target-cmd \"./targets/apple-m4-max/engine/champion/gemma3_server --model models/gemma-3-4b-it-Q8_0.gguf --port 18080\""
  echo "    Benchmark with llama-benchy:"
  echo "      uv run python benchmarks/run_bench.py --name champion_q4_k_m --cmd \"./targets/apple-m4-max/engine/champion/gemma3_server --model models/gemma-3-4b-it-Q4_K_M.gguf --ctx-size 8192 --kv-quant q8_0 --port 18080\" --pp 512 2048 --tg 128 --depth 0 1024 --runs 3"
else
  echo "    No native engine target exists for $OS/$ARCH yet — see targets/README.md to add one (e.g. targets/nvidia-dgx-spark/)."
fi

echo "==> Done!"
