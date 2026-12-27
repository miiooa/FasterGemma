#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CXX="clang++"
COMMON_FLAGS="-O3 -std=c++20 -Wall -Wextra -Wno-unused-parameter -I."
OBJCXX_FLAGS="-fobjc-arc"
LDFLAGS="-framework Metal -framework Foundation"

echo "[build] Compiling iter2_dequant_scratch_gemm Gemma 3 Metal server..."
$CXX $COMMON_FLAGS -c gguf.cpp -o gguf.o
$CXX $COMMON_FLAGS -c tokenizer.cpp -o tokenizer.o
$CXX $COMMON_FLAGS -c server.cpp -o server.o
$CXX $COMMON_FLAGS -c main.cpp -o main.o
$CXX $COMMON_FLAGS $OBJCXX_FLAGS -c metal_runtime.mm -o metal_runtime.o
$CXX $COMMON_FLAGS $OBJCXX_FLAGS -c gemma3_model.mm -o gemma3_model.o

$CXX $COMMON_FLAGS $OBJCXX_FLAGS \
    gguf.o tokenizer.o server.o main.o metal_runtime.o gemma3_model.o \
    $LDFLAGS -o gemma3_server

rm -f gguf.o tokenizer.o server.o main.o metal_runtime.o gemma3_model.o
echo "[build] Built: $SCRIPT_DIR/gemma3_server"
