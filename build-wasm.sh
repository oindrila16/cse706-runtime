#!/bin/sh
# Compiles the C++ files in cpp/ into WebAssembly in src/wasm/:
#   cpp/hello.cpp  -> src/wasm/hello.js  + hello.wasm   (week one)
#   cpp/matmul.cpp -> src/wasm/matmul.js + matmul.wasm  (weeks two and three)
set -e
# Emscripten runs TypeScript's tsc to write the .d.ts files. Use the copy npm installed here.
export PATH="$PWD/node_modules/.bin:$PATH"
mkdir -p src/wasm

em++ cpp/hello.cpp -O2 \
  -msimd128 \
  -pthread \
  -sPTHREAD_POOL_SIZE=4 \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sENVIRONMENT=web,worker \
  -sEXPORTED_FUNCTIONS=_add_arrays,_parallel_sum,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPF32 \
  --emit-tsd hello.d.ts \
  -o src/wasm/hello.js
echo "Built src/wasm/hello.js and src/wasm/hello.wasm"

em++ cpp/matmul.cpp -O3 \
  -msimd128 \
  -pthread \
  -sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency \
  -sINITIAL_MEMORY=256MB \
  -sABORTING_MALLOC=0 \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sENVIRONMENT=web,worker \
  -sEXPORTED_FUNCTIONS=_matmul,_matmul_start,_matmul_finish,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPF32,HEAP32 \
  --emit-tsd matmul.d.ts \
  -o src/wasm/matmul.js
echo "Built src/wasm/matmul.js and src/wasm/matmul.wasm"
