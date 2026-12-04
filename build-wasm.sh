#!/bin/sh
# Compiles cpp/hello.cpp into src/wasm/hello.js + src/wasm/hello.wasm
set -e
# Emscripten runs TypeScript's tsc to write hello.d.ts. Use the copy npm installed here.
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