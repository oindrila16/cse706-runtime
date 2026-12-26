#!/bin/sh
# Compiles cpp/blur.cpp -> src/wasm/blur.js + blur.wasm (the second task, image blur).
# Only needed after changing cpp/blur.cpp: the compiled files are already in src/wasm/.
# It is separate from build-wasm.sh, so the matrix multiply files stay exactly as they are.
set -e
export PATH="$PWD/node_modules/.bin:$PATH"
mkdir -p src/wasm

em++ cpp/blur.cpp -O3 \
  -msimd128 \
  -pthread \
  -sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency \
  -sINITIAL_MEMORY=256MB \
  -sABORTING_MALLOC=0 \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sENVIRONMENT=web,worker \
  -sEXPORTED_FUNCTIONS=_blur_start,_blur_finish,_blur_scratch_bytes,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 \
  --emit-tsd blur.d.ts \
  -o src/wasm/blur.js
echo "Built src/wasm/blur.js and src/wasm/blur.wasm"
