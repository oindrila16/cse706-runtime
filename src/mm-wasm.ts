// Matrix multiply in WebAssembly (C++ in cpp/matmul.cpp), on CPU threads.
import createMatmulModule, { type MainModule } from './wasm/matmul.js'

export type WasmResult = {
  C: Float32Array
  computeMs: number // time spent inside the C++ matmul only
}

let mod: MainModule | null = null

// Loads the Wasm module once. This also starts one worker per CPU core.
export async function initWasm(): Promise<void> {
  if (!mod) mod = await createMatmulModule()
}

// The most threads we can use: one per CPU core (that is how many workers
// build-wasm.sh asks Emscripten to start).
export function maxThreads(): number {
  return navigator.hardwareConcurrency
}

export function matmulWasm(A: Float32Array, B: Float32Array, M: number, K: number, N: number, threads: number): WasmResult {
  if (!mod) throw new Error('call initWasm() first')
  threads = Math.max(1, Math.min(threads, maxThreads()))

  // 1. Reserve space inside Wasm memory and copy A and B in.
  const aPtr = mod._malloc(A.byteLength)
  const bPtr = mod._malloc(B.byteLength)
  const cPtr = mod._malloc(M * N * 4)
  if (!aPtr || !bPtr || !cPtr) throw new Error('Wasm out of memory: matrices too big')
  mod.HEAPF32.set(A, aPtr / 4)
  mod.HEAPF32.set(B, bPtr / 4)

  // 2. Multiply.
  const t0 = performance.now()
  mod._matmul(aPtr, bPtr, cPtr, M, K, N, threads)
  const computeMs = performance.now() - t0

  // 3. Copy C back out (slice makes a copy), then free the Wasm memory.
  const C = mod.HEAPF32.slice(cPtr / 4, cPtr / 4 + M * N)
  mod._free(aPtr)
  mod._free(bPtr)
  mod._free(cPtr)
  return { C, computeMs }
}