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

// ---- Week three: the same multiply, but without freezing the page ----
//
// matmulWasm() above blocks the main thread until C++ is done. That is a
// problem when the GPU has to be driven at the same moment, so this version
// starts the C++ threads, then *waits without blocking* (await) until they
// have all said "done". While it waits, the main thread is free for the GPU.
export async function matmulWasmAsync(A: Float32Array, B: Float32Array, M: number, K: number, N: number, threads: number): Promise<WasmResult> {
  if (!mod) throw new Error('call initWasm() first')
  const m = mod
  threads = Math.max(1, Math.min(threads, maxThreads()))

  // 1. Reserve space and copy A and B in, as before. Plus one int, "done",
  //    which each C++ thread adds 1 to when it finishes.
  const aPtr = m._malloc(A.byteLength)
  const bPtr = m._malloc(B.byteLength)
  const cPtr = m._malloc(M * N * 4)
  const donePtr = m._malloc(4)
  if (!aPtr || !bPtr || !cPtr || !donePtr) throw new Error('Wasm out of memory: matrices too big')
  m.HEAPF32.set(A, aPtr / 4)
  m.HEAPF32.set(B, bPtr / 4)

  // 2. Start the threads. This returns at once.
  const t0 = performance.now()
  const started = m._matmul_start(aPtr, bPtr, cPtr, M, K, N, threads, donePtr)

  // 3. Wait (without blocking) until all of them are done, then tidy up.
  await waitUntilAtLeast(m.HEAP32, donePtr / 4, started)
  const computeMs = performance.now() - t0
  m._matmul_finish()

  // 4. Copy C out and free the memory, as before.
  const C = m.HEAPF32.slice(cPtr / 4, cPtr / 4 + M * N)
  m._free(aPtr)
  m._free(bPtr)
  m._free(cPtr)
  m._free(donePtr)
  return { C, computeMs }
}

// Waits until heap[index] >= target. Atomics.waitAsync sleeps until a C++ thread
// "notifies" that number, without freezing the page. Older browsers without it
// just check again after a tiny pause.
async function waitUntilAtLeast(heap: Int32Array, index: number, target: number): Promise<void> {
  for (;;) {
    const now = Atomics.load(heap, index)
    if (now >= target) return
    if (typeof Atomics.waitAsync === 'function') {
      // The 20 ms timeout is a safety net: if a wake-up is ever missed we just look again.
      const w = Atomics.waitAsync(heap, index, now, 20)
      if (w.async) await w.value
    } else {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
  }
}