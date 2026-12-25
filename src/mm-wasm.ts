// Matrix multiply in WebAssembly (C++ in cpp/matmul.cpp), on CPU threads.
import createMatmulModule, { type MainModule } from './wasm/matmul.js'

export type WasmResult = {
  C: Float32Array
  computeMs: number // time spent inside the C++ matmul only
}

let mod: MainModule | null = null
let initMs = 0

// Loads the Wasm module once. This also starts one worker per CPU core.
export async function initWasm(): Promise<void> {
  if (mod) return
  const t0 = performance.now()
  mod = await createMatmulModule()
  initMs = performance.now() - t0
}

// Week seven: how long loading Wasm (and starting its workers) took, for the overhead study.
export function wasmInitMs(): number { return initMs }

// The most threads we can use: one per CPU core (that is how many workers
// build-wasm.sh asks Emscripten to start).
export function maxThreads(): number {
  return navigator.hardwareConcurrency
}

export function matmulWasm(A: Float32Array, B: Float32Array, M: number, K: number, N: number, threads: number): WasmResult {
  if (!mod) throw new Error('call initWasm() first')
  threads = Math.max(1, Math.min(threads, maxThreads()))

  // 1. Reserve space inside Wasm memory and copy A and B in.
  // Week seven bug fix: try/finally makes sure the memory is freed even when
  // something goes wrong halfway (before, an error leaked it, and Wasm memory is a
  // fixed 256 MB). _free(0) does nothing, so freeing a failed malloc is safe.
  const aPtr = mod._malloc(A.byteLength)
  const bPtr = mod._malloc(B.byteLength)
  const cPtr = mod._malloc(M * N * 4)
  try {
    if (!aPtr || !bPtr || !cPtr) throw new Error('Wasm out of memory: matrices too big')
    mod.HEAPF32.set(A, aPtr / 4)
    mod.HEAPF32.set(B, bPtr / 4)

    // 2. Multiply.
    const t0 = performance.now()
    mod._matmul(aPtr, bPtr, cPtr, M, K, N, threads)
    const computeMs = performance.now() - t0

    // 3. Copy C back out (slice makes a copy).
    const C = mod.HEAPF32.slice(cPtr / 4, cPtr / 4 + M * N)
    return { C, computeMs }
  } finally {
    mod._free(aPtr)
    mod._free(bPtr)
    mod._free(cPtr)
  }
}

// ---- Week three: the same multiply, but without freezing the page ----
//
// matmulWasm() above blocks the main thread until C++ is done. That is a
// problem when the GPU has to be driven at the same moment, so this version
// starts the C++ threads, then *waits without blocking* (await) until they
// have all said "done". While it waits, the main thread is free for the GPU.
// Week seven bug fix: only one started job may run at a time (the C++ side keeps
// its threads in one global list). Before, nothing stopped a second call, which
// mixed up the two jobs' threads. Now a second call gets a clear error.
let asyncJobRunning = false

// Week seven: the time spent in each step, for the overhead study.
export type WasmPhases = {
  copyInMs: number   // malloc + copying A and B into Wasm memory
  startMs: number    // matmul_start: handing the rows to the worker threads
  waitMs: number     // from started to "all threads done" seen by the page
  copyOutMs: number  // copying C out + free
}

export async function matmulWasmAsync(A: Float32Array, B: Float32Array, M: number, K: number, N: number, threads: number): Promise<WasmResult & { phases: WasmPhases }> {
  if (!mod) throw new Error('call initWasm() first')
  if (asyncJobRunning) throw new Error('a Wasm job is already running: wait for it before starting another')
  const m = mod
  threads = Math.max(1, Math.min(threads, maxThreads()))
  asyncJobRunning = true

  // 1. Reserve space and copy A and B in, as before. Plus one int, "done",
  //    which each C++ thread adds 1 to when it finishes.
  const t0 = performance.now()
  const aPtr = m._malloc(A.byteLength)
  const bPtr = m._malloc(B.byteLength)
  const cPtr = m._malloc(M * N * 4)
  const donePtr = m._malloc(4)
  let started = 0
  try {
    if (!aPtr || !bPtr || !cPtr || !donePtr) throw new Error('Wasm out of memory: matrices too big')
    m.HEAPF32.set(A, aPtr / 4)
    m.HEAPF32.set(B, bPtr / 4)

    // 2. Start the threads. This returns at once.
    const t1 = performance.now()
    started = m._matmul_start(aPtr, bPtr, cPtr, M, K, N, threads, donePtr)
    if (started < 0) throw new Error('C++ says a job is already running')
    const t2 = performance.now()

    // 3. Wait (without blocking) until all of them are done, then tidy up.
    await waitUntilAtLeast(m.HEAP32, donePtr / 4, started)
    const t3 = performance.now()
    m._matmul_finish()
    started = 0

    // 4. Copy C out (the memory is freed in "finally" below).
    const C = m.HEAPF32.slice(cPtr / 4, cPtr / 4 + M * N)
    const t4 = performance.now()
    return { C, computeMs: t3 - t1, phases: { copyInMs: t1 - t0, startMs: t2 - t1, waitMs: t3 - t2, copyOutMs: t4 - t3 } }
  } finally {
    if (started > 0) m._matmul_finish() // an error after the threads started: let them finish first
    m._free(aPtr)
    m._free(bPtr)
    m._free(cPtr)
    m._free(donePtr)
    asyncJobRunning = false
  }
}

// Week seven: for the leak test. Asks the C++ allocator for a small block and gives it
// straight back. If memory leaks, this address creeps upwards over many runs.
export function probeHeapTop(): number {
  if (!mod) throw new Error('call initWasm() first')
  const p = mod._malloc(1024)
  mod._free(p)
  return p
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
