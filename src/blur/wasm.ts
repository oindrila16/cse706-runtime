// Image blur in WebAssembly (C++ in cpp/blur.cpp), on CPU threads.
// It follows the same steps as matmulWasmAsync in ../mm-wasm.ts.
import createBlurModule, { type MainModule } from '../wasm/blur.js'
import { WEIGHTS } from './image.ts'
import type { Job } from './job.ts'

export type WasmPhases = { copyInMs: number; computeMs: number; copyOutMs: number }

let mod: MainModule | null = null
let running = false // the C++ side can do one job at a time

export const maxThreads = () => navigator.hardwareConcurrency

export async function initWasm(): Promise<void> {
  mod ??= await createBlurModule()
}

export async function blurWasm(job: Job, threads: number): Promise<WasmPhases> {
  if (!mod) throw new Error('call initWasm() first')
  if (running) throw new Error('a Wasm job is already running: wait for it before starting another')
  const m = mod
  threads = Math.max(1, Math.min(threads, maxThreads(), job.rows))
  running = true

  // 1. Reserve space in Wasm memory and copy the picture in.
  const t0 = performance.now()
  const inPtr = m._malloc(job.input.length)
  const outPtr = m._malloc(job.out.length)
  const scratchPtr = m._malloc(threads * m._blur_scratch_bytes(job.W))
  const weightsPtr = m._malloc(WEIGHTS.length)
  const donePtr = m._malloc(4)
  let started = 0
  try {
    if (!inPtr || !outPtr || !scratchPtr || !weightsPtr || !donePtr) throw new Error('Wasm out of memory: picture too big')
    m.HEAPU8.set(job.input, inPtr)
    m.HEAPU8.set(WEIGHTS, weightsPtr)

    // 2. Start the threads (this returns at once), then wait without freezing the page.
    const t1 = performance.now()
    started = m._blur_start(inPtr, outPtr, scratchPtr, weightsPtr, job.W, job.inRows, job.first, job.rows, threads, donePtr)
    if (started < 0) throw new Error('C++ says a job is already running')
    await waitUntilAtLeast(m.HEAP32, donePtr / 4, started)
    m._blur_finish()
    started = 0

    // 3. Copy the result straight into this side's part of the finished picture.
    const t2 = performance.now()
    job.out.set(m.HEAPU8.subarray(outPtr, outPtr + job.out.length))
    return { copyInMs: t1 - t0, computeMs: t2 - t1, copyOutMs: performance.now() - t2 }
  } finally {
    if (started > 0) m._blur_finish() // an error after the threads started: let them finish first
    for (const p of [inPtr, outPtr, scratchPtr, weightsPtr, donePtr]) m._free(p)
    running = false
  }
}

// For the leak test: the address of a small block. If memory leaks, it creeps upwards.
export function probeHeapTop(): number {
  if (!mod) throw new Error('call initWasm() first')
  const p = mod._malloc(1024)
  mod._free(p)
  return p
}

// Sleeps until heap[index] >= target, without freezing the page (see ../mm-wasm.ts).
async function waitUntilAtLeast(heap: Int32Array, index: number, target: number): Promise<void> {
  for (;;) {
    const now = Atomics.load(heap, index)
    if (now >= target) return
    if (typeof Atomics.waitAsync === 'function') {
      const w = Atomics.waitAsync(heap, index, now, 20)
      if (w.async) await w.value
    } else {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
  }
}
