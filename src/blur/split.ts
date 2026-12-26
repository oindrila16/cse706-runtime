// CPU + GPU blur of one picture: the GPU gets the top rows, the CPU the rest, at the same time.
import { gpuRowsFor } from '../split.ts'
import { blurGpu, gpuReady } from './gpu.ts'
import { blurWasm } from './wasm.ts'
import { makeJob } from './job.ts'

export type BlurResult = {
  out: Uint8Array
  gpuRows: number
  cpuRows: number
  totalMs: number          // start to finished picture (what the user waits for)
  gpuDoneMs: number | null // when each side was finished, from the start (null: it had no rows)
  cpuDoneMs: number | null
  gpuOwnMs: number | null  // each side's time from its own start
  cpuOwnMs: number | null
  fallback: boolean        // true: the GPU was lost, so the CPU did every row
}

export async function blurSplit(img: Uint8Array, W: number, H: number, gpuShare: number, threads: number): Promise<BlurResult> {
  const fallback = gpuShare > 0 && !gpuReady()
  const gpuRows = fallback ? 0 : gpuRowsFor(H, gpuShare)
  const cpuRows = H - gpuRows

  const t0 = performance.now()
  // Both sides write straight into this picture, so there is no joining step at the end.
  const out = new Uint8Array(img.length)

  // Start both sides without waiting for either (see ../split.ts for how this works).
  const timed = async (work: Promise<unknown>, start: number) => {
    await work
    const now = performance.now()
    return { doneMs: now - t0, ownMs: now - start }
  }
  const gpuStart = performance.now()
  const gpuJob = gpuRows > 0 ? timed(blurGpu(makeJob(img, out, W, H, 0, gpuRows)), gpuStart) : null
  const cpuStart = performance.now()
  const cpuJob = cpuRows > 0 ? timed(blurWasm(makeJob(img, out, W, H, gpuRows, H), threads), cpuStart) : null
  const [gpu, cpu] = await Promise.all([gpuJob, cpuJob])

  return {
    out, gpuRows, cpuRows, totalMs: performance.now() - t0, fallback,
    gpuDoneMs: gpu && gpu.doneMs, cpuDoneMs: cpu && cpu.doneMs,
    gpuOwnMs: gpu && gpu.ownMs, cpuOwnMs: cpu && cpu.ownMs,
  }
}
