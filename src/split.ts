// Week three: CPU + GPU co-execution with a fixed row split.
//
// C = A x B, where A is M x K and B is K x N. Row i of C needs only row i of A
// (and all of B). So we can give the GPU the first `gpuRows` rows of A and the
// CPU the rest, run both at the same time, and stack the two pieces of C:
//
//        A                 C
//   +---------+       +---------+
//   | GPU rows|  x B = | GPU rows|   rows 0 .. gpuRows-1
//   +---------+       +---------+
//   | CPU rows|  x B = | CPU rows|   rows gpuRows .. M-1
//   +---------+       +---------+
import { matmulGpu, gpuReady } from './mm-gpu.ts'
import { matmulWasmAsync } from './mm-wasm.ts'

export type SplitResult = {
  C: Float32Array
  gpuRows: number
  cpuRows: number
  totalMs: number            // start to merged C (what the user waits for)
  gpuDoneMs: number | null   // when the GPU's rows were back (null: GPU had no rows)
  cpuDoneMs: number | null   // when the CPU's rows were back (null: CPU had no rows)
  gpuKernelMs: number | null // GPU shader time only, from timestamp queries
  cpuComputeMs: number | null // C++ time only
  // Week seven: each side's time from ITS OWN start to its result (see the bug note below).
  gpuOwnMs: number | null
  cpuOwnMs: number | null
  mergeMs: number            // copying both parts into one C
  fallback: boolean          // true: the GPU was lost, so the CPU did every row
}

// How many rows the GPU gets for a share between 0 and 1 (0.25 = 25%).
//
// Week seven bug fix: a share strictly between 0 and 1 means "split", so both sides
// must get at least one row. Before, Math.round could give the GPU 0 rows (share 1%
// of 32 rows = 0.32 -> 0) or all of them (99% -> 32). Those runs were really CPU only
// or GPU only, but the adaptive policy counted them as split runs.
export function gpuRowsFor(M: number, gpuShare: number): number {
  if (gpuShare <= 0) return 0
  if (gpuShare >= 1) return M
  if (M < 2) return Math.round(M * gpuShare) // one row can't be split
  return Math.min(M - 1, Math.max(1, Math.round(M * gpuShare)))
}

export async function matmulSplit(A: Float32Array, B: Float32Array, M: number, K: number, N: number,
                                  gpuShare: number, threads: number): Promise<SplitResult> {
  // Week seven: if the GPU was lost (see mm-gpu.ts), the CPU does all the rows
  // instead of the whole run failing.
  const fallback = gpuShare > 0 && !gpuReady()
  const gpuRows = fallback ? 0 : gpuRowsFor(M, gpuShare)
  const cpuRows = M - gpuRows

  // subarray() makes a "window" onto part of A without copying it.
  // A is stored row by row, so the first gpuRows rows are the first gpuRows * K numbers.
  const aGpu = A.subarray(0, gpuRows * K)
  const aCpu = A.subarray(gpuRows * K)

  const t0 = performance.now()

  // Start both jobs WITHOUT awaiting either one yet. Each call does its setup
  // (uploading to the GPU, starting the C++ threads) and hands back a Promise,
  // a "ticket" for a result that arrives later. So both sides are now working.
  //
  // Week seven bug fix: the GPU call runs its setup (copying A and B to the GPU)
  // BEFORE the CPU call even starts, so measuring the CPU from t0 charged it for
  // the GPU's upload. The CPU then looked slower than it is and the adaptive
  // controller gave the GPU too many rows. Now each side also records its own
  // start, and the controller uses gpuOwnMs / cpuOwnMs.
  const gpuStart = performance.now()
  const gpuJob = gpuRows > 0
    ? matmulGpu(aGpu, B, gpuRows, K, N).then((r) => { const now = performance.now(); return { ...r, doneMs: now - t0, ownMs: now - gpuStart } })
    : null
  const cpuStart = performance.now()
  const cpuJob = cpuRows > 0
    ? matmulWasmAsync(aCpu, B, cpuRows, K, N, threads).then((r) => { const now = performance.now(); return { ...r, doneMs: now - t0, ownMs: now - cpuStart } })
    : null

  // Now wait for both tickets.
  const [gpu, cpu] = await Promise.all([gpuJob, cpuJob])

  // Merge: GPU rows go first in C, CPU rows straight after them.
  const tm = performance.now()
  const C = new Float32Array(M * N)
  if (gpu) C.set(gpu.C, 0)
  if (cpu) C.set(cpu.C, gpuRows * N)
  const end = performance.now()

  return {
    C, gpuRows, cpuRows, totalMs: end - t0,
    gpuDoneMs: gpu ? gpu.doneMs : null,
    cpuDoneMs: cpu ? cpu.doneMs : null,
    gpuKernelMs: gpu ? gpu.kernelMs : null,
    cpuComputeMs: cpu ? cpu.computeMs : null,
    gpuOwnMs: gpu ? gpu.ownMs : null,
    cpuOwnMs: cpu ? cpu.ownMs : null,
    mergeMs: end - tm,
    fallback,
  }
}
