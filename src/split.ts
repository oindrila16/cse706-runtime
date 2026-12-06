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
import { matmulGpu } from './mm-gpu.ts'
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
}

// How many rows the GPU gets for a share between 0 and 1 (0.25 = 25%).
export function gpuRowsFor(M: number, gpuShare: number): number {
  return Math.min(M, Math.max(0, Math.round(M * gpuShare)))
}

export async function matmulSplit(A: Float32Array, B: Float32Array, M: number, K: number, N: number,
                                  gpuShare: number, threads: number): Promise<SplitResult> {
  const gpuRows = gpuRowsFor(M, gpuShare)
  const cpuRows = M - gpuRows

  // subarray() makes a "window" onto part of A without copying it.
  // A is stored row by row, so the first gpuRows rows are the first gpuRows * K numbers.
  const aGpu = A.subarray(0, gpuRows * K)
  const aCpu = A.subarray(gpuRows * K)

  const t0 = performance.now()

  // Start both jobs WITHOUT awaiting either one yet. Each call does its setup
  // (uploading to the GPU, starting the C++ threads) and hands back a Promise,
  // a "ticket" for a result that arrives later. So both sides are now working.
  const gpuJob = gpuRows > 0
    ? matmulGpu(aGpu, B, gpuRows, K, N).then((r) => ({ ...r, doneMs: performance.now() - t0 }))
    : null
  const cpuJob = cpuRows > 0
    ? matmulWasmAsync(aCpu, B, cpuRows, K, N, threads).then((r) => ({ ...r, doneMs: performance.now() - t0 }))
    : null

  // Now wait for both tickets.
  const [gpu, cpu] = await Promise.all([gpuJob, cpuJob])

  // Merge: GPU rows go first in C, CPU rows straight after them.
  const C = new Float32Array(M * N)
  if (gpu) C.set(gpu.C, 0)
  if (cpu) C.set(cpu.C, gpuRows * N)
  const totalMs = performance.now() - t0

  return {
    C, gpuRows, cpuRows, totalMs,
    gpuDoneMs: gpu ? gpu.doneMs : null,
    cpuDoneMs: cpu ? cpu.doneMs : null,
    gpuKernelMs: gpu ? gpu.kernelMs : null,
    cpuComputeMs: cpu ? cpu.computeMs : null,
  }
}