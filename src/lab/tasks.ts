// The two tasks behind one simple shape, so the tests below don't need to know which one they time.
import { compare, randomMatrix } from '../matrix.ts'
import { matmulSplit } from '../split.ts'
import { initGpu as initMatmulGpu } from '../mm-gpu.ts'
import { initWasm as initMatmulWasm, maxThreads } from '../mm-wasm.ts'
import { blurSplit } from '../blur/split.ts'
import { initGpu as initBlurGpu } from '../blur/gpu.ts'
import { initWasm as initBlurWasm } from '../blur/wasm.ts'
import { randomImage, wrongPixels } from '../blur/image.ts'
import type { Measurement } from '../adaptive.ts'
import type { Run } from './smart.ts'

export type TaskName = 'matrix' | 'blur'
export type TaskRun = Run & Measurement & { totalMs: number; answer: unknown }
export type Task = {
  name: TaskName; size: number
  run: (share: number, threads?: number) => Promise<TaskRun>
  same: (a: unknown, b: unknown) => boolean // are two answers equal?
}

export async function startEngines(): Promise<void> {
  await initMatmulWasm()
  await initBlurWasm()
  await initMatmulGpu()
  await initBlurGpu()
}

export function makeTask(name: TaskName, n: number): Task {
  const all = maxThreads()
  if (name === 'blur') {
    const img = randomImage(n, n, 1)
    return { name, size: n,
      run: async (share, threads = all) => { const r = await blurSplit(img, n, n, share, threads); return { ...r, answer: r.out } },
      same: (a, b) => wrongPixels(a as Uint8Array, b as Uint8Array) === 0 }
  }
  const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
  return { name, size: n,
    run: async (share, threads = all) => { const r = await matmulSplit(A, B, n, n, n, share, threads); return { ...r, answer: r.C } },
    same: (a, b) => compare(a as Float32Array, b as Float32Array, n).ok }
}
