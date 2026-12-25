// Week three correctness: every split share, at every test size, must give the
// same answer as the TypeScript reference.
import { log } from './log.ts'
import { randomMatrix, matmulTS, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'

// GPU share of the rows: 0 = all CPU, 1 = all GPU.
export const SHARES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]

// [M, K, N]. Small and odd sizes catch mistakes at the seam between the two parts.
const testSizes: [number, number, number][] = [
  [1, 1, 1],
  [3, 5, 7],
  [17, 33, 9],
  [64, 64, 64],
  [100, 37, 250],
  [129, 65, 31],
  [256, 256, 256],
]

export async function runSplitCheck(): Promise<boolean> {
  await initWasm()
  await initGpu()
  const T = maxThreads()
  let failures = 0
  let total = 0

  for (const [M, K, N] of testSizes) {
    const A = randomMatrix(M, K, 3)
    const B = randomMatrix(K, N, 4)
    const expected = matmulTS(A, B, M, K, N)
    const parts: string[] = []
    for (const share of SHARES) {
      const r = await matmulSplit(A, B, M, K, N, share, T)
      const c = compare(r.C, expected, K)
      total++
      if (!c.ok) failures++
      parts.push(`${r.gpuRows}/${r.cpuRows} ${c.ok ? 'OK' : 'WRONG'}`)
    }
    log(`  ${M}x${K} times ${K}x${N} (GPU rows/CPU rows): ${parts.join(', ')}`)
  }

  log(failures === 0
    ? `Split check PASSED (${total} of ${total} split results match the reference)`
    : `Split check FAILED: ${failures} of ${total} split results are wrong`)
  return failures === 0
}
