// Correctness: checks the Wasm and GPU versions against the TypeScript reference,
// including awkward sizes that are not multiples of 4 or 16.
import { log } from './log.ts'
import { randomMatrix, matmulTS, compare } from './matrix.ts'
import { initWasm, matmulWasm, maxThreads } from './mm-wasm.ts'
import { initGpu, matmulGpu } from './mm-gpu.ts'

// [M, K, N]: A is M x K, B is K x N.
const testSizes: [number, number, number][] = [
  [1, 1, 1],
  [3, 5, 7],
  [16, 16, 16],
  [17, 33, 9],
  [64, 64, 64],
  [100, 37, 250],
  [128, 128, 128],
  [256, 256, 256],
]

export async function runCorrectnessCheck(): Promise<boolean> {
  await initWasm()
  await initGpu()
  const T = maxThreads()
  let failures = 0

  for (const [M, K, N] of testSizes) {
    const A = randomMatrix(M, K, 1)
    const B = randomMatrix(K, N, 2)
    const expected = matmulTS(A, B, M, K, N)

    const results: [string, Float32Array][] = [
      ['wasm 1 thread', matmulWasm(A, B, M, K, N, 1).C],
      [`wasm ${T} threads`, matmulWasm(A, B, M, K, N, T).C],
      ['gpu', (await matmulGpu(A, B, M, K, N)).C],
    ]
    const parts: string[] = []
    for (const [name, C] of results) {
      const r = compare(C, expected, K)
      if (!r.ok) failures++
      parts.push(`${name} ${r.ok ? 'OK' : 'WRONG'} (max error ${r.maxError.toExponential(1)})`)
    }
    log(`  ${M}x${K} times ${K}x${N}: ${parts.join(', ')}`)
  }

  const total = testSizes.length * 3
  log(failures === 0
    ? `Correctness check PASSED (${total} of ${total} results match the reference)`
    : `Correctness check FAILED: ${failures} of ${total} results are wrong`)
  return failures === 0
}
