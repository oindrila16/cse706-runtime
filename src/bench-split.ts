// Week three timing: fixed CPU/GPU row splits at several sizes.
import { log } from './log.ts'
import { randomMatrix, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { SHARES } from './check-split.ts'

const WARMUP_RUNS = 3
const TIMED_RUNS = 10
const SIZES = [256, 512, 1024, 2048] // square: n x n times n x n

export type SplitRow = {
  M: number; K: number; N: number
  gpu_share: number
  gpu_rows: number; cpu_rows: number
  cpu_threads: number
  run: number
  total_ms: number
  gpu_done_ms: number | null
  cpu_done_ms: number | null
  gpu_kernel_ms: number | null
  cpu_compute_ms: number | null
}

function median(values: number[]): number {
  const s = [...values].sort((x, y) => x - y)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}
const medianOrNull = (values: (number | null)[]) => {
  const v = values.filter((x): x is number => x !== null)
  return v.length ? median(v) : null
}
const fmt = (x: number | null, width: number) => (x === null ? '-' : x.toFixed(2)).padStart(width)
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))

export async function runSplitBenchmark(sizes: number[] = SIZES): Promise<{ rows: SplitRow[]; info: Record<string, unknown> }> {
  await initWasm()
  const gpu = await initGpu()
  const T = maxThreads()
  const rows: SplitRow[] = []

  log(`Split benchmark: ${WARMUP_RUNS} warm-up + ${TIMED_RUNS} timed runs per share and size, median shown. CPU threads: ${T}.`)
  log('size  GPU share  GPU rows  total ms  GPU done  CPU done   GFLOP/s  check')

  for (const n of sizes) {
    const A = randomMatrix(n, n, 1)
    const B = randomMatrix(n, n, 2)
    let checkAgainst: Float32Array | null = null // the all-CPU result (share 0)
    const medians: { share: number; total: number }[] = []

    for (const share of SHARES) {
      let lastC: Float32Array | null = null
      for (let r = -WARMUP_RUNS; r < TIMED_RUNS; r++) {
        const out = await matmulSplit(A, B, n, n, n, share, T)
        lastC = out.C
        if (r >= 0) {
          rows.push({ M: n, K: n, N: n, gpu_share: share, gpu_rows: out.gpuRows, cpu_rows: out.cpuRows,
            cpu_threads: T, run: r + 1, total_ms: out.totalMs, gpu_done_ms: out.gpuDoneMs,
            cpu_done_ms: out.cpuDoneMs, gpu_kernel_ms: out.gpuKernelMs, cpu_compute_ms: out.cpuComputeMs })
        }
        await breathe()
      }

      const mine = rows.filter((x) => x.M === n && x.gpu_share === share)
      const total = median(mine.map((x) => x.total_ms))
      medians.push({ share, total })
      const gflops = (2 * n * n * n) / (total * 1e6)
      let check = 'ref'
      if (checkAgainst && lastC) check = compare(lastC, checkAgainst, n).ok ? 'OK' : 'WRONG'
      else checkAgainst = lastC
      log(`${String(n).padStart(4)} ${(share * 100).toFixed(0).padStart(9)}% ${String(mine[0].gpu_rows).padStart(9)} ${fmt(total, 9)}` +
          ` ${fmt(medianOrNull(mine.map((x) => x.gpu_done_ms)), 9)} ${fmt(medianOrNull(mine.map((x) => x.cpu_done_ms)), 9)}` +
          ` ${gflops.toFixed(2).padStart(9)}  ${check}`)
    }

    // Which fixed share was fastest at this size, and by how much?
    const best = medians.reduce((a, b) => (b.total < a.total ? b : a))
    const cpuOnly = medians.find((m) => m.share === 0)!.total
    const gpuOnly = medians.find((m) => m.share === 1)!.total
    log(`  -> best at ${n}: GPU share ${(best.share * 100).toFixed(0)}% (${best.total.toFixed(2)} ms), ` +
        `${(cpuOnly / best.total).toFixed(2)}x faster than CPU only, ${(gpuOnly / best.total).toFixed(2)}x faster than GPU only`)
  }

  const info = {
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    cpuThreads: T,
    gpuTimestamps: gpu.timestamps,
    shares: SHARES,
    warmupRuns: WARMUP_RUNS,
    timedRuns: TIMED_RUNS,
  }
  log(`Split benchmark done: ${rows.length} timings recorded.`)
  return { rows, info }
}

export function splitToCsv(rows: SplitRow[]): string {
  const cols = ['M', 'K', 'N', 'gpu_share', 'gpu_rows', 'cpu_rows', 'cpu_threads', 'run',
    'total_ms', 'gpu_done_ms', 'cpu_done_ms', 'gpu_kernel_ms', 'cpu_compute_ms'] as const
  const cell = (v: number | null) => (v === null ? '' : Number.isInteger(v) ? String(v) : v.toFixed(4))
  const lines = rows.map((r) => cols.map((c) => cell(r[c])).join(','))
  return [cols.join(','), ...lines].join('\n') + '\n'
}
