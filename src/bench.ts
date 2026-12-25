// Timing harness: runs each version several times and keeps every timing.
import { log } from './log.ts'
import { randomMatrix, matmulTS, compare } from './matrix.ts'
import { initWasm, matmulWasm, maxThreads } from './mm-wasm.ts'
import { initGpu, matmulGpu } from './mm-gpu.ts'

const WARMUP_RUNS = 3   // not recorded: the first runs are slower (code warming up)
const TIMED_RUNS = 10   // recorded: we report the median of these
const SIZES = [128, 256, 512, 1024, 2048] // square matrices: n x n times n x n

// One row per timed run. These become the CSV and JSON files.
export type Row = {
  method: string
  threads: number
  M: number; K: number; N: number
  run: number
  total_ms: number          // whole call, including copying data in and out
  compute_ms: number | null // the multiply only (Wasm: C++ time, GPU: shader time)
}

type Method = {
  name: string
  threads: number
  maxSize: number // skip bigger sizes, they would take too long
  run: (A: Float32Array, B: Float32Array, n: number) => Promise<{ C: Float32Array; computeMs: number | null }>
}

function median(values: number[]): number {
  const s = [...values].sort((x, y) => x - y)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}

// Gives the browser a moment to draw the page between runs.
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))

export async function runBenchmark(sizes: number[] = SIZES): Promise<{ rows: Row[]; info: Record<string, unknown> }> {
  await initWasm()
  const gpu = await initGpu()
  const T = maxThreads()

  const methods: Method[] = [
    { name: 'ts', threads: 1, maxSize: 512,
      run: async (A, B, n) => ({ C: matmulTS(A, B, n, n, n), computeMs: null }) },
    { name: 'wasm', threads: 1, maxSize: 1024,
      run: async (A, B, n) => matmulWasm(A, B, n, n, n, 1) },
    { name: 'wasm', threads: T, maxSize: 2048,
      run: async (A, B, n) => matmulWasm(A, B, n, n, n, T) },
    { name: 'gpu', threads: 0, maxSize: 2048,
      run: async (A, B, n) => { const r = await matmulGpu(A, B, n, n, n); return { C: r.C, computeMs: r.kernelMs } } },
  ]

  const rows: Row[] = []
  log(`Benchmark: ${WARMUP_RUNS} warm-up + ${TIMED_RUNS} timed runs each, median shown. GPU setup took ${gpu.setupMs.toFixed(1)} ms (once).`)
  log('method       size   total ms  compute ms   GFLOP/s  check')

  for (const n of sizes) {
    const A = randomMatrix(n, n, 1)
    const B = randomMatrix(n, n, 2)
    let checkAgainst: Float32Array | null = null // first result at this size

    for (const m of methods) {
      if (n > m.maxSize) continue
      const label = m.name === 'wasm' ? `wasm x${m.threads}` : m.name
      let lastC: Float32Array | null = null

      for (let r = -WARMUP_RUNS; r < TIMED_RUNS; r++) {
        const t0 = performance.now()
        const out = await m.run(A, B, n)
        const totalMs = performance.now() - t0
        lastC = out.C
        if (r >= 0) {
          rows.push({ method: m.name, threads: m.threads, M: n, K: n, N: n, run: r + 1,
            total_ms: totalMs, compute_ms: out.computeMs })
        }
        await breathe()
      }

      // Summary line for this method and size.
      const mine = rows.filter((x) => x.method === m.name && x.threads === m.threads && x.M === n)
      const total = median(mine.map((x) => x.total_ms))
      const computes = mine.map((x) => x.compute_ms).filter((x): x is number => x !== null)
      const compute = computes.length ? median(computes).toFixed(2) : '-'
      const gflops = (2 * n * n * n) / (total * 1e6) // 2 n^3 operations, per second, in billions
      let check = 'ref'
      if (checkAgainst && lastC) check = compare(lastC, checkAgainst, n).ok ? 'OK' : 'WRONG'
      else checkAgainst = lastC
      log(`${label.padEnd(10)} ${String(n).padStart(6)} ${total.toFixed(2).padStart(10)} ${compute.padStart(11)} ${gflops.toFixed(2).padStart(9)}  ${check}`)
    }
  }

  const info = {
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    cpuThreads: T,
    gpuTimestamps: gpu.timestamps,
    gpuSetupMs: gpu.setupMs,
    warmupRuns: WARMUP_RUNS,
    timedRuns: TIMED_RUNS,
  }
  log(`Benchmark done: ${rows.length} timings recorded.`)
  return { rows, info }
}

// Turns the rows into CSV text (opens in Excel, Numbers, Python, R...).
export function toCsv(rows: Row[]): string {
  const header = 'method,threads,M,K,N,run,total_ms,compute_ms'
  const lines = rows.map((r) =>
    [r.method, r.threads, r.M, r.K, r.N, r.run, r.total_ms.toFixed(4), r.compute_ms === null ? '' : r.compute_ms.toFixed(4)].join(','))
  return [header, ...lines].join('\n') + '\n'
}

// Makes the browser download a file with this text in it.
export function download(filename: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
