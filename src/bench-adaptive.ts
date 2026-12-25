// Week four timing: adaptive split vs the best fixed split, at several sizes.
//
// For each size:
//   1. Fixed: every share from week three (3 warm-up + 10 timed runs each).
//      The fastest one is the "best fixed split". Note this is chosen AFTER
//      trying them all, which a real program can't do in advance.
//   2. Adaptive: a fresh AdaptiveSplitter calibrates, then runs 20 times,
//      changing its share (or mode) after every run. The last 10 runs are its
//      "settled" speed.
import { log } from './log.ts'
import { randomMatrix, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { SHARES } from './check-split.ts'
import { AdaptiveSplitter, DEFAULT_OPTIONS, DEFAULT_POLICY } from './adaptive.ts'

const WARMUP_RUNS = 3
const TIMED_RUNS = 10
const ADAPTIVE_RUNS = 20
const SETTLED_RUNS = 10 // the last 10 adaptive runs count as "settled"

// Square sizes n x n times n x n. For a quick try, open the page as
// http://localhost:5173/?sizes=256,512 to run only those sizes.
const DEFAULT_SIZES = [256, 512, 1024, 2048]
function sizes(): number[] {
  const param = new URLSearchParams(location.search).get('sizes')
  const list = param ? param.split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0) : []
  return list.length ? list : DEFAULT_SIZES
}

export type AdaptiveRow = {
  mode: 'fixed' | 'calibration' | 'adaptive'
  adaptive_mode: string // split, cpu-only or gpu-only ('' for fixed runs)
  M: number; K: number; N: number
  run: number
  gpu_share: number
  gpu_rows: number; cpu_rows: number
  total_ms: number
  gpu_done_ms: number | null
  cpu_done_ms: number | null
  gpu_rate: number | null // smoothed rows/ms after this run (adaptive only)
  cpu_rate: number | null
}

function median(values: number[]): number {
  const s = [...values].sort((x, y) => x - y)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}
const fmt = (x: number | null, width: number) => (x === null ? '-' : x.toFixed(2)).padStart(width)
const pct = (x: number) => `${(x * 100).toFixed(1)}%`
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))

// A trial: a run with another option than the current mode (see AdaptivePolicy).
const isTrial = (mode: string, share: number) => mode !== (share === 0 ? 'cpu-only' : share === 1 ? 'gpu-only' : 'split')

export async function runAdaptiveBenchmark(sizesOverride?: number[]): Promise<{ rows: AdaptiveRow[]; info: Record<string, unknown> }> {
  await initWasm()
  const gpu = await initGpu()
  const T = maxThreads()
  const SIZES = sizesOverride ?? sizes()
  const rows: AdaptiveRow[] = []
  const summary: Record<string, unknown>[] = []

  log(`Adaptive benchmark at sizes ${SIZES.join(', ')}. CPU threads: ${T}.`)

  for (const n of SIZES) {
    const A = randomMatrix(n, n, 1)
    const B = randomMatrix(n, n, 2)
    log('')
    log(`== ${n} x ${n} ==`)

    // ---- 1. Fixed shares (the week-three way) ----
    let reference: Float32Array | null = null
    const fixed: { share: number; total: number }[] = []
    for (const share of SHARES) {
      for (let r = -WARMUP_RUNS; r < TIMED_RUNS; r++) {
        const out = await matmulSplit(A, B, n, n, n, share, T)
        if (!reference) reference = out.C // the share-0 (all CPU) answer
        if (r >= 0) {
          rows.push({ mode: 'fixed', adaptive_mode: '', M: n, K: n, N: n, run: r + 1, gpu_share: share,
            gpu_rows: out.gpuRows, cpu_rows: out.cpuRows, total_ms: out.totalMs,
            gpu_done_ms: out.gpuDoneMs, cpu_done_ms: out.cpuDoneMs, gpu_rate: null, cpu_rate: null })
        }
        await breathe()
      }
      const total = median(rows.filter((x) => x.mode === 'fixed' && x.M === n && x.gpu_share === share).map((x) => x.total_ms))
      fixed.push({ share, total })
    }
    log('fixed:  ' + fixed.map((f) => `${(f.share * 100).toFixed(0)}% ${f.total.toFixed(2)} ms`).join(' | '))
    const best = fixed.reduce((a, b) => (b.total < a.total ? b : a))

    // ---- 2. Adaptive ----
    const splitter = new AdaptiveSplitter(T)
    const cal = await splitter.calibrate(A, B, n, n, n, 2)
    rows.push({ mode: 'calibration', adaptive_mode: 'split', M: n, K: n, N: n, run: 0, gpu_share: cal.share,
      gpu_rows: cal.gpuRows, cpu_rows: cal.cpuRows, total_ms: cal.totalMs,
      gpu_done_ms: cal.gpuDoneMs, cpu_done_ms: cal.cpuDoneMs,
      gpu_rate: splitter.controller.gpuRate, cpu_rate: splitter.controller.cpuRate })
    const p = splitter.policy
    log(`calibration: CPU only ${fmt(p.cpuOnlyMs, 0)} ms, GPU only ${fmt(p.gpuOnlyMs, 0)} ms, ` +
        `split at ${pct(DEFAULT_OPTIONS.startShare)}: GPU done ${fmt(cal.gpuDoneMs, 0)} ms, ` +
        `CPU done ${fmt(cal.cpuDoneMs, 0)} ms -> start at GPU share ${pct(splitter.share)}`)
    log(' run  mode      GPU share  total ms  GPU done  CPU done  check')

    // Week seven: do all the runs first and check the answers afterwards. Checking in
    // between made the GPU wait, which slowed down the next run (the fixed runs had no such wait).
    let wrong = 0
    const outs: { out: Awaited<ReturnType<typeof splitter.run>>; gpuRate: number | null; cpuRate: number | null }[] = []
    for (let i = 1; i <= ADAPTIVE_RUNS; i++) {
      const out = await splitter.run(A, B, n, n, n)
      outs.push({ out, gpuRate: splitter.controller.gpuRate, cpuRate: splitter.controller.cpuRate })
      await breathe()
    }
    for (const [k, { out, gpuRate, cpuRate }] of outs.entries()) {
      const i = k + 1
      const ok = reference ? compare(out.C, reference, n).ok : true
      if (!ok) wrong++
      rows.push({ mode: 'adaptive', adaptive_mode: out.mode, M: n, K: n, N: n, run: i, gpu_share: out.share,
        gpu_rows: out.gpuRows, cpu_rows: out.cpuRows, total_ms: out.totalMs,
        gpu_done_ms: out.gpuDoneMs, cpu_done_ms: out.cpuDoneMs,
        gpu_rate: gpuRate, cpu_rate: cpuRate })
      const kind = isTrial(out.mode, out.share) ? 'trial' : out.mode
      log(`${String(i).padStart(4)}  ${kind.padEnd(8)} ${pct(out.share).padStart(10)} ${fmt(out.totalMs, 9)} ${fmt(out.gpuDoneMs, 9)}` +
          ` ${fmt(out.cpuDoneMs, 9)}  ${ok ? 'OK' : 'WRONG'}`)
    }

    const mine = rows.filter((x) => x.mode === 'adaptive' && x.M === n)
    const settled = mine.slice(-SETTLED_RUNS)
    const settledShare = median(settled.map((x) => x.gpu_share))
    const settledMs = median(settled.map((x) => x.total_ms))
    const allMs = median(mine.map((x) => x.total_ms))
    // First run after which the mode stays the same as at the end and the share stays
    // within 2 points of where it ended up. Probe runs are left out of this.
    const finalMode = splitter.mode
    const steady = (x: AdaptiveRow) => x.adaptive_mode === finalMode &&
      (finalMode !== 'split' || Math.abs(x.gpu_share - settledShare) <= 0.02)
    const isProbe = (x: AdaptiveRow) => isTrial(x.adaptive_mode, x.gpu_share)
    const settledAfter = mine.findIndex((_, i) => mine.slice(i).every((x) => isProbe(x) || steady(x))) + 1
    const ratio = settledMs / best.total

    log(`  -> best fixed: GPU share ${pct(best.share)}, ${best.total.toFixed(2)} ms`)
    log(`  -> adaptive ended in mode ${splitter.mode}, settled at GPU share ${pct(settledShare)} after ${settledAfter} runs, ` +
        `${settledMs.toFixed(2)} ms (median of last ${SETTLED_RUNS}), ${allMs.toFixed(2)} ms over all ${ADAPTIVE_RUNS}`)
    log(`  -> adaptive / best fixed = ${ratio.toFixed(2)} ` +
        `(${ratio <= 1.05 ? 'within 5% of the best fixed split' : 'slower than the best fixed split'})` +
        `${wrong ? `, ${wrong} WRONG answers` : ''}`)
    summary.push({ n, bestFixedShare: best.share, bestFixedMs: best.total, calibrationShare: cal.share,
      finalMode, settledShare, settledAfter, adaptiveSettledMs: settledMs, adaptiveAllMs: allMs, ratio, wrong })
  }

  const info = {
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    cpuThreads: T,
    gpuTimestamps: gpu.timestamps,
    shares: SHARES,
    controller: DEFAULT_OPTIONS,
    policy: DEFAULT_POLICY,
    warmupRuns: WARMUP_RUNS, timedRuns: TIMED_RUNS, adaptiveRuns: ADAPTIVE_RUNS, settledRuns: SETTLED_RUNS,
    summary,
  }
  log('')
  log(`Adaptive benchmark done: ${rows.length} timings recorded.`)
  return { rows, info }
}

export function adaptiveToCsv(rows: AdaptiveRow[]): string {
  const cols = ['mode', 'adaptive_mode', 'M', 'K', 'N', 'run', 'gpu_share', 'gpu_rows', 'cpu_rows',
    'total_ms', 'gpu_done_ms', 'cpu_done_ms', 'gpu_rate', 'cpu_rate'] as const
  const cell = (v: number | string | null) =>
    v === null ? '' : typeof v === 'string' || Number.isInteger(v) ? String(v) : v.toFixed(4)
  const lines = rows.map((r) => cols.map((c) => cell(r[c])).join(','))
  return [cols.join(','), ...lines].join('\n') + '\n'
}
