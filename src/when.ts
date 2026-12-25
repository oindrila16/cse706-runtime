// Week seven: "suggest when and when not". Two experiments.
//
// Part A, the decision map. For every size and every CPU thread count (1, 2, 4,
// all), time CPU only, GPU only and the fixed splits. Fewer threads make the CPU
// slower, so this covers "CPU and GPU about equal" as well as "one far faster".
// Then a simple model predicts the winner from each engine's fixed cost and speed:
//
//   T(s) = max( aG + bG * s * W ,  aC + bC * (1 - s) * W ) + merge
//
// (W = work in GFLOP, s = GPU share, a = fixed cost per call, b = ms per GFLOP).
// The page compares the model's winner with the measured winner, and also fits a
// "slow-down when both run at once" factor for each side, because on a laptop chip
// the CPU and GPU share memory and power, so each gets slower while the other works.
//
// Part B, interference. The adaptive runtime's real advantage over a fixed split is
// that it reacts when conditions change. Halfway through, the page starts busy
// background workers that hog the CPU, then stops them. In each phase it runs adaptive,
// the best fixed split (chosen before the load), CPU only and GPU only, each in its own
// block of runs. (The first version took turns run by run. That kept the GPU in its slow
// state, see steady.ts, so "GPU only" looked more than twice as slow as it is.)
//
// Settings in the address:
//   ?wsizes=128,256,512,1024,2048   sizes for part A
//   ?isize=1024                     size for part B
//   ?rounds=40                      rounds per phase in part B (quiet, busy, quiet)
//   ?load=<CPU threads>             busy workers in part B
import { log } from './log.ts'
import { randomMatrix } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { AdaptiveSplitter } from './adaptive.ts'
import { fitLine, flops } from './overheads.ts'
import { median, warmUp } from './steady.ts'

const SHARES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
const TIMED = 5
const MARGIN = 0.05 // a split must be 5% faster than the best single engine to count as the winner

type Winner = 'cpu-only' | 'gpu-only' | 'split'

export type GridRow = { threads: number; n: number; share: number; run: number; total_ms: number
  gpu_own_ms: number | null; cpu_own_ms: number | null; merge_ms: number }

export type Cell = {
  threads: number; n: number
  measured: { winner: Winner; best_share: number; best_ms: number; cpu_ms: number; gpu_ms: number }
  model: { winner: Winner; best_share: number; best_ms: number }
  modelContention: { winner: Winner; best_share: number; best_ms: number }
}

export type InterferenceRow = { round: number; phase: 'quiet-before' | 'busy' | 'quiet-after'; strategy: string
  share: number; total_ms: number; mode: string }

function listParam(name: string, fallback: number[]): number[] {
  const list = (new URLSearchParams(location.search).get(name) ?? '').split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0)
  return list.length ? list : fallback
}
function intParam(name: string, fallback: number): number {
  const v = Number(new URLSearchParams(location.search).get(name))
  return Number.isInteger(v) && v > 0 ? v : fallback
}
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))
const f = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2))
const pct = (x: number) => `${Math.round(x * 100)}%`

// The winner from a list of (share, ms): a split wins only if it beats the best
// single engine by MARGIN.
function pickWinner(byShare: { share: number; ms: number }[]): { winner: Winner; best_share: number; best_ms: number } {
  const cpu = byShare.find((x) => x.share === 0)!.ms
  const gpu = byShare.find((x) => x.share === 1)!.ms
  const splits = byShare.filter((x) => x.share > 0 && x.share < 1)
  const bestSplit = splits.reduce((a, b) => (b.ms < a.ms ? b : a), { share: 0.5, ms: Infinity })
  const single = Math.min(cpu, gpu)
  if (bestSplit.ms < single * (1 - MARGIN)) return { winner: 'split', best_share: bestSplit.share, best_ms: bestSplit.ms }
  return cpu <= gpu ? { winner: 'cpu-only', best_share: 0, best_ms: cpu } : { winner: 'gpu-only', best_share: 1, best_ms: gpu }
}

// The model's time for share s. kG / kC: slow-down factors while both run (1 = none).
type Model = { aG: number; bG: number; aC: number; bC: number; merge: number; kG: number; kC: number }
function modelMs(m: Model, n: number, s: number): number {
  const W = flops(n, n, n) / 1e9
  if (s <= 0) return m.aC + m.bC * W
  if (s >= 1) return m.aG + m.bG * W
  return Math.max(m.kG * (m.aG + m.bG * s * W), m.kC * (m.aC + m.bC * (1 - s) * W)) + m.merge
}
function modelPick(m: Model, n: number) {
  const byShare = [0, 1]
  for (let s = 0.01; s < 0.995; s += 0.01) byShare.push(+s.toFixed(2))
  return pickWinner(byShare.map((s) => ({ share: s, ms: modelMs(m, n, s) })))
}

// ---------------------------------------------------------------------------
// Part A

async function decisionMap(T: number) {
  const sizes = listParam('wsizes', [128, 256, 512, 1024, 2048])
  const threadList = [...new Set([1, 2, 4, T])].filter((t) => t <= T).sort((a, b) => a - b)
  log(`Part A: decision map. Sizes ${sizes.join(', ')}; CPU threads ${threadList.join(', ')}; ` +
      `GPU shares ${SHARES.map(pct).join(', ')}; warm-up until steady + ${TIMED} timed runs each.`)
  const rows: GridRow[] = []
  for (const threads of threadList) {
    for (const n of sizes) {
      const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
      for (const share of SHARES) {
        await warmUp(() => matmulSplit(A, B, n, n, n, share, threads))
        for (let i = 1; i <= TIMED; i++) {
          const r = await matmulSplit(A, B, n, n, n, share, threads)
          rows.push({ threads, n, share, run: i, total_ms: r.totalMs, gpu_own_ms: r.gpuOwnMs, cpu_own_ms: r.cpuOwnMs, merge_ms: r.mergeMs })
          await breathe()
        }
      }
      const ms = SHARES.map((s) => f(median(rows.filter((x) => x.threads === threads && x.n === n && x.share === s).map((x) => x.total_ms))))
      log(`  ${threads} thread${threads > 1 ? 's' : ' '} n = ${String(n).padStart(4)}: ${ms.join(' | ')} ms`)
    }
  }

  // Fit the model. GPU: from the GPU-only runs (all thread counts). CPU: per thread count.
  const med = (t: number, n: number, s: number, key: keyof GridRow = 'total_ms') =>
    median(rows.filter((x) => x.threads === t && x.n === n && x.share === s).map((x) => x[key] as number))
  const gpuFit = fitLine(sizes.map((n) => ({ gflop: flops(n, n, n) / 1e9, ms: median(threadList.map((t) => med(t, n, 1))) })))
  const cells: Cell[] = []
  const models: Record<number, Model> = {}
  for (const t of threadList) {
    const cpuFit = fitLine(sizes.map((n) => ({ gflop: flops(n, n, n) / 1e9, ms: med(t, n, 0) })))
    const merge = median(rows.filter((x) => x.threads === t && x.share > 0 && x.share < 1).map((x) => x.merge_ms))
    // Slow-down while both run: each side's own time in a split, divided by the time
    // the plain model says it would take alone. Median over all split runs.
    const kG: number[] = [], kC: number[] = []
    for (const x of rows.filter((r) => r.threads === t && r.share > 0 && r.share < 1)) {
      const W = flops(x.n, x.n, x.n) / 1e9
      if (x.gpu_own_ms) kG.push(x.gpu_own_ms / (gpuFit.a + gpuFit.b * x.share * W))
      if (x.cpu_own_ms) kC.push(x.cpu_own_ms / (cpuFit.a + cpuFit.b * (1 - x.share) * W))
    }
    models[t] = { aG: gpuFit.a, bG: gpuFit.b, aC: cpuFit.a, bC: cpuFit.b, merge, kG: median(kG), kC: median(kC) }
  }
  log('Model inputs (fixed cost a, speed 1/b, slow-down k while both run):')
  log(`  GPU: a = ${f(gpuFit.a)} ms, ${f(1000 / gpuFit.b)} GFLOP/s`)
  for (const t of threadList) {
    const m = models[t]
    log(`  CPU ${t} thread${t > 1 ? 's' : ''}: a = ${f(m.aC)} ms, ${f(1000 / m.bC)} GFLOP/s | while splitting: GPU ${m.kG.toFixed(2)}x slower, CPU ${m.kC.toFixed(2)}x slower`)
  }

  let agreePlain = 0, agreeCont = 0
  log('  threads  size | measured winner (share, ms)  | plain model     | model with slow-down')
  for (const t of threadList) {
    for (const n of sizes) {
      const measured = { ...pickWinner(SHARES.map((s) => ({ share: s, ms: med(t, n, s) }))), cpu_ms: med(t, n, 0), gpu_ms: med(t, n, 1) }
      const plain = modelPick({ ...models[t], kG: 1, kC: 1 }, n)
      const cont = modelPick(models[t], n)
      if (plain.winner === measured.winner) agreePlain++
      if (cont.winner === measured.winner) agreeCont++
      cells.push({ threads: t, n, measured, model: plain, modelContention: cont })
      const show = (w: { winner: Winner; best_share: number; best_ms: number }) => `${w.winner}${w.winner === 'split' ? ` ${pct(w.best_share)}` : ''} ${f(w.best_ms)}`
      log(`  ${String(t).padStart(7)} ${String(n).padStart(5)} | ${show(measured).padEnd(28)} | ${show(plain).padEnd(15)} | ${show(cont)}`)
    }
  }
  log(`  The plain model picks the measured winner in ${agreePlain} of ${cells.length} cases; with the slow-down factors, ${agreeCont} of ${cells.length}.`)
  return { rows, cells, models, gpuFit, threadList, sizes, agreePlain, agreeCont }
}

// ---------------------------------------------------------------------------
// Part B

// A Web Worker that keeps one CPU core 100% busy until it is terminated.
function startBusyWorkers(count: number): Worker[] {
  const code = 'let x = 0; for (;;) { x = (x + Math.sqrt(x + 1)) % 1e9 }'
  const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))
  return Array.from({ length: count }, () => new Worker(url))
}

async function interference(T: number) {
  const n = intParam('isize', 1024)
  const rounds = intParam('rounds', 40)
  const load = intParam('load', T)
  const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
  log(`Part B: interference at n = ${n}. ${rounds} rounds quiet, ${rounds} with ${load} busy background workers, ${rounds} quiet again.`)

  // Best fixed share before any load.
  const sweep: { share: number; ms: number }[] = []
  for (const share of SHARES) {
    await warmUp(() => matmulSplit(A, B, n, n, n, share, T))
    const t: number[] = []
    for (let i = 0; i < TIMED; i++) t.push((await matmulSplit(A, B, n, n, n, share, T)).totalMs)
    sweep.push({ share, ms: median(t) })
  }
  const bestFixed = sweep.reduce((a, b) => (b.ms < a.ms ? b : a)).share
  log(`  best fixed share before the load: ${pct(bestFixed)} (${sweep.map((x) => `${pct(x.share)} ${f(x.ms)}`).join(', ')} ms)`)

  const splitter = new AdaptiveSplitter(T)
  await splitter.calibrate(A, B, n, n, n)
  // 10 runs not recorded, so the quiet phase shows the settled runtime, not its learning.
  for (let i = 0; i < 10; i++) await splitter.run(A, B, n, n, n)
  const rows: InterferenceRow[] = []
  let workers: Worker[] = []
  const phases: InterferenceRow['phase'][] = ['quiet-before', 'busy', 'quiet-after']
  let done = 0 // rounds in the phases before this one
  try {
    for (const phase of phases) {
      if (phase === 'busy') workers = startBusyWorkers(load)
      if (phase === 'quiet-after') { workers.forEach((w) => w.terminate()); workers = [] }
      // Adaptive goes first, straight after the change and without a warm-up, so the runs
      // it needs to notice the change and react are counted.
      for (let i = 1; i <= rounds; i++) {
        const ad = await splitter.run(A, B, n, n, n)
        rows.push({ round: done + i, phase, strategy: 'adaptive', share: ad.gpuRows / n, total_ms: ad.totalMs, mode: ad.mode })
        await breathe()
      }
      for (const [strategy, share] of [['fixed-best', bestFixed], ['cpu-only', 0], ['gpu-only', 1]] as [string, number][]) {
        await warmUp(() => matmulSplit(A, B, n, n, n, share, T))
        for (let i = 1; i <= rounds; i++) {
          const r = await matmulSplit(A, B, n, n, n, share, T)
          rows.push({ round: done + i, phase, strategy, share, total_ms: r.totalMs, mode: '' })
          await breathe()
        }
      }
      done += rounds
      const m = (s: string) => median(rows.filter((x) => x.phase === phase && x.strategy === s).map((x) => x.total_ms))
      const shares = rows.filter((x) => x.phase === phase && x.strategy === 'adaptive').map((x) => x.share)
      log(`  ${phase.padEnd(12)}: adaptive ${f(m('adaptive'))} ms (share now ${pct(shares[shares.length - 1])}), fixed ${pct(bestFixed)} ${f(m('fixed-best'))}, ` +
          `CPU only ${f(m('cpu-only'))}, GPU only ${f(m('gpu-only'))}`)
    }
  } finally {
    workers.forEach((w) => w.terminate())
  }
  const summary = phases.map((phase) => {
    const m = (s: string) => median(rows.filter((x) => x.phase === phase && x.strategy === s).map((x) => x.total_ms))
    const oracle = Math.min(m('fixed-best'), m('cpu-only'), m('gpu-only'))
    return { phase, adaptive: m('adaptive'), fixed: m('fixed-best'), cpu: m('cpu-only'), gpu: m('gpu-only'), oracle, adaptiveVsOracle: m('adaptive') / oracle }
  })
  for (const s of summary) log(`  ${s.phase}: adaptive is ${s.adaptiveVsOracle.toFixed(2)}x the best fixed option in that phase`)
  return { n, rounds, load, bestFixed, sweep, rows, summary, ownBlocks: true }
}

// ---------------------------------------------------------------------------

export async function runWhenStudy() {
  await initWasm()
  await initGpu()
  const T = maxThreads()
  const t0 = performance.now()
  const grid = await decisionMap(T)
  const inter = await interference(T)
  log(`When-to-split study done in ${((performance.now() - t0) / 1000).toFixed(0)} s.`)
  const info = { date: new Date().toISOString(), userAgent: navigator.userAgent, cpuThreads: T, warmupRuns: 'until steady', timedRuns: TIMED, margin: MARGIN }
  return { info, grid, interference: inter }
}
