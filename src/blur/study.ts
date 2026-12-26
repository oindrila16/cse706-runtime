// The timing tests for the blur. One button runs all of it and saves one file, blur-results.json.
//
//   Part A, the map: CPU only, GPU only and five fixed splits, for each size and CPU thread count.
//   Part B, adaptive: the adaptive runtime next to CPU only, GPU only and the best split, 3 times.
//   Part C, the steps: how long copying and computing take on each side.
//
// Every option is timed in its own block of runs after a warm-up (../steady.ts), never in turns
// with the others. The GPU slows down when it rests, so taking turns would be unfair to it.
//
// For a quick try: http://localhost:5173/blur.html?sizes=256,512&repeats=1
import { median, warmUp } from '../steady.ts'
import { blurTS, randomImage, wrongPixels } from './image.ts'
import { blurGpu, initGpu } from './gpu.ts'
import { blurWasm, initWasm, maxThreads } from './wasm.ts'
import { makeJob } from './job.ts'
import { blurSplit, type BlurResult } from './split.ts'
import { AdaptiveBlur } from './adaptive.ts'
import { runChecks, type Check } from './checks.ts'

export const SIZES = [512, 1024, 2048, 4096]
export const SHARES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
export const MARGIN = 0.05 // a split must be 5% faster than the best single engine to count as the winner
const TIMED = 7            // timed runs per option in part A and C
const TIMED_B = 10         // and in part B
const ADAPTIVE_RUNS = 20   // adaptive runs after learning; the last 10 are the ones compared
const REFERENCE_MAX = 1024 // above this the slow reference takes too long, so engines are checked against each other

export type Winner = 'cpu-only' | 'gpu-only' | 'split'
export type Timing = { size: number; threads: number; share: number; run: number; total_ms: number
  gpu_rows: number; gpu_own_ms: number | null; cpu_own_ms: number | null }
export type Cell = { size: number; threads: number; cpu_ms: number; gpu_ms: number
  split_ms: number; split_share: number; winner: Winner }
export type AdaptiveRow = { repeat: number; size: number; cpu_ms: number; gpu_ms: number; split_ms: number; split_share: number
  adaptive_ms: number; mode: string; share: number; learning_runs: number; learning_ms: number
  runs: { share: number; ms: number }[] }
export type StepRow = { size: number; engine: 'cpu' | 'gpu'; run: number; copy_in_ms: number; compute_ms: number; copy_out_ms: number }

export type Results = {
  kind: 'blur'
  info: Record<string, unknown>
  checks: Check[]
  timings: Timing[]
  cells: Cell[]
  adaptive: AdaptiveRow[]
  steps: StepRow[]
  wrongPictures: number // timed runs whose picture was wrong; must be 0
  error?: string
}

export type Progress = {
  status: (text: string) => void
  check: (c: Check) => void
  draw: (r: Results) => void // called whenever there is something new to show
}

const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))

type Battery = { charging: boolean; level: number }
export async function battery(): Promise<Battery | null> {
  const nav = navigator as Navigator & { getBattery?: () => Promise<Battery> }
  return nav.getBattery ? nav.getBattery() : null // Safari and Firefox can't tell
}

function setting(name: string): number[] {
  const text = new URLSearchParams(location.search).get(name) ?? ''
  return text.split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0)
}

export async function runStudy(progress: Progress): Promise<Results> {
  const sizes = setting('sizes').length ? setting('sizes') : SIZES
  const repeats = setting('repeats')[0] ?? 3
  const T = maxThreads()
  const threadList = [...new Set([1, 2, 4, T])].filter((t) => t <= T).sort((a, b) => a - b)

  let hidden = 0
  const count = () => { if (document.visibilityState === 'hidden') hidden++ }
  document.addEventListener('visibilitychange', count)
  const wakeLock = await navigator.wakeLock?.request('screen').catch(() => null)
  const power = await battery()
  const started = performance.now()
  const results: Results = {
    kind: 'blur', checks: [], timings: [], cells: [], adaptive: [], steps: [], wrongPictures: 0,
    info: { date: new Date().toISOString(), userAgent: navigator.userAgent, cpuThreads: T, sizes, threadList, shares: SHARES,
      repeats, timedRuns: TIMED, timedRunsAdaptive: TIMED_B, margin: MARGIN, chargingBefore: power?.charging ?? null },
  }

  try {
    progress.status('Checking the answers')
    results.checks = await runChecks(false, progress.check)
    if (results.checks.some((c) => c.failures)) throw new Error('an answer check failed, so nothing was timed')
    await partA(results, sizes, threadList, progress)
    await partB(results, sizes, repeats, T, progress)
    await partC(results, sizes, T, progress)
  } catch (err) {
    results.error = String(err) // what was measured so far is still saved
  } finally {
    document.removeEventListener('visibilitychange', count)
    await wakeLock?.release().catch(() => {})
  }
  Object.assign(results.info, { chargingAfter: (await battery())?.charging ?? null, tabHiddenTimes: hidden,
    durationS: Math.round((performance.now() - started) / 1000) })
  progress.draw(results)
  return results
}

// One option in its own block: warm up, then the timed runs. The pictures are kept out of the
// timing; only the last one is returned, to be checked.
async function block(img: Uint8Array, n: number, share: number, threads: number, runs: number): Promise<{ timed: BlurResult[]; last: Uint8Array }> {
  await warmUp(() => blurSplit(img, n, n, share, threads))
  const timed: BlurResult[] = []
  let last = new Uint8Array(0) as Uint8Array
  for (let i = 0; i < runs; i++) {
    const r = await blurSplit(img, n, n, share, threads)
    last = r.out
    timed.push({ ...r, out: new Uint8Array(0) }) // don't keep every picture in memory
    await breathe()
  }
  return { timed, last }
}
const ms = (runs: BlurResult[]) => median(runs.map((r) => r.totalMs))

async function partA(results: Results, sizes: number[], threadList: number[], progress: Progress): Promise<void> {
  let step = 0
  for (const n of sizes) {
    const img = randomImage(n, n, 1)
    let right: Uint8Array | null = n <= REFERENCE_MAX ? blurTS(img, n, n) : null
    for (const threads of threadList) {
      const by: { share: number; ms: number }[] = []
      for (const share of SHARES) {
        progress.status(`Part A, ${++step} of ${sizes.length * threadList.length * SHARES.length}: ${n} × ${n}, ` +
          `${threads} CPU thread${threads > 1 ? 's' : ''}, ${share * 100}% GPU`)
        await breathe()
        const { timed, last } = await block(img, n, share, threads, TIMED)
        right ??= last
        if (wrongPixels(last, right)) results.wrongPictures++
        by.push({ share, ms: ms(timed) })
        timed.forEach((r, i) => results.timings.push({ size: n, threads, share, run: i + 1, total_ms: r.totalMs,
          gpu_rows: r.gpuRows, gpu_own_ms: r.gpuOwnMs, cpu_own_ms: r.cpuOwnMs }))
      }
      results.cells.push(pickWinner(n, threads, by))
      progress.draw(results)
    }
  }
}

function pickWinner(size: number, threads: number, by: { share: number; ms: number }[]): Cell {
  const cpu_ms = by.find((x) => x.share === 0)!.ms
  const gpu_ms = by.find((x) => x.share === 1)!.ms
  const best = by.filter((x) => x.share > 0 && x.share < 1).reduce((a, b) => (b.ms < a.ms ? b : a))
  const winner = best.ms < Math.min(cpu_ms, gpu_ms) * (1 - MARGIN) ? 'split' : cpu_ms <= gpu_ms ? 'cpu-only' : 'gpu-only'
  return { size, threads, cpu_ms, gpu_ms, split_ms: best.ms, split_share: best.share, winner }
}

async function partB(results: Results, sizes: number[], repeats: number, T: number, progress: Progress): Promise<void> {
  for (let repeat = 1; repeat <= repeats; repeat++) {
    for (const n of sizes) {
      const img = randomImage(n, n, 1)
      const split_share = results.cells.find((c) => c.size === n && c.threads === T)!.split_share
      const row: AdaptiveRow = { repeat, size: n, cpu_ms: 0, gpu_ms: 0, split_ms: 0, split_share,
        adaptive_ms: 0, mode: '', share: 0, learning_runs: 0, learning_ms: 0, runs: [] }
      const pictures: Uint8Array[] = []
      const alone = async (share: number) => {
        const { timed, last } = await block(img, n, share, T, TIMED_B)
        pictures.push(last)
        return ms(timed)
      }
      const adaptive = async () => {
        const runtime = new AdaptiveBlur(T)
        const t0 = performance.now()
        await runtime.calibrate(img, n, n, () => { row.learning_runs++ })
        row.learning_ms = performance.now() - t0
        for (let i = 0; i < ADAPTIVE_RUNS; i++) {
          const r = await runtime.run(img, n, n)
          row.runs.push({ share: r.gpuRows / n, ms: r.totalMs })
          if (i === ADAPTIVE_RUNS - 1) pictures.push(r.out)
          await breathe()
        }
        const last = row.runs.slice(-TIMED_B)
        row.adaptive_ms = median(last.map((r) => r.ms))
        row.share = median(last.map((r) => r.share))
        row.mode = runtime.mode
      }
      // The order changes with every repeat, so a laptop that slowly gets warm doesn't always hurt the same option.
      const options: [string, () => Promise<void>][] = [
        ['CPU only', async () => { row.cpu_ms = await alone(0) }],
        ['GPU only', async () => { row.gpu_ms = await alone(1) }],
        [`best split (${split_share * 100}% GPU)`, async () => { row.split_ms = await alone(split_share) }],
        ['adaptive', adaptive],
      ]
      for (let i = 0; i < options.length; i++) {
        const [name, run] = options[(i + repeat - 1) % options.length]
        progress.status(`Part B, repeat ${repeat} of ${repeats}: ${n} × ${n}, ${name}`)
        await breathe()
        await run()
      }
      results.wrongPictures += pictures.filter((p) => wrongPixels(p, pictures[0])).length
      results.adaptive.push(row)
      progress.draw(results)
    }
  }
}

async function partC(results: Results, sizes: number[], T: number, progress: Progress): Promise<void> {
  await initWasm()
  await initGpu()
  for (const n of sizes) {
    const img = randomImage(n, n, 1)
    const job = () => makeJob(img, new Uint8Array(img.length), n, n, 0, n)
    const cpu = async () => {
      const p = await blurWasm(job(), T)
      return { copy_in_ms: p.copyInMs, compute_ms: p.computeMs, copy_out_ms: p.copyOutMs }
    }
    const gpu = async () => {
      const p = await blurGpu(job(), true)
      return { copy_in_ms: p.uploadMs, compute_ms: p.shaderMs, copy_out_ms: p.readbackMs }
    }
    for (const [engine, run] of [['cpu', cpu], ['gpu', gpu]] as const) {
      progress.status(`Part C: ${n} × ${n}, steps of the ${engine.toUpperCase()}`)
      await breathe()
      await warmUp(run)
      for (let i = 1; i <= TIMED; i++) {
        results.steps.push({ size: n, engine, run: i, ...await run() })
        await breathe()
      }
    }
  }
  progress.draw(results)
}
