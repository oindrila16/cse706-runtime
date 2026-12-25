// Week seven: "overheads". Where does the time go in one multiply?
//
// For each size it times every step separately:
//   GPU:  buffers, upload, kernel (shader), readback          (matmulGpuPhased)
//   Wasm: copy in, start threads, wait for threads, copy out   (matmulWasmAsync phases)
//   Split: merging the two halves of C                         (matmulSplit mergeMs)
// plus the one-off costs (getting the GPU, loading Wasm), the cost of the adaptive
// controller's arithmetic, and the cost of its calibration runs.
//
// Then it fits   time = a + b x FLOPs   for each engine (normal, not step-by-step,
// timings): a = the fixed cost of one call, 1 / b = the engine's top speed.
// These numbers feed the when-to-split model (when.ts).
//
// Settings in the address: ?osizes=16,32,64,128,256,512,1024,2048 (the default).
import { log } from './log.ts'
import { randomMatrix } from './matrix.ts'
import { initWasm, matmulWasmAsync, maxThreads, wasmInitMs } from './mm-wasm.ts'
import { initGpu, matmulGpu, matmulGpuPhased } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { AdaptivePolicy, AdaptiveSplitter } from './adaptive.ts'
import { median, warmUp } from './steady.ts'

const TIMED = 10
const DEFAULT_SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048]

export type PhaseRow = {
  engine: string // 'gpu' | 'wasm-1t' | 'wasm-<T>t' | 'split-50'
  n: number
  run: number
  total_ms: number
  [phase: string]: number | string | null
}

export type Fit = { engine: string; a_ms: number; b_ms_per_gflop: number; gflops: number; r2: number; points: { n: number; ms: number }[] }

export const flops = (M: number, K: number, N: number) => 2 * M * K * N

// Fits ms = a + b * GFLOP by least squares, weighting each point by 1 / ms^2, so a
// 0.1 ms point counts as much as a 100 ms point (we care about relative error;
// without weights the biggest size would decide everything and `a` would be noise).
export function fitLine(points: { gflop: number; ms: number }[]): { a: number; b: number; r2: number } {
  let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0
  for (const p of points) {
    const w = 1 / (p.ms * p.ms)
    sw += w; sx += w * p.gflop; sy += w * p.ms; sxx += w * p.gflop * p.gflop; sxy += w * p.gflop * p.ms
  }
  const det = sw * sxx - sx * sx
  let b = det ? (sw * sxy - sx * sy) / det : 0
  let a = det ? (sy - b * sx) / sw : sy / sw
  if (a < 0) { // a fixed cost can't be negative: refit with a = 0
    a = 0
    b = sxy / sxx
  }
  // R^2 in the same weighted sense.
  const mean = sy / sw
  let ssr = 0, sst = 0
  for (const p of points) {
    const w = 1 / (p.ms * p.ms)
    ssr += w * (p.ms - (a + b * p.gflop)) ** 2
    sst += w * (p.ms - mean) ** 2
  }
  return { a, b, r2: sst ? 1 - ssr / sst : 1 }
}

function sizesFromUrl(): number[] {
  const list = (new URLSearchParams(location.search).get('osizes') ?? '').split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0)
  return list.length ? list : DEFAULT_SIZES
}

const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))
const f = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x >= 1 ? x.toFixed(2) : x.toFixed(3))

// ---- Does the GPU keep its speed when it is not used steadily? ----
// The same GPU-only multiply in three situations. shader_ms is the GPU's own clock, so it
// has no waiting or copying in it. If a pause alone slows the GPU, the cause is the GPU
// slowing down when idle; if only the CPU run does, the CPU and GPU get in each other's way.
export type GpuSpeedRow = { situation: string; n: number; total_ms: number; shader_ms: number | null }

async function gpuSpeedTest(T: number): Promise<GpuSpeedRow[]> {
  const n = Number(new URLSearchParams(location.search).get('gsize')) || 1024
  const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
  const gpu = () => matmulSplit(A, B, n, n, n, 1, T)
  const cpu = () => matmulSplit(A, B, n, n, n, 0, T)
  await warmUp(cpu)
  const cpuMs = (await cpu()).totalMs
  const situations: [string, () => Promise<unknown>][] = [
    ['back to back', async () => {}],
    [`after a ${Math.round(cpuMs)} ms pause`, () => new Promise((resolve) => setTimeout(resolve, cpuMs))],
    ['after a CPU-only run', cpu],
  ]
  const out: GpuSpeedRow[] = []
  log(`GPU speed test: the same GPU-only multiply at n = ${n} in three situations`)
  for (const [situation, before] of situations) {
    await warmUp(gpu)
    const total: number[] = [], shader: number[] = []
    for (let i = 0; i < 2 * TIMED; i++) {
      await before()
      const r = await gpu()
      if (i < TIMED) continue // the first half lets the GPU settle in this situation
      total.push(r.totalMs)
      if (r.gpuKernelMs !== null) shader.push(r.gpuKernelMs)
    }
    const row = { situation, n, total_ms: median(total), shader_ms: shader.length ? median(shader) : null }
    out.push(row)
    log(`  GPU ${situation}: ${f(row.total_ms)} ms in total, shader ${row.shader_ms === null ? '-' : f(row.shader_ms)} ms`)
  }
  return out
}

export async function runOverheadStudy(): Promise<{ info: Record<string, unknown>; rows: PhaseRow[]; fits: Fit[]; extras: Record<string, unknown> }> {
  await initWasm()
  const T = maxThreads()
  const sizes = sizesFromUrl()
  const rows: PhaseRow[] = []
  log(`Overhead study: sizes ${sizes.join(', ')}; warm-up until steady + ${TIMED} timed runs per engine and size.`)

  // ---- One-off costs ----
  const gpuSetup: number[] = []
  for (let i = 0; i < 3; i++) gpuSetup.push((await initGpu()).setupMs)
  log(`One-off: getting the GPU + compiling the shader ${f(median(gpuSetup))} ms (median of 3); loading Wasm + starting ${T} workers ${f(wasmInitMs())} ms.`)

  // ---- Step-by-step timings ----
  const engines: { name: string; run: (A: Float32Array, B: Float32Array, n: number) => Promise<Record<string, number | null>> }[] = [
    { name: 'gpu', run: async (A, B, n) => {
      const { phases: p } = await matmulGpuPhased(A, B, n, n, n)
      return { total_ms: p.totalMs, buffers_ms: p.buffersMs, upload_ms: p.uploadMs, kernel_ms: p.kernelMs, shader_ms: p.shaderMs, readback_ms: p.readbackMs }
    } },
    ...[...new Set([1, T])].map((t) => ({ name: `wasm-${t}t`, run: async (A: Float32Array, B: Float32Array, n: number) => {
      const t0 = performance.now()
      const r = await matmulWasmAsync(A, B, n, n, n, t)
      const total = performance.now() - t0
      return { total_ms: total, copy_in_ms: r.phases.copyInMs, start_ms: r.phases.startMs, wait_ms: r.phases.waitMs, copy_out_ms: r.phases.copyOutMs }
    } })),
    { name: 'split-50', run: async (A, B, n) => {
      const r = await matmulSplit(A, B, n, n, n, 0.5, T)
      return { total_ms: r.totalMs, merge_ms: r.mergeMs, gpu_own_ms: r.gpuOwnMs, cpu_own_ms: r.cpuOwnMs }
    } },
  ]
  // Normal (not step-by-step) timings, for the fit.
  const normal: { name: string; run: (A: Float32Array, B: Float32Array, n: number) => Promise<number> }[] = [
    { name: 'gpu', run: async (A, B, n) => { const t0 = performance.now(); await matmulGpu(A, B, n, n, n); return performance.now() - t0 } },
    ...[...new Set([1, T])].map((t) => ({ name: `wasm-${t}t`, run: async (A: Float32Array, B: Float32Array, n: number) => {
      const t0 = performance.now(); await matmulWasmAsync(A, B, n, n, n, t); return performance.now() - t0
    } })),
  ]

  const fitPoints: Record<string, { n: number; ms: number }[]> = {}
  for (const n of sizes) {
    const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
    const line: string[] = []
    for (const e of engines) {
      if (e.name === 'wasm-1t' && n > 1024) continue // too slow, adds nothing
      await warmUp(() => e.run(A, B, n))
      for (let i = 1; i <= TIMED; i++) {
        const r = await e.run(A, B, n)
        rows.push({ engine: e.name, n, run: i, ...r } as PhaseRow)
        await breathe()
      }
    }
    for (const e of normal) {
      if (e.name === 'wasm-1t' && n > 1024) continue
      await warmUp(() => e.run(A, B, n))
      const times: number[] = []
      for (let i = 0; i < TIMED; i++) { times.push(await e.run(A, B, n)); await breathe() }
      ;(fitPoints[e.name] ??= []).push({ n, ms: median(times) })
      line.push(`${e.name} ${f(median(times))} ms`)
    }
    // What share of the GPU's time is the shader itself?
    const g = rows.filter((r) => r.engine === 'gpu' && r.n === n)
    const work = median(g.map((r) => r.kernel_ms as number)) / median(g.map((r) => r.total_ms))
    const w = rows.filter((r) => r.engine === `wasm-${T}t` && r.n === n)
    const wWork = median(w.map((r) => r.wait_ms as number)) / median(w.map((r) => r.total_ms))
    log(`  n = ${String(n).padStart(4)}: ${line.join(', ')} | useful work: GPU ${(work * 100).toFixed(0)}%, Wasm ${(wWork * 100).toFixed(0)}% of the time`)
  }

  // ---- Fixed cost + speed for each engine ----
  const fits: Fit[] = Object.entries(fitPoints).map(([engine, pts]) => {
    const { a, b, r2 } = fitLine(pts.map((p) => ({ gflop: flops(p.n, p.n, p.n) / 1e9, ms: p.ms })))
    return { engine, a_ms: a, b_ms_per_gflop: b, gflops: b > 0 ? 1000 / b : Infinity, r2, points: pts }
  })
  log('Fit: time = fixed cost + work / speed')
  for (const fit of fits) log(`  ${fit.engine.padEnd(8)} fixed cost ${f(fit.a_ms)} ms per call, top speed ${f(fit.gflops)} GFLOP/s (R² ${fit.r2.toFixed(3)})`)

  // ---- The adaptive runtime's own costs ----
  // 1. The controller's arithmetic, per run.
  const p = new AdaptivePolicy()
  p.calibrate(10, 8, { gpuRows: 512, cpuRows: 512, gpuDoneMs: 5, cpuDoneMs: 6 })
  const loops = 100000
  const tc = performance.now()
  for (let i = 0; i < loops; i++) {
    const s = p.nextShare()
    p.record(s, { gpuRows: Math.round(1024 * s), cpuRows: 1024 - Math.round(1024 * s), gpuDoneMs: 5 + (i % 7) * 0.1, cpuDoneMs: 6 - (i % 5) * 0.1, totalMs: 6 })
  }
  const controllerUs = ((performance.now() - tc) / loops) * 1000
  log(`Adaptive controller: ${controllerUs.toFixed(2)} µs of arithmetic per run (negligible next to any multiply).`)

  // 2. Calibration: how many "best single engine" runs is it worth?
  const calibration: { n: number; calibration_ms: number; best_single_ms: number; runs_worth: number }[] = []
  for (const n of sizes.filter((x) => x >= 128)) {
    const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
    const sp = new AdaptiveSplitter(T)
    const t0 = performance.now()
    await sp.calibrate(A, B, n, n, n)
    const calMs = performance.now() - t0
    const best = Math.min(...['gpu', `wasm-${T}t`].map((e) => fitPoints[e]?.find((x) => x.n === n)?.ms ?? Infinity))
    calibration.push({ n, calibration_ms: calMs, best_single_ms: best, runs_worth: calMs / best })
    log(`  calibration at n = ${n}: ${f(calMs)} ms = the time of ${f(calMs / best)} runs on the best single engine`)
  }

  const gpuSpeed = await gpuSpeedTest(T)

  // 3. Bytes copied per run, from the code (not measured): A and B go into Wasm memory
  //    AND to the GPU; C comes back from the GPU, out of Wasm, and is merged.
  const bytes = sizes.map((n) => ({ n, upload_mb: (2 * n * n * 4 * 2) / 1e6, download_mb: (n * n * 4 * 2) / 1e6 }))

  const info = { date: new Date().toISOString(), userAgent: navigator.userAgent, cpuThreads: T, warmupRuns: 'until steady', timedRuns: TIMED, sizes }
  const extras = { gpuSetupMs: gpuSetup, wasmInitMs: wasmInitMs(), controllerUsPerRun: controllerUs, calibration, bytes, gpuSpeed }
  log('Overhead study done.')
  return { info, rows, fits, extras }
}
