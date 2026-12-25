// Week four checks.
// Part A feeds the controller made-up timings, so we know the right answer
//        exactly and can test that it gets there without bouncing around.
// Part B runs the real adaptive split and checks every answer against the
//        TypeScript reference, while the share keeps changing.
import { log } from './log.ts'
import { randomMatrix, matmulTS, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { gpuRowsFor } from './split.ts'
import { SplitController, AdaptivePolicy, AdaptiveSplitter, type ControllerOptions } from './adaptive.ts'

// ---------------------------------------------------------------------------
// Part A: a pretend computer. Each side takes rows / speed milliseconds,
// times a random wobble of up to +-`noise` (0.1 = 10%), like real timings.

function makeRandom(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296 // 0 <= x < 1
  }
}

// gpuStartMs / cpuStartMs: a fixed cost per run on that side, however few rows it gets.
type Sim = { M: number; gpuSpeed: number; cpuSpeed: number; noise: number; rand: () => number
             gpuStartMs?: number; cpuStartMs?: number }

function simulate(sim: Sim, share: number) {
  const gpuRows = gpuRowsFor(sim.M, share)
  const cpuRows = sim.M - gpuRows
  const wobble = () => 1 + sim.noise * (2 * sim.rand() - 1)
  const gpuDoneMs = gpuRows > 0 ? ((sim.gpuStartMs ?? 0) + gpuRows / sim.gpuSpeed) * wobble() : null
  const cpuDoneMs = cpuRows > 0 ? ((sim.cpuStartMs ?? 0) + cpuRows / sim.cpuSpeed) * wobble() : null
  return { gpuRows, cpuRows, gpuDoneMs, cpuDoneMs, totalMs: Math.max(gpuDoneMs ?? 0, cpuDoneMs ?? 0) }
}

// Feeds the controller `runs` made-up runs. Returns the share after each one.
function drive(c: SplitController, sim: Sim, runs: number): number[] {
  const shares: number[] = []
  for (let i = 0; i < runs; i++) {
    shares.push(c.update(simulate(sim, c.share)))
  }
  return shares
}

const spread = (xs: number[]) => Math.max(...xs) - Math.min(...xs)
const pct = (x: number) => `${(x * 100).toFixed(1)}%`

function runControllerCheck(): boolean {
  let ok = true
  const report = (pass: boolean, text: string) => {
    log(`  ${pass ? 'OK   ' : 'WRONG'} ${text}`)
    if (!pass) ok = false
  }

  // 1. GPU 3x faster than CPU: the ideal GPU share is 3 / (3 + 1) = 75%.
  {
    const sim: Sim = { M: 1024, gpuSpeed: 3, cpuSpeed: 1, noise: 0.05, rand: makeRandom(1) }
    const c = new SplitController()
    const afterCal = c.calibrate(simulate(sim, c.share))
    const last = drive(c, sim, 20).slice(-10)
    const pass = last.every((s) => Math.abs(s - 0.75) < 0.03)
    report(pass, `GPU 3x faster: calibration -> ${pct(afterCal)}, last 10 runs ${pct(Math.min(...last))} to ${pct(Math.max(...last))} (ideal 75%)`)
  }

  // 2. CPU 20x faster than GPU (like the cloud's software GPU): ideal 1 / 21 = 4.8%.
  {
    const sim: Sim = { M: 1024, gpuSpeed: 1, cpuSpeed: 20, noise: 0.05, rand: makeRandom(2) }
    const c = new SplitController()
    c.calibrate(simulate(sim, c.share))
    const last = drive(c, sim, 20).slice(-10)
    const pass = last.every((s) => Math.abs(s - 1 / 21) < 0.02)
    report(pass, `CPU 20x faster: last 10 runs ${pct(Math.min(...last))} to ${pct(Math.max(...last))} (ideal 4.8%)`)
  }

  // 3. Conditions change halfway: the CPU gets 3x slower (say, another app
  //    starts using it). Ideal moves from 75% to 9 / (9 + 1) = 90%.
  {
    const sim: Sim = { M: 1024, gpuSpeed: 3, cpuSpeed: 1, noise: 0.05, rand: makeRandom(3) }
    const c = new SplitController()
    c.calibrate(simulate(sim, c.share))
    drive(c, sim, 20)
    sim.cpuSpeed = 1 / 3
    const after = drive(c, sim, 20)
    const settledAt = after.findIndex((_, i) => after.slice(i).every((x) => Math.abs(x - 0.9) < 0.03))
    const pass = settledAt >= 0 && settledAt < 15
    report(pass, `CPU slows down 3x: share moves 75% -> 90%, settled within ${settledAt + 1} runs (limit 15)`)
  }

  // 4. Smoothing stops bouncing. With 20% noise, compare our controller with
  //    a "jumpy" one that trusts every single measurement completely.
  {
    const jumpy: Partial<ControllerOptions> = { smoothing: 1, maxStep: 1, deadBand: 0 }
    const simA: Sim = { M: 1024, gpuSpeed: 3, cpuSpeed: 1, noise: 0.2, rand: makeRandom(4) }
    const simB: Sim = { ...simA, rand: makeRandom(4) }
    const smooth = new SplitController()
    const raw = new SplitController(jumpy)
    smooth.calibrate(simulate(simA, smooth.share))
    raw.calibrate(simulate(simB, raw.share))
    const a = spread(drive(smooth, simA, 30).slice(-20))
    const b = spread(drive(raw, simB, 30).slice(-20))
    const pass = a < 0.05 && a < b / 2
    report(pass, `20% noise: smoothed share moves within ${pct(a)}, jumpy share within ${pct(b)}`)
  }

  // 5. Splitting doesn't pay: the GPU needs 20 ms just to get going, while the
  //    CPU does all 256 rows in about 5 ms. The policy should settle on CPU only,
  //    trying a split now and then (every 10th run) in case things change.
  {
    const sim: Sim = { M: 256, gpuSpeed: 20, cpuSpeed: 50, gpuStartMs: 20, cpuStartMs: 0.2, noise: 0.05, rand: makeRandom(5) }
    const p = new AdaptivePolicy()
    p.calibrate(simulate(sim, 0).totalMs, simulate(sim, 1).totalMs, simulate(sim, p.controller.opts.startShare))
    const used: number[] = []
    for (let i = 0; i < 30; i++) {
      const share = p.nextShare()
      used.push(share)
      p.record(share, simulate(sim, share))
    }
    const last = used.slice(-10)
    const cpuOnly = last.filter((s) => s === 0).length
    const pass = p.mode === 'cpu-only' && cpuOnly >= 9
    report(pass, `GPU slow to start: ends in mode ${p.mode}, ${cpuOnly} of the last 10 runs CPU only`)
  }

  // 6. The same, but the GPU starts quickly and is 4x faster: the policy should
  //    keep splitting, with the share near 4 / (4 + 1) = 80%.
  {
    const sim: Sim = { M: 1024, gpuSpeed: 40, cpuSpeed: 10, gpuStartMs: 0.5, cpuStartMs: 0.2, noise: 0.05, rand: makeRandom(6) }
    const p = new AdaptivePolicy()
    p.calibrate(simulate(sim, 0).totalMs, simulate(sim, 1).totalMs, simulate(sim, p.controller.opts.startShare))
    for (let i = 0; i < 30; i++) {
      const share = p.nextShare()
      p.record(share, simulate(sim, share))
    }
    const pass = p.mode === 'split' && Math.abs(p.controller.share - 0.8) < 0.03
    report(pass, `GPU fast to start: ends in mode ${p.mode} at GPU share ${pct(p.controller.share)}`)
  }
  return ok
}

// ---------------------------------------------------------------------------
// Part B: the real adaptive split gives right answers while the share changes.

const testSizes: [number, number, number][] = [
  [1, 1, 1],
  [3, 5, 7],
  [17, 33, 9],
  [64, 64, 64],
  [100, 37, 250],
  [129, 65, 31],
  [256, 256, 256],
]
const RUNS_PER_SIZE = 5

async function runRealCheck(): Promise<boolean> {
  await initWasm()
  await initGpu()
  const T = maxThreads()
  let failures = 0
  let total = 0
  for (const [M, K, N] of testSizes) {
    const A = randomMatrix(M, K, 5)
    const B = randomMatrix(K, N, 6)
    const expected = matmulTS(A, B, M, K, N)
    const splitter = new AdaptiveSplitter(T)
    const steps = [await splitter.calibrate(A, B, M, K, N, 1)]
    for (let i = 0; i < RUNS_PER_SIZE; i++) steps.push(await splitter.run(A, B, M, K, N))
    const used = new Set<number>()
    let wrong = 0
    for (const s of steps) {
      total++
      used.add(s.gpuRows)
      if (!compare(s.C, expected, K).ok) { failures++; wrong++ }
    }
    log(`  ${M}x${K} times ${K}x${N}: ${steps.length} runs, GPU rows used: ${[...used].join(', ')}, ` +
        `${wrong === 0 ? 'all OK' : `${wrong} WRONG`}`)
  }
  log(failures === 0
    ? `Adaptive check PASSED (${total} of ${total} adaptive results match the reference)`
    : `Adaptive check FAILED: ${failures} of ${total} adaptive results are wrong`)
  return failures === 0
}

export async function runAdaptiveCheck(): Promise<boolean> {
  log('Part A: the controller with made-up timings')
  const a = runControllerCheck()
  log(a ? 'Controller check PASSED (6 of 6)' : 'Controller check FAILED')
  log('Part B: the real adaptive split')
  const b = await runRealCheck()
  return a && b
}
