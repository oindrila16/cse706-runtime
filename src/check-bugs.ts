// Week seven: "check bug". One button runs every bug test and saves the results.
//
// Part A (no GPU or Wasm needed, takes a moment)
//   1. Regression tests: one test per bug fixed this week, so it can't come back.
//   2. Policy tests built from the first real-GPU results (1024 and 2048).
// Part B (real Wasm and GPU)
//   3. Fuzz test: hundreds of random sizes, shares and thread counts vs the reference.
//   4. Special values: zeros, overflow to infinity, NaN, and very tiny numbers.
//   5. Split seam: the last GPU row and the first CPU row, for every share.
//   6. Faults: two jobs at once, Wasm out of memory, GPU lost.
//   7. Stress and leak test: many runs in a row, checking Wasm memory stays flat.
//
// Settings in the address: ?fuzz=300&stress=300 (defaults). Use bigger numbers for
// the report run, for example ?fuzz=1000&stress=1000.
import { log } from './log.ts'
import { randomMatrix, matmulTS, compare } from './matrix.ts'
import { initWasm, matmulWasm, matmulWasmAsync, maxThreads, probeHeapTop } from './mm-wasm.ts'
import { initGpu, matmulGpu, gpuReady, loseGpuForTest } from './mm-gpu.ts'
import { matmulSplit, gpuRowsFor } from './split.ts'
import { AdaptivePolicy, calibrationSteps } from './adaptive.ts'
import { OldPolicy, type OldPolicyOptions } from './old-policy.ts'
import { median } from './steady.ts'

export type BugTest = {
  part: string      // which group it belongs to
  name: string      // what it checks
  cases: number     // how many cases ran
  failures: number  // how many went wrong
  note: string      // the interesting number or finding
}

let results: BugTest[] = []
function record(part: string, name: string, cases: number, failures: number, note = ''): void {
  results.push({ part, name, cases, failures, note })
  log(`  ${failures === 0 ? 'OK   ' : 'WRONG'} ${name}: ${cases - failures} of ${cases} passed${note ? `. ${note}` : ''}`)
}

function makeRandom(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const intParam = (name: string, fallback: number) => {
  const v = Number(new URLSearchParams(location.search).get(name))
  return Number.isInteger(v) && v > 0 ? v : fallback
}

// ---------------------------------------------------------------------------
// Part A1: regression tests, one per bug.

function regressionTests(): void {
  log('Part A1: one test per bug fixed this week')

  // Bug 1: compare() missed a NaN unless it was the last number.
  {
    const one = (got: number[], exp: number[]) => compare(new Float32Array(got), new Float32Array(exp), 4).ok
    const cases: [number[], number[], boolean][] = [
      [[NaN, 1], [1, 1], false],        // the old code said OK here
      [[1, NaN, 1], [1, 1, 1], false],  // and here
      [[1, NaN], [1, 1], false],
      [[Infinity, 1], [Infinity, 1], true],
      [[Infinity, 1], [1, 1], false],
      [[-Infinity], [Infinity], false],
      [[NaN], [NaN], true],
      [[1, 2], [1, 2], true],
    ]
    const bad = cases.filter(([g, e, want]) => one(g, e) !== want).length
    record('regression', 'Bug 1: compare() catches NaN anywhere', cases.length, bad)
  }

  // Bug 2: a share between 0 and 1 must give both sides at least one row.
  {
    let n = 0, bad = 0
    for (let M = 2; M <= 64; M++) {
      for (const s of [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]) {
        n++
        const g = gpuRowsFor(M, s)
        if (g < 1 || g > M - 1) bad++
      }
    }
    const edges = gpuRowsFor(32, 0) === 0 && gpuRowsFor(32, 1) === 32
    record('regression', 'Bug 2: tiny/huge shares keep both sides busy', n + 1, bad + (edges ? 0 : 1),
      `share 1% of 32 rows -> ${gpuRowsFor(32, 0.01)} GPU row (was 0)`)
  }
}

// ---------------------------------------------------------------------------
// Part A2: the adaptive policy on a pretend computer that behaves like the real
// MacBook results. Each "engine" takes a fixed time plus a random wobble.

type Fake = { cpuOnly: number; gpuOnly: number; split: (share: number) => number; noise: number; rand: () => number }

function fakeRun(f: Fake, M: number, share: number) {
  const w = () => 1 + f.noise * (2 * f.rand() - 1)
  const gpuRows = share <= 0 ? 0 : share >= 1 ? M : Math.round(M * share)
  const cpuRows = M - gpuRows
  const totalMs = (share <= 0 ? f.cpuOnly : share >= 1 ? f.gpuOnly : f.split(share)) * w()
  // Split runs: report both sides as finishing near the end, like the real data.
  return { gpuRows, cpuRows, totalMs, gpuDoneMs: gpuRows ? totalMs * 0.95 : null, cpuDoneMs: cpuRows ? totalMs * 0.97 : null }
}

// Runs a policy for `runs` runs. calGpu / calCpu: what the (one-off) calibration measured.
// `old`: use the old policy with these settings instead of the current one.
function drivePolicy(f: Fake, M: number, runs: number, calCpu: number, calGpu: number, old?: Partial<OldPolicyOptions>) {
  const p = old ? new OldPolicy({}, old) : new AdaptivePolicy()
  p.calibrate(calCpu, calGpu, fakeRun(f, M, 0.5))
  const used: { share: number; ms: number; mode: string }[] = []
  for (let i = 0; i < runs; i++) {
    const share = p.nextShare()
    const r = fakeRun(f, M, share)
    used.push({ share, ms: r.totalMs, mode: p.mode })
    p.record(share, r)
  }
  return { p, used }
}

function policyTests(): void {
  log('Part A2: adaptive policy, on a pretend computer that copies the real 1024 and 2048 results')

  // The 1024 case: CPU only 18.3 ms, GPU only 6.5 ms, every split about 10 ms
  // (running both at once slows each side down). Calibration happened to time GPU
  // only at 12 ms once. The old policy never looked again and split for ever.
  {
    const f: Fake = { cpuOnly: 18.3, gpuOnly: 6.5, split: () => 10, noise: 0.05, rand: makeRandom(11) }
    const old = drivePolicy(f, 1024, 200, 18.3, 12, { endCheckEvery: Infinity })
    f.rand = makeRandom(11)
    const now = drivePolicy(f, 1024, 200, 18.3, 12)
    const switchedAt = now.used.findIndex((u) => u.mode === 'gpu-only')
    const avg = (u: { ms: number }[]) => u.reduce((s, x) => s + x.ms, 0) / u.length
    const pass = now.p.mode === 'gpu-only' && old.p.mode === 'split'
    record('policy', 'Real 1024 case: a slow calibration run no longer traps the runtime in split mode', 1, pass ? 0 : 1,
      `old policy: still ${old.p.mode} after 200 runs (avg ${avg(old.used.slice(-20)).toFixed(1)} ms); ` +
      `new: ${now.p.mode} from run ${switchedAt + 1} (avg ${avg(now.used.slice(-20)).toFixed(1)} ms over the last 20)`)
  }

  // The 2048 case: GPU only ~50 ms, a split probe ~150 ms. The old policy probed
  // every 10th run for ever; the new one waits longer after each probe that loses.
  {
    const f: Fake = { cpuOnly: 137, gpuOnly: 50, split: () => 150, noise: 0.05, rand: makeRandom(12) }
    const old = drivePolicy(f, 2048, 200, 137, 41, { maxProbeEvery: 10 })
    f.rand = makeRandom(12)
    const now = drivePolicy(f, 2048, 200, 137, 41)
    const probes = (u: { share: number; mode: string }[]) => u.filter((x) => x.mode !== 'split' && x.share > 0 && x.share < 1).length
    const extra = (u: { ms: number }[]) => u.reduce((s, x) => s + x.ms, 0) - u.length * 50
    const pass = probes(now.used) * 2 <= probes(old.used) && now.p.mode === 'gpu-only'
    record('policy', 'Real 2048 case: fewer costly probes once GPU only is clearly best', 1, pass ? 0 : 1,
      `probes in 200 runs: old ${probes(old.used)}, new ${probes(now.used)}; ` +
      `time lost vs always GPU only: old ${(extra(old.used) / 1000).toFixed(2)} s, new ${(extra(now.used) / 1000).toFixed(2)} s`)
  }

  // Bug 10: the GPU changes speed. In the week five files, GPU only at 1024 took 6.3 ms when
  // GPU runs followed each other but 15 to 22 ms for a single one between split runs, and it
  // needed about ten GPU-only runs to recover. The pretend GPU below does the same: `slow`
  // is 1 at full speed and up to 3.2 after other work. In some tries it also stays slow
  // for 8 GPU-only runs, or for 0.3 s of them, before it speeds up, as on the real page.
  {
    const run = (seed: number, useOld: boolean) => {
      const rand = makeRandom(seed)
      let slow = 3.2, inARow = 0, busyMs = 0
      const kind = seed % 3 // 0: speeds up at once, 1: after 8 runs, 2: after 300 ms
      const go = (share: number) => {
        const w = 1 + 0.05 * (2 * rand() - 1)
        const gpuRows = Math.round(1024 * share), cpuRows = 1024 - gpuRows
        const gpuDoneMs = gpuRows ? (2 + 4.3 * share * slow) * w : null
        const cpuDoneMs = cpuRows ? (0.3 + 18 * (1 - share)) * w : null
        inARow = share === 1 ? inARow + 1 : 0
        busyMs = share === 1 ? busyMs + (gpuDoneMs ?? 0) : 0
        if (share < 1) slow += (3.2 - slow) * (share === 0 ? 0.8 : 0.4)
        else if (kind === 0 || (kind === 1 && inARow > 8) || (kind === 2 && busyMs > 300)) slow = 1 + (slow - 1) * 0.78
        return { gpuRows, cpuRows, gpuDoneMs, cpuDoneMs, totalMs: Math.max(gpuDoneMs ?? 0, cpuDoneMs ?? 0) }
      }
      let p: OldPolicy | AdaptivePolicy
      if (useOld) { // the old calibration took turns: CPU, GPU, CPU, GPU, CPU, GPU
        p = new OldPolicy()
        const cpu: number[] = [], gpu: number[] = []
        for (let i = 0; i < 3; i++) { cpu.push(go(0).totalMs); gpu.push(go(1).totalMs) }
        p.calibrate(median(cpu), median(gpu), go(0.5))
      } else {
        const now = p = new AdaptivePolicy()
        const steps = calibrationSteps(now)
        let step = steps.next()
        while (!step.done) step = steps.next(go(step.value))
      }
      const first = p.mode // the choice right after calibration
      const used: number[] = []
      for (let i = 0; i < 200; i++) { const s = p.nextShare(); const r = go(s); used.push(r.totalMs); p.record(s, r) }
      return { first, mode: p.mode, ms: used.reduce((a, b) => a + b, 0) / used.length }
    }
    const seeds = Array.from({ length: 20 }, (_, i) => i + 1)
    const old = seeds.map((s) => run(s, true)), now = seeds.map((s) => run(s, false))
    const right = (r: { first: string; mode: string }[]) => r.filter((x) => x.first === 'gpu-only' && x.mode === 'gpu-only').length
    const avg = (r: { ms: number }[]) => (r.reduce((a, x) => a + x.ms, 0) / r.length).toFixed(1)
    record('policy', 'Bug 10: a GPU that slows down after other work no longer misleads the runtime', seeds.length, seeds.length - right(now),
      `GPU only is best here (6.3 ms): the old policy chose it at once and stayed in ${right(old)} of ${seeds.length} tries (avg ${avg(old)} ms a run), the new one in ${right(now)} (avg ${avg(now)} ms, trials included)`)
  }

  // A split that really is best must still be found and kept (the 512 case:
  // CPU 2.5, GPU 4.3, a 40% split 2.2 ms).
  {
    const f: Fake = { cpuOnly: 2.54, gpuOnly: 4.3, split: (s) => 2.2 + 3 * Math.abs(s - 0.4), noise: 0.05, rand: makeRandom(13) }
    const now = drivePolicy(f, 512, 60, 2.54, 4.3)
    const checks = now.used.filter((x) => x.mode === 'split' && (x.share === 0 || x.share === 1)).length
    record('policy', 'Real 512 case: a split that is best is kept', 1, now.p.mode === 'split' ? 0 : 1,
      `ends in ${now.p.mode} at ${(now.p.controller.share * 100).toFixed(0)}% GPU; ${checks} runs spent on trials in 60`)
  }

  // Very small matrices: 3 rows. Nothing should crash and every share must be valid.
  {
    let bad = 0
    const f: Fake = { cpuOnly: 0.01, gpuOnly: 0.3, split: () => 0.3, noise: 0.2, rand: makeRandom(14) }
    const { used } = drivePolicy(f, 3, 50, 0.01, 0.3)
    for (const u of used) if (!(u.share >= 0 && u.share <= 1) || Number.isNaN(u.share)) bad++
    record('policy', 'Tiny 3-row matrix: the policy stays sane', used.length, bad)
  }
}

// ---------------------------------------------------------------------------
// Part B3: fuzz test.

async function fuzzTest(count: number, T: number): Promise<void> {
  log(`Part B3: fuzz test, ${count} random cases (sizes 1 to 200, any share, 1 to ${T} threads)`)
  const rand = makeRandom(706)
  const pick = <X>(xs: X[]) => xs[Math.floor(rand() * xs.length)]
  let bad = 0
  const failures: string[] = []
  let worst = 0
  for (let i = 0; i < count; i++) {
    const big = rand() < 0.15
    const M = 1 + Math.floor(rand() * (big ? 200 : 64))
    const K = 1 + Math.floor(rand() * (big ? 200 : 64))
    const N = 1 + Math.floor(rand() * (big ? 200 : 64))
    const share = pick([0, 1, 0.01, 0.99, 0.5, rand()])
    const threads = 1 + Math.floor(rand() * T)
    const A = randomMatrix(M, K, 1000 + i)
    const B = randomMatrix(K, N, 5000 + i)
    const r = await matmulSplit(A, B, M, K, N, share, threads)
    const c = compare(r.C, matmulTS(A, B, M, K, N), K)
    worst = Math.max(worst, c.maxError / c.tolerance)
    if (!c.ok) { bad++; if (failures.length < 5) failures.push(`${M}x${K}x${N} share ${share.toFixed(2)} threads ${threads}`) }
  }
  record('fuzz', 'Random sizes, shares and thread counts vs the reference', count, bad,
    `worst error was ${(worst * 100).toFixed(1)}% of the allowed tolerance${failures.length ? `; failed: ${failures.join('; ')}` : ''}`)
}

// ---------------------------------------------------------------------------
// Part B4: special values. Each engine must agree with the reference on what
// happens to zeros, overflow, NaN and tiny ("denormal") numbers.

async function specialValueTests(T: number): Promise<void> {
  log('Part B4: special values (each case on Wasm, GPU and a 50/50 split)')
  const n = 24
  const fill = (v: number) => new Float32Array(n * n).fill(v)
  const cases: { name: string; A: Float32Array; B: Float32Array }[] = [
    { name: 'all zeros', A: fill(0), B: randomMatrix(n, n, 1) },
    { name: 'overflow (1e20 x 1e20 = infinity)', A: fill(1e20), B: fill(1e20) },
    { name: 'one NaN in A', A: (() => { const a = randomMatrix(n, n, 2); a[5] = NaN; return a })(), B: randomMatrix(n, n, 3) },
    { name: 'infinity x 0 = NaN', A: (() => { const a = fill(0); a[0] = Infinity; return a })(), B: fill(0) },
    { name: 'tiny numbers (1e-20 x 1e-20, denormal)', A: fill(1e-20), B: fill(1e-20) },
  ]
  const engines: [string, (A: Float32Array, B: Float32Array) => Promise<Float32Array>][] = [
    ['Wasm', async (A, B) => matmulWasm(A, B, n, n, n, T).C],
    ['GPU', async (A, B) => (await matmulGpu(A, B, n, n, n)).C],
    ['split', async (A, B) => (await matmulSplit(A, B, n, n, n, 0.5, T)).C],
  ]
  let total = 0, bad = 0
  const notes: string[] = []
  for (const c of cases) {
    const ref = matmulTS(c.A, c.B, n, n, n)
    const parts: string[] = []
    for (const [name, run] of engines) {
      const got = await run(c.A, c.B)
      total++
      const ok = compare(got, ref, n).ok
      if (!ok) bad++
      let detail = ''
      if (c.name.startsWith('tiny')) {
        // Within tolerance either way. But is the tiny result kept, or "flushed" to 0?
        const flushed = got[0] === 0 && ref[0] !== 0
        detail = flushed ? ' (flushes tiny numbers to 0)' : ' (keeps tiny numbers)'
        if (flushed) notes.push(`${name} flushes denormal numbers to zero`)
      }
      parts.push(`${name} ${ok ? 'OK' : 'WRONG'}${detail}`)
    }
    log(`    ${c.name}: ${parts.join(', ')}`)
  }
  record('special', 'Zeros, overflow, NaN, infinity x 0 and tiny numbers agree with the reference', total, bad,
    notes.length ? notes.join('; ') : 'no engine flushes tiny numbers to zero')
}

// ---------------------------------------------------------------------------
// Part B5: the seam between the GPU's rows and the CPU's rows.

async function seamTests(T: number): Promise<void> {
  log('Part B5: split seam (last GPU row and first CPU row) for every share')
  const shares = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
  let total = 0, bad = 0
  for (const [M, K, N] of [[2, 5, 3], [3, 3, 3], [17, 33, 9], [64, 64, 64], [129, 65, 31]]) {
    const A = randomMatrix(M, K, 21), B = randomMatrix(K, N, 22)
    const ref = matmulTS(A, B, M, K, N)
    for (const s of shares) {
      const r = await matmulSplit(A, B, M, K, N, s, T)
      for (const row of [r.gpuRows - 1, r.gpuRows]) {
        if (row < 0 || row >= M) continue
        total++
        const got = r.C.subarray(row * N, row * N + N), exp = ref.subarray(row * N, row * N + N)
        if (!compare(got, exp, K).ok) bad++
      }
    }
  }
  record('seam', 'Rows on both sides of the GPU/CPU seam are right', total, bad)
}

// ---------------------------------------------------------------------------
// Part B6: faults. Each must give a clear error or a clean fallback, never a wrong answer.

async function faultTests(T: number): Promise<void> {
  log('Part B6: faults')
  const n = 64
  const A = randomMatrix(n, n, 31), B = randomMatrix(n, n, 32)
  const ref = matmulTS(A, B, n, n, n)

  // Two GPU jobs at once (bug 4).
  {
    const first = matmulGpu(A, B, n, n, n)
    let msg = ''
    try { await matmulGpu(A, B, n, n, n) } catch (e) { msg = String(e) }
    const ok = compare((await first).C, ref, n).ok
    record('fault', 'Two GPU jobs at once: the second gets a clear error', 1, msg.includes('already running') && ok ? 0 : 1, msg ? `"${msg.replace(/^Error: /, '')}"` : 'no error!')
  }

  // Two Wasm jobs at once (bug 5).
  {
    const first = matmulWasmAsync(A, B, n, n, n, T)
    let msg = ''
    try { await matmulWasmAsync(A, B, n, n, n, T) } catch (e) { msg = String(e) }
    const ok = compare((await first).C, ref, n).ok
    record('fault', 'Two Wasm jobs at once: the second gets a clear error', 1, msg.includes('already running') && ok ? 0 : 1, msg ? `"${msg.replace(/^Error: /, '')}"` : 'no error!')
  }

  // Wasm out of memory (bugs 6 and 8): 3 matrices of 5000 x 5000 floats = 300 MB, more than
  // the 256 MB Wasm has. We want a clear error, no leak, and Wasm still working after.
  {
    const before = probeHeapTop()
    const big = 5000
    const huge = new Float32Array(big * big)
    let msg = ''
    try { matmulWasm(huge, huge, big, big, big, T) } catch (e) { msg = String(e) }
    const after = probeHeapTop()
    const still = compare(matmulWasm(A, B, n, n, n, T).C, ref, n).ok
    const pass = msg.includes('out of memory') && after <= before + 1024 * 1024 && still
    record('fault', 'Wasm out of memory: clear error, nothing leaked, still works after', 1, pass ? 0 : 1,
      `${msg ? `"${msg.replace(/^Error: /, '')}"` : 'no error!'}; small block address before ${before}, after ${after}`)
  }

  // GPU lost (bug 7). The split should fall back to the CPU, then initGpu() should recover.
  {
    loseGpuForTest()
    for (let i = 0; i < 50 && gpuReady(); i++) await sleep(20) // the "lost" news arrives a moment later
    const lostSeen = !gpuReady()
    const r = await matmulSplit(A, B, n, n, n, 0.5, T)
    const fallbackOk = r.fallback && r.gpuRows === 0 && compare(r.C, ref, n).ok
    await initGpu()
    const back = gpuReady() && compare((await matmulGpu(A, B, n, n, n)).C, ref, n).ok
    record('fault', 'GPU lost: the CPU takes over, then the GPU comes back', 3, [lostSeen, fallbackOk, back].filter((x) => !x).length,
      `lost noticed: ${lostSeen ? 'yes' : 'NO'}, CPU fallback right: ${fallbackOk ? 'yes' : 'NO'}, GPU back after initGpu: ${back ? 'yes' : 'NO'}`)
  }
}

// ---------------------------------------------------------------------------
// Part B7: stress and leak test.

async function stressTest(count: number, T: number): Promise<void> {
  log(`Part B7: stress test, ${count} split runs in a row with changing sizes and shares`)
  const rand = makeRandom(77)
  const before = probeHeapTop()
  let bad = 0
  const t0 = performance.now()
  for (let i = 0; i < count; i++) {
    const n = 16 + Math.floor(rand() * 240)
    const share = [0, 1, rand()][i % 3]
    const A = randomMatrix(n, n, i), B = randomMatrix(n, n, i + 1)
    const r = await matmulSplit(A, B, n, n, n, share, T)
    // Checking every run against the slow reference would take too long; check every 25th.
    if (i % 25 === 0 && !compare(r.C, matmulTS(A, B, n, n, n), n).ok) bad++
    if (i % 100 === 99) log(`    ${i + 1} runs done`)
  }
  const after = probeHeapTop()
  const grew = after - before
  record('stress', 'Many runs in a row: right answers, Wasm memory stays flat', Math.ceil(count / 25) + 1, bad + (grew > 1024 * 1024 ? 1 : 0),
    `${count} runs in ${((performance.now() - t0) / 1000).toFixed(1)} s; small block address moved by ${grew} bytes (limit 1 MB)`)
}

// ---------------------------------------------------------------------------

export async function runBugChecks(): Promise<{ ok: boolean; info: Record<string, unknown>; tests: BugTest[] }> {
  results = []
  const fuzz = intParam('fuzz', 300), stress = intParam('stress', 300)
  const t0 = performance.now()
  log('Week seven: bug checks')
  regressionTests()
  policyTests()
  await initWasm()
  await initGpu()
  const T = maxThreads()
  await fuzzTest(fuzz, T)
  await specialValueTests(T)
  await seamTests(T)
  await faultTests(T)
  await stressTest(stress, T)

  const cases = results.reduce((s, r) => s + r.cases, 0)
  const failures = results.reduce((s, r) => s + r.failures, 0)
  log(failures === 0
    ? `Bug checks PASSED: ${results.length} tests, ${cases} cases, 0 failures (${((performance.now() - t0) / 1000).toFixed(0)} s)`
    : `Bug checks FAILED: ${failures} of ${cases} cases went wrong. Look for WRONG above.`)
  const info = { date: new Date().toISOString(), userAgent: navigator.userAgent, cpuThreads: T, fuzz, stress }
  return { ok: failures === 0, info, tests: results }
}
