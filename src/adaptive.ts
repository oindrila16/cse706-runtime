// Week four: the runtime picks the CPU/GPU split by itself.
//
// Idea: after every run we know how many rows each side did and when each side
// finished. Rows per millisecond is that side's speed ("throughput"). If the GPU
// does 3 rows/ms and the CPU 1 row/ms, the GPU should get 3 / (3 + 1) = 75% of
// the rows, because then both sides finish at the same moment and nobody waits.
//
// Measurements are noisy, so we don't jump straight to that answer every time:
//   1. smoothing: each side's speed is a running average (new measurement counts 30%)
//   2. a step limit: the share moves at most 10 percentage points per run
//   3. a dead band: changes smaller than 1 point are ignored
// Together these stop the share from bouncing up and down (oscillating).
import { matmulSplit, type SplitResult } from './split.ts'

export type ControllerOptions = {
  startShare: number // GPU share for the calibration run
  smoothing: number  // 0..1, how much a new measurement counts (0.3 = 30%)
  maxStep: number    // largest change of the share per run (0.1 = 10 points)
  deadBand: number   // ignore changes smaller than this (0.01 = 1 point)
  minShare: number   // never go below this GPU share...
  maxShare: number   // ...or above this one, so both sides keep being measured
}

export const DEFAULT_OPTIONS: ControllerOptions = {
  startShare: 0.5,
  smoothing: 0.3,
  maxStep: 0.1,
  deadBand: 0.01,
  minShare: 0.01,
  maxShare: 0.99,
}

// What the controller needs to know about one finished run.
export type Measurement = {
  gpuRows: number
  cpuRows: number
  gpuDoneMs: number | null
  cpuDoneMs: number | null
  // Week seven: each side's time from its own start. Used instead of the
  // done-times when present (see the bug note in split.ts).
  gpuOwnMs?: number | null
  cpuOwnMs?: number | null
}

const gpuTime = (m: Measurement) => m.gpuOwnMs ?? m.gpuDoneMs
const cpuTime = (m: Measurement) => m.cpuOwnMs ?? m.cpuDoneMs

// The decision-maker. It never touches the GPU or Wasm itself, it only does
// arithmetic, so the check can feed it made-up timings and test it exactly.
export class SplitController {
  share: number                  // the GPU share to use on the next run
  gpuRate: number | null = null  // smoothed GPU speed, rows per ms
  cpuRate: number | null = null  // smoothed CPU speed, rows per ms
  readonly opts: ControllerOptions

  constructor(opts: Partial<ControllerOptions> = {}) {
    this.opts = { ...DEFAULT_OPTIONS, ...opts }
    this.share = this.opts.startShare
  }

  // The share at which both sides would finish together, from the current speeds.
  target(): number | null {
    if (this.gpuRate === null || this.cpuRate === null) return null
    const t = this.gpuRate / (this.gpuRate + this.cpuRate)
    return Math.min(this.opts.maxShare, Math.max(this.opts.minShare, t))
  }

  // Calibration: take one measurement at face value (no smoothing, no step limit)
  // and jump straight to the share it suggests.
  calibrate(m: Measurement): number {
    this.gpuRate = rate(m.gpuRows, gpuTime(m)) ?? this.gpuRate
    this.cpuRate = rate(m.cpuRows, cpuTime(m)) ?? this.cpuRate
    const t = this.target()
    if (t !== null) this.share = t
    return this.share
  }

  // After every normal run: update the smoothed speeds, then nudge the share.
  update(m: Measurement): number {
    this.gpuRate = smooth(this.gpuRate, rate(m.gpuRows, gpuTime(m)), this.opts.smoothing)
    this.cpuRate = smooth(this.cpuRate, rate(m.cpuRows, cpuTime(m)), this.opts.smoothing)
    const t = this.target()
    if (t === null) return this.share
    const change = t - this.share
    if (Math.abs(change) < this.opts.deadBand) return this.share // close enough: stay put
    const step = Math.max(-this.opts.maxStep, Math.min(this.opts.maxStep, change))
    this.share += step
    return this.share
  }
}

// Rows per millisecond, or null when that side had no rows this time.
function rate(rows: number, doneMs: number | null): number | null {
  if (rows <= 0 || doneMs === null || doneMs <= 0) return null
  return rows / doneMs
}

// Running average: old * (1 - a) + new * a. If there's nothing new, keep the old value.
function smooth(old: number | null, fresh: number | null, a: number): number | null {
  if (fresh === null) return old
  if (old === null) return fresh
  return old * (1 - a) + fresh * a
}

// ---------------------------------------------------------------------------
// Sometimes the right answer is "don't split at all". Each side has a fixed
// cost per run (starting threads, sending work to the GPU, reading C back), and
// for small matrices, or when one side is far faster, those costs make every
// split slower than letting one side do everything. The rows-per-ms rule above
// can't see that, so the policy below also keeps an eye on the two "one side
// only" options and switches to one of them when it is clearly faster.
//
// Modes:
//   'split'     use the controller's share
//   'cpu-only'  share 0      } every probeEvery runs it tries one split run
//   'gpu-only'  share 1      } to see whether splitting has become worth it

export type Mode = 'split' | 'cpu-only' | 'gpu-only'

export type PolicyOptions = {
  minSplitRuns: number  // split runs to wait (for the share to settle) before judging the split
  margin: number        // switch to one side only if it is this much faster (0.05 = 5%)
  probeEvery: number    // while on one side only, try a split run this often...
  maxProbeEvery: number // ...doubling the wait after each probe that loses, up to this
  endCheckEvery: number // while splitting, re-time the faster "one side only" option this often
}

// Week seven: maxProbeEvery and endCheckEvery are new. Both come from the first
// real-GPU results:
//  - At 2048 the runtime correctly went GPU only (~50 ms a run), but every 10th run
//    was a split probe that cost 130 to 163 ms. Probing less often after each probe
//    that loses (10, 20, 40, 80 runs) keeps the safety net but cuts that cost.
//  - At 1024, GPU only (6.5 ms) beat every split (about 10 ms), yet the runtime kept
//    splitting for all 20 runs. It timed GPU only ONCE during calibration, and while
//    splitting it never looked again, so one slow calibration run decided everything.
//    Now calibration takes the median of 3 runs, and while splitting the runtime
//    re-times the faster one-side option every endCheckEvery runs.
export const DEFAULT_POLICY: PolicyOptions = { minSplitRuns: 5, margin: 0.05, probeEvery: 10, maxProbeEvery: 80, endCheckEvery: 10 }

export class AdaptivePolicy {
  readonly controller: SplitController
  readonly popts: PolicyOptions
  mode: Mode = 'split'
  splitMs: number | null = null   // smoothed total time of split runs
  cpuOnlyMs: number | null = null // smoothed total time with share 0
  gpuOnlyMs: number | null = null // smoothed total time with share 1
  probeInterval: number           // current wait between probes (grows after losing probes)
  private splitRuns = 0
  private sinceProbe = 0
  private sinceEndCheck = 0

  constructor(opts: Partial<ControllerOptions> = {}, popts: Partial<PolicyOptions> = {}) {
    this.controller = new SplitController(opts)
    this.popts = { ...DEFAULT_POLICY, ...popts }
    this.probeInterval = this.popts.probeEvery
  }

  // Calibration: CPU-only time, GPU-only time, and one split run at the start share.
  calibrate(cpuOnlyMs: number, gpuOnlyMs: number, split: Measurement): void {
    this.cpuOnlyMs = cpuOnlyMs
    this.gpuOnlyMs = gpuOnlyMs
    this.controller.calibrate(split)
  }

  // The faster "one side only" option, as far as we know.
  private endMode(): Mode {
    return (this.cpuOnlyMs ?? Infinity) <= (this.gpuOnlyMs ?? Infinity) ? 'cpu-only' : 'gpu-only'
  }

  // The GPU share to use for the next run.
  nextShare(): number {
    if (this.mode === 'split') {
      // Every endCheckEvery split runs: one run on the faster side alone, to keep its time fresh.
      if (this.sinceEndCheck >= this.popts.endCheckEvery) return this.endMode() === 'cpu-only' ? 0 : 1
      return this.controller.share
    }
    if (this.sinceProbe >= this.probeInterval) return this.controller.share // a probe
    return this.mode === 'cpu-only' ? 0 : 1
  }

  // After each run: learn from it, then maybe change mode.
  record(share: number, m: Measurement & { totalMs: number }): void {
    const a = this.controller.opts.smoothing
    // Week seven bug fix: decide what kind of run this was from the rows each side
    // really got, not from the share asked for (a tiny share can round to 0 rows).
    if (m.gpuRows === 0 || m.cpuRows === 0) share = m.gpuRows === 0 ? 0 : 1
    const isSplit = share > 0 && share < 1
    if (share === 0) this.cpuOnlyMs = smooth(this.cpuOnlyMs, m.totalMs, a)
    else if (share === 1) this.gpuOnlyMs = smooth(this.gpuOnlyMs, m.totalMs, a)
    else {
      this.controller.update(m)
      this.splitMs = smooth(this.splitMs, m.totalMs, a)
      this.splitRuns++
    }

    const endMode = this.endMode()
    const endMs = Math.min(this.cpuOnlyMs ?? Infinity, this.gpuOnlyMs ?? Infinity)
    if (this.mode === 'split') {
      if (isSplit) this.sinceEndCheck++
      else this.sinceEndCheck = 0 // that was the end check
      // Give the share time to settle, then compare.
      if (this.splitRuns >= this.popts.minSplitRuns && this.splitMs !== null &&
          this.splitMs > endMs * (1 + this.popts.margin)) {
        this.mode = endMode
        this.sinceProbe = 0
        this.probeInterval = this.popts.probeEvery
      }
    } else if (isSplit) { // a probe
      this.sinceProbe = 0
      if (this.splitMs !== null && this.splitMs < endMs) {
        this.mode = 'split' // splitting is now faster
        this.sinceEndCheck = 0
        this.probeInterval = this.popts.probeEvery
      } else {
        this.mode = endMode
        this.probeInterval = Math.min(this.popts.maxProbeEvery, this.probeInterval * 2) // lost: wait longer next time
      }
    } else {
      this.sinceProbe++
      this.mode = endMode // stay on one side (the faster one)
    }
  }
}

// ---------------------------------------------------------------------------
// The runtime: an AdaptivePolicy wired to the real matmulSplit from week three.

export type AdaptiveStep = SplitResult & { share: number; mode: Mode } // share and mode used for this run

export class AdaptiveSplitter {
  readonly policy: AdaptivePolicy
  private threads: number

  constructor(threads: number, opts: Partial<ControllerOptions> = {}, popts: Partial<PolicyOptions> = {}) {
    this.threads = threads
    this.policy = new AdaptivePolicy(opts, popts)
  }

  get controller(): SplitController { return this.policy.controller }
  get share(): number { return this.policy.nextShare() }
  get mode(): Mode { return this.policy.mode }

  // Warm-up runs at share 0, 1 and the start share (not measured: the first runs
  // include one-off setup costs), then one measured run of each for calibration.
  // Returns the calibration split run.
  // Week seven: CPU only and GPU only are timed `calRuns` times (default 3) and the
  // median is used, so one slow run can't decide the mode (see DEFAULT_POLICY).
  async calibrate(A: Float32Array, B: Float32Array, M: number, K: number, N: number, warmups = 1, calRuns = 3): Promise<AdaptiveStep> {
    const s = this.controller.opts.startShare
    for (let i = 0; i < warmups; i++) {
      for (const share of [0, 1, s]) await matmulSplit(A, B, M, K, N, share, this.threads)
    }
    const cpuTimes: number[] = [], gpuTimes: number[] = []
    for (let i = 0; i < calRuns; i++) {
      cpuTimes.push((await matmulSplit(A, B, M, K, N, 0, this.threads)).totalMs)
      gpuTimes.push((await matmulSplit(A, B, M, K, N, 1, this.threads)).totalMs)
    }
    const split = await matmulSplit(A, B, M, K, N, s, this.threads)
    this.policy.calibrate(middle(cpuTimes), middle(gpuTimes), split)
    return { ...split, share: s, mode: 'split' }
  }

  // One multiply with whatever the policy picks. Afterwards it learns from the timing.
  async run(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<AdaptiveStep> {
    const share = this.policy.nextShare()
    const mode = this.policy.mode
    const r = await matmulSplit(A, B, M, K, N, share, this.threads)
    this.policy.record(share, r)
    return { ...r, share, mode }
  }
}

function middle(values: number[]): number {
  const v = [...values].sort((x, y) => x - y)
  const i = Math.floor(v.length / 2)
  return v.length % 2 ? v[i] : (v[i - 1] + v[i]) / 2
}
