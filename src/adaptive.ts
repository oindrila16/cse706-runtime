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
}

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
    this.gpuRate = rate(m.gpuRows, m.gpuDoneMs) ?? this.gpuRate
    this.cpuRate = rate(m.cpuRows, m.cpuDoneMs) ?? this.cpuRate
    const t = this.target()
    if (t !== null) this.share = t
    return this.share
  }

  // After every normal run: update the smoothed speeds, then nudge the share.
  update(m: Measurement): number {
    this.gpuRate = smooth(this.gpuRate, rate(m.gpuRows, m.gpuDoneMs), this.opts.smoothing)
    this.cpuRate = smooth(this.cpuRate, rate(m.cpuRows, m.cpuDoneMs), this.opts.smoothing)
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
  minSplitRuns: number // split runs to wait (for the share to settle) before judging the split
  margin: number       // switch to one side only if it is this much faster (0.05 = 5%)
  probeEvery: number   // while on one side only, try a split run this often
}

export const DEFAULT_POLICY: PolicyOptions = { minSplitRuns: 5, margin: 0.05, probeEvery: 10 }

export class AdaptivePolicy {
  readonly controller: SplitController
  readonly popts: PolicyOptions
  mode: Mode = 'split'
  splitMs: number | null = null   // smoothed total time of split runs
  cpuOnlyMs: number | null = null // smoothed total time with share 0
  gpuOnlyMs: number | null = null // smoothed total time with share 1
  private splitRuns = 0
  private sinceProbe = 0

  constructor(opts: Partial<ControllerOptions> = {}, popts: Partial<PolicyOptions> = {}) {
    this.controller = new SplitController(opts)
    this.popts = { ...DEFAULT_POLICY, ...popts }
  }

  // Calibration: one CPU-only run, one GPU-only run, one split run at the start share.
  calibrate(cpuOnlyMs: number, gpuOnlyMs: number, split: Measurement): void {
    this.cpuOnlyMs = cpuOnlyMs
    this.gpuOnlyMs = gpuOnlyMs
    this.controller.calibrate(split)
  }

  // The GPU share to use for the next run.
  nextShare(): number {
    if (this.mode === 'split' || this.sinceProbe >= this.popts.probeEvery) return this.controller.share
    return this.mode === 'cpu-only' ? 0 : 1
  }

  // After each run: learn from it, then maybe change mode.
  record(share: number, m: Measurement & { totalMs: number }): void {
    const a = this.controller.opts.smoothing
    if (share === 0) { this.cpuOnlyMs = smooth(this.cpuOnlyMs, m.totalMs, a); this.sinceProbe++ }
    else if (share === 1) { this.gpuOnlyMs = smooth(this.gpuOnlyMs, m.totalMs, a); this.sinceProbe++ }
    else { // a split run (normal, or a probe)
      this.controller.update(m)
      this.splitMs = smooth(this.splitMs, m.totalMs, a)
      this.splitRuns++
      this.sinceProbe = 0
    }

    // Which "one side only" option is faster, and how fast is it?
    const endMode: Mode = (this.cpuOnlyMs ?? Infinity) <= (this.gpuOnlyMs ?? Infinity) ? 'cpu-only' : 'gpu-only'
    const endMs = Math.min(this.cpuOnlyMs ?? Infinity, this.gpuOnlyMs ?? Infinity)
    if (this.mode === 'split') {
      // Give the share time to settle, then compare.
      if (this.splitRuns >= this.popts.minSplitRuns && this.splitMs !== null &&
          this.splitMs > endMs * (1 + this.popts.margin)) {
        this.mode = endMode
        this.sinceProbe = 0
      }
    } else if (this.splitMs !== null && this.splitMs < endMs) {
      this.mode = 'split' // a probe showed splitting is now faster
    } else {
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
  async calibrate(A: Float32Array, B: Float32Array, M: number, K: number, N: number, warmups = 1): Promise<AdaptiveStep> {
    const s = this.controller.opts.startShare
    for (let i = 0; i < warmups; i++) {
      for (const share of [0, 1, s]) await matmulSplit(A, B, M, K, N, share, this.threads)
    }
    const cpuOnly = await matmulSplit(A, B, M, K, N, 0, this.threads)
    const gpuOnly = await matmulSplit(A, B, M, K, N, 1, this.threads)
    const split = await matmulSplit(A, B, M, K, N, s, this.threads)
    this.policy.calibrate(cpuOnly.totalMs, gpuOnly.totalMs, split)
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