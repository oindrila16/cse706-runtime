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
import { isSteady, steadyMs, median, MAX_STEADY } from './steady.ts'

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
//   'cpu-only'  share 0
//   'gpu-only'  share 1
// Now and then it tries another mode for a few runs, to see whether that has become better.

export type Mode = 'split' | 'cpu-only' | 'gpu-only'

export type PolicyOptions = {
  minSplitRuns: number  // split runs at the start (for the share and the GPU to settle) before judging the split
  margin: number        // another option must be this much faster to be chosen (0.05 = 5%)
  probeEvery: number    // try another option after this many normal runs...
  maxProbeEvery: number // ...doubling the wait after each trial that loses, up to this
  changed: number       // the current option got this many times slower: try the others now
}

export const DEFAULT_POLICY: PolicyOptions = { minSplitRuns: 10, margin: 0.05, probeEvery: 20, maxProbeEvery: 640, changed: 1.3 }

const OPTIONS: Mode[] = ['cpu-only', 'gpu-only', 'split']
const SETTLE = 10 // runs after a switch or a trial before the current option's time is trusted (longer if it is still speeding up)

// Week seven bug fix (bug 10): options are judged by TRIALS, not by single runs.
// The first version checked "GPU only" with one run in between split runs. The GPU is
// slow in such a run (see steady.ts), so at 1024 the policy believed GPU only took 15 ms
// when it really takes 6.5 ms, and kept splitting or went to CPU only. A trial repeats
// one option until its time is steady, and only then compares it.
export class AdaptivePolicy {
  readonly controller: SplitController
  readonly popts: PolicyOptions
  mode: Mode = 'split'
  probeInterval: number // current wait between trials (grows after trials that lose)
  private ms: Record<Mode, number | null> = { 'cpu-only': null, 'gpu-only': null, split: null } // steady times
  private trial: { option: Mode; times: number[] } | null = null
  private queue: Mode[] = []    // options still to try after the current trial
  private recent: number[] = [] // the current option's times since the last switch or trial (the last 100)
  private runs = 0              // normal runs since the last switch or trial
  private settledRuns = 0       // how many of those came after it was up to speed
  private splitRuns = 0
  private lastTried: Mode = 'cpu-only'

  constructor(opts: Partial<ControllerOptions> = {}, popts: Partial<PolicyOptions> = {}) {
    this.controller = new SplitController(opts)
    this.popts = { ...DEFAULT_POLICY, ...popts }
    this.probeInterval = this.popts.probeEvery
  }

  get cpuOnlyMs(): number | null { return this.ms['cpu-only'] }
  get gpuOnlyMs(): number | null { return this.ms['gpu-only'] }
  get splitMs(): number | null { return this.ms.split }

  // True until enough split runs are in to compare splitting with one side only.
  get calibrating(): boolean { return this.splitRuns < this.popts.minSplitRuns }

  // True when the current option is up to speed, so its times can be trusted.
  get settled(): boolean { return this.settledRuns > 0 }

  // Calibration: steady CPU-only and GPU-only times, and one split run at the start share.
  calibrate(cpuOnlyMs: number, gpuOnlyMs: number, split: Measurement): void {
    this.ms['cpu-only'] = cpuOnlyMs
    this.ms['gpu-only'] = gpuOnlyMs
    this.controller.calibrate(split)
  }

  // The GPU share to use for the next run.
  nextShare(): number {
    const option = this.trial?.option ?? this.mode
    return option === 'cpu-only' ? 0 : option === 'gpu-only' ? 1 : this.controller.share
  }

  // After each run: learn from it, then maybe start or finish a trial.
  record(_share: number, m: Measurement & { totalMs: number }): void {
    if (m.gpuRows > 0 && m.cpuRows > 0) this.controller.update(m)

    if (this.calibrating) {
      this.splitRuns++
      this.keep(m.totalMs)
      if (this.calibrating) return
      const split = this.ms.split = median(this.recent.slice(-5))
      const end: Mode = (this.cpuOnlyMs ?? Infinity) <= (this.gpuOnlyMs ?? Infinity) ? 'cpu-only' : 'gpu-only'
      this.choose(split > (this.ms[end] ?? Infinity) * (1 + this.popts.margin) ? end : 'split')
      return
    }

    if (this.trial) {
      this.finishTrial(this.trial, m.totalMs)
      return
    }

    // A normal run with the current option.
    this.runs++
    this.keep(m.totalMs)
    if (!this.settled && (this.runs < SETTLE || !isSteady(this.recent, this.mode === 'gpu-only'))) return
    this.settledRuns++
    const now = median(this.recent.slice(-5))
    const before = this.ms[this.mode]
    this.ms[this.mode] = now
    const others = OPTIONS.filter((o) => o !== this.mode)
    if (before !== null && now > before * this.popts.changed) {
      this.probeInterval = this.popts.probeEvery // something changed: look at both others now
      this.queue = others
      this.nextTrial()
    } else if (this.settledRuns > this.probeInterval) {
      this.queue = [others.find((o) => o !== this.lastTried) ?? others[0]] // take turns
      this.nextTrial()
    }
  }

  private keep(ms: number): void {
    this.recent.push(ms)
    if (this.recent.length > MAX_STEADY) this.recent.shift()
  }

  private choose(mode: Mode): void {
    this.mode = mode
    this.runs = 0
    this.settledRuns = 0
    this.recent = []
  }

  private nextTrial(): void {
    const option = this.queue.shift()
    this.trial = option ? { option, times: [] } : null
    if (option) this.lastTried = option
  }

  private finishTrial(trial: { option: Mode; times: number[] }, ms: number): void {
    trial.times.push(ms)
    const current = this.ms[this.mode] ?? Infinity
    // Two runs that are both 3x slower: no need to go on (the GPU's slow state costs less than that).
    const hopeless = trial.times.length >= 2 && Math.min(...trial.times) > 3 * current
    if (!hopeless && !isSteady(trial.times, trial.option === 'gpu-only')) return
    const got = this.ms[trial.option] = steadyMs(trial.times)
    if (got < current * (1 - this.popts.margin)) {
      this.probeInterval = this.popts.probeEvery
      this.choose(trial.option)
    } else {
      this.probeInterval = Math.min(this.popts.maxProbeEvery, this.probeInterval * 2)
      this.choose(this.mode)
    }
    this.nextTrial() // only if more options are waiting
  }
}

// The calibration, one run at a time: it hands out the share to use and takes back the
// timing. (Written like this so the bug checks can run the same steps on a pretend computer.)
//   1. GPU only until steady   2. CPU only until steady   3. ten split runs
//   4. if GPU only won: GPU only until it is back up to speed after steps 2 and 3
export function* calibrationSteps(policy: AdaptivePolicy): Generator<number, void, Measurement & { totalMs: number }> {
  const gpu: number[] = [], cpu: number[] = []
  while (!isSteady(gpu, true)) gpu.push((yield 1).totalMs)
  while (!isSteady(cpu, false) && !(cpu.length >= 2 && Math.min(...cpu) > 3 * steadyMs(gpu))) cpu.push((yield 0).totalMs)
  policy.calibrate(steadyMs(cpu), steadyMs(gpu), yield policy.controller.opts.startShare)
  while (policy.calibrating || (policy.mode === 'gpu-only' && !policy.settled)) {
    const share = policy.nextShare()
    policy.record(share, yield share)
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
  // include one-off setup costs), then the calibration steps above.
  // Returns the first calibration split run. onRun is told about every calibration run.
  async calibrate(A: Float32Array, B: Float32Array, M: number, K: number, N: number, warmups = 1,
                  onRun?: (r: SplitResult) => void): Promise<AdaptiveStep> {
    const s = this.controller.opts.startShare
    for (let i = 0; i < warmups; i++) {
      for (const share of [0, 1, s]) await matmulSplit(A, B, M, K, N, share, this.threads)
    }
    const steps = calibrationSteps(this.policy)
    let first: SplitResult | null = null
    let step = steps.next()
    while (!step.done) {
      const share = step.value
      const r = await matmulSplit(A, B, M, K, N, share, this.threads)
      onRun?.(r)
      if (share > 0 && share < 1) first ??= r
      step = steps.next(r)
    }
    return { ...first!, share: s, mode: 'split' }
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
