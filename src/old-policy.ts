// The adaptive policy as it was in the first week seven version. Nothing in the runtime
// uses it. It is kept only so the bug checks can compare the old rules with the new ones
// (see "Bug 10" in check-bugs.ts): it judged an option from ONE run at a time.
import { SplitController, type ControllerOptions, type Measurement, type Mode } from './adaptive.ts'

export type OldPolicyOptions = {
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
export const OLD_POLICY: OldPolicyOptions = { minSplitRuns: 5, margin: 0.05, probeEvery: 10, maxProbeEvery: 80, endCheckEvery: 10 }

export class OldPolicy {
  readonly controller: SplitController
  readonly popts: OldPolicyOptions
  mode: Mode = 'split'
  splitMs: number | null = null   // smoothed total time of split runs
  cpuOnlyMs: number | null = null // smoothed total time with share 0
  gpuOnlyMs: number | null = null // smoothed total time with share 1
  probeInterval: number           // current wait between probes (grows after losing probes)
  private splitRuns = 0
  private sinceProbe = 0
  private sinceEndCheck = 0

  constructor(opts: Partial<ControllerOptions> = {}, popts: Partial<OldPolicyOptions> = {}) {
    this.controller = new SplitController(opts)
    this.popts = { ...OLD_POLICY, ...popts }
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

function smooth(old: number | null, fresh: number, a: number): number {
  return old === null ? fresh : old * (1 - a) + fresh * a
}
