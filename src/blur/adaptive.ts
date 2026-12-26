// The adaptive runtime on the second task.
//
// The rules that pick the split (AdaptivePolicy and calibrationSteps in ../adaptive.ts) are used
// as they are, without any change for blur. They only look at rows and times, so they don't need
// to know what the task is.
import { AdaptivePolicy, calibrationSteps, type Mode } from '../adaptive.ts'
import { blurSplit, type BlurResult } from './split.ts'

export class AdaptiveBlur {
  readonly policy = new AdaptivePolicy()
  private threads: number

  constructor(threads: number) { this.threads = threads }

  get mode(): Mode { return this.policy.mode }

  // The same steps as AdaptiveSplitter.calibrate(). onRun is told about every learning run.
  async calibrate(img: Uint8Array, W: number, H: number, onRun?: (r: BlurResult) => void): Promise<void> {
    for (const share of [0, 1, this.policy.controller.opts.startShare]) await blurSplit(img, W, H, share, this.threads)
    const steps = calibrationSteps(this.policy)
    let step = steps.next()
    while (!step.done) {
      const r = await blurSplit(img, W, H, step.value, this.threads)
      onRun?.(r)
      step = steps.next(r)
    }
  }

  // One blur with whatever the policy picks. Afterwards it learns from the timing.
  async run(img: Uint8Array, W: number, H: number): Promise<BlurResult> {
    const share = this.policy.nextShare()
    const r = await blurSplit(img, W, H, share, this.threads)
    this.policy.record(share, r)
    return r
  }
}
