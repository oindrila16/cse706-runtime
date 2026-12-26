// Step 4: rules for choosing the split that take the mutual slowdown into account.
//
// The old rule (Equation 1, in ../adaptive.ts) gives each side rows in proportion to its speed, so
// that both finish together. It assumes a side's speed does not depend on the share. The image blur
// showed that it does: at 2048 the GPU needs almost twice as long per row at a 50% share as it does
// alone, but is nearly at full speed at 90%. The old rule only ever looks at one share at a time, so
// it settles where both sides finish together and never sees that another share is faster.
//
// Putting one fixed slowdown number into the equation would not help, because the speeds it uses are
// already measured while both sides run. The slowdown has to be a function of the share:
//
//   kG(s) = GPU time at share s / (s x time of GPU only)          kG(1) = 1 (alone: no slowdown)
//   kC(s) = CPU time at share s / ((1 - s) x time of CPU only)    kC(0) = 1
//   T(s)  = max( kG(s) x s x TG ,  kC(s) x (1 - s) x TC ) + m
//
// The runtime measures a few shares, draws straight lines between the measured slowdowns, and tries
// the share where T(s) is smallest. That gives a new measurement, and so on, until the formula
// expects no better share. The choice is always a share that was really measured.
import { isSteady, median, steadyMs, MAX_STEADY } from '../steady.ts'

export type Run = { totalMs: number; gpuOwnMs: number | null; cpuOwnMs: number | null }
export type Probe = { share: number; totalMs: number; gpuMs: number; cpuMs: number; kG: number; kC: number }

const MAX_PROBES = 6      // shares to try at most
const PROBE_MS = 300      // each for at least this long: the GPU needs about 0.3 s to change speed
const PROBE_RUNS = 6
const GAP = 0.03          // don't try shares closer together than 3 points
const WORTH_IT = 0.01     // try another share only if the formula expects at least 1% less time
const MARGIN = 0.02       // a split must beat one side alone by 2%, otherwise use one side
const CHANGED = 1.3       // the chosen option got this much slower: learn again

// Straight lines between the known points (x from low to high).
function between(points: [number, number][], x: number): number {
  const i = points.findIndex((p) => p[0] >= x)
  if (i <= 0) return points[i === 0 ? 0 : points.length - 1][1]
  const [x0, y0] = points[i - 1], [x1, y1] = points[i]
  return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0)
}

// Only arithmetic: it hands out the share for each run and takes back the timing. So it can be
// tested on a pretend computer (see checkSmart below).
export class SlowdownPolicy {
  gpuMs = 0 // GPU only, steady
  cpuMs = 0 // CPU only, steady
  probes: Probe[] = []
  choice: number | null = null // null while learning
  relearned = 0
  private expected = 0
  private recent: number[] = []
  private spent = 0
  private steps = this.learn()
  private next = this.steps.next().value as number

  get learning(): boolean { return this.choice === null }
  nextShare(): number { return this.choice ?? this.next }

  record(r: Run): void {
    if (this.choice === null) {
      const step = this.steps.next(r)
      if (!step.done) { this.next = step.value; return }
      this.choice = step.value
      this.recent = []
      this.spent = 0
      return
    }
    // Normal runs. The first 0.6 s are not judged, because the GPU may still be speeding up.
    this.spent += r.totalMs
    this.recent.push(r.totalMs)
    if (this.recent.length > 5) this.recent.shift()
    if (this.spent > 600 && this.recent.length === 5 && median(this.recent) > this.expected * CHANGED) {
      this.relearned++
      this.choice = null
      this.steps = this.learn()
      this.next = this.steps.next().value as number
    }
  }

  // The time the formula expects at share s.
  predict(s: number): number {
    const p = [...this.probes].sort((a, b) => a.share - b.share)
    const kG = between([...p.map((x): [number, number] => [x.share, x.kG]), [1, 1]], s)
    const kC = between([[0, 1], ...p.map((x): [number, number] => [x.share, x.kC])], s)
    const extra = median(p.map((x) => x.totalMs - Math.max(x.gpuMs, x.cpuMs)))
    return Math.max(kG * s * this.gpuMs, kC * (1 - s) * this.cpuMs) + extra
  }

  private *learn(): Generator<number, number, Run> {
    this.probes = []
    const gpu: number[] = [], cpu: number[] = []
    while (!isSteady(gpu, true)) gpu.push((yield 1).totalMs)
    this.gpuMs = steadyMs(gpu)
    // Two runs that are both more than 20 times slower are enough: that side is no help.
    while (!isSteady(cpu, false) && !(cpu.length >= 2 && Math.min(...cpu) > 20 * this.gpuMs)) cpu.push((yield 0).totalMs)
    this.cpuMs = steadyMs(cpu)

    // Start where Equation (1) would, from the two times alone. Then two more shares between that
    // and the faster side alone, because the slowdown can change suddenly close to the end.
    const equal = Math.min(0.94, Math.max(0.06, this.cpuMs / (this.cpuMs + this.gpuMs)))
    const end = this.gpuMs <= this.cpuMs ? 1 : 0
    for (const part of [0, 1 / 3, 2 / 3]) yield* this.probe(equal + (end - equal) * part)
    while (this.probes.length < MAX_PROBES) {
      let best = { share: 0, ms: Infinity }
      for (let i = 2; i <= 98; i++) {
        const share = i / 100
        if (this.probes.some((p) => Math.abs(p.share - share) < GAP - 1e-9)) continue
        const ms = this.predict(share)
        if (ms < best.ms) best = { share, ms }
      }
      const known = Math.min(...this.probes.map((p) => p.totalMs), this.gpuMs, this.cpuMs)
      if (best.ms > known * (1 - WORTH_IT)) break
      yield* this.probe(best.share)
    }

    const alone = this.cpuMs <= this.gpuMs ? { share: 0, totalMs: this.cpuMs } : { share: 1, totalMs: this.gpuMs }
    const split = this.probes.reduce((a, b) => (b.totalMs < a.totalMs ? b : a))
    const chosen = split.totalMs < alone.totalMs * (1 - MARGIN) ? split : alone
    this.expected = chosen.totalMs
    return chosen.share
  }

  private *probe(share: number): Generator<number, void, Run> {
    const runs: Run[] = []
    let ms = 0
    const level = () => median(runs.slice(-3).map((r) => r.totalMs)) >= 0.97 * median(runs.slice(-6, -3).map((r) => r.totalMs))
    while (runs.length < PROBE_RUNS || (runs.length < MAX_STEADY && (ms < PROBE_MS || !level()))) {
      const r = yield share
      runs.push(r)
      ms += r.totalMs
    }
    const last = runs.slice(-5)
    const gpuMs = median(last.map((r) => r.gpuOwnMs ?? 0)), cpuMs = median(last.map((r) => r.cpuOwnMs ?? 0))
    this.probes.push({ share, totalMs: median(last.map((r) => r.totalMs)), gpuMs, cpuMs,
      kG: gpuMs / (share * this.gpuMs), kC: cpuMs / ((1 - share) * this.cpuMs) })
  }
}
