// Tests the new rules on pretend computers whose best share is known. No GPU is used, and the
// answer is the same every time. The page runs this before it measures anything.
//
// The first six are based on the real laptop: the median time of each side at the seven shares that
// were measured (blur-results-run2.json and week7-when.json, all CPU threads), with straight lines
// drawn in between. The real times between those shares are not known, so this only tests the rules.
import { AdaptivePolicy, calibrationSteps } from '../adaptive.ts'
import { SlowdownPolicy, type Run } from './smart.ts'

const S = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
type Machine = { name: string; time: (share: number) => Run }

function table(name: string, gpu: number[], cpu: number[], extra: number): Machine {
  // gpu starts at share 0.1 and cpu ends at 0.9; at the ends a side with no rows takes 0 ms.
  const line = (ys: number[], x: number) => {
    const i = Math.max(1, S.findIndex((s) => s >= x))
    return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - S[i - 1])) / (S[i] - S[i - 1])
  }
  return { name, time: (s) => {
    const g = s > 0 ? line([0, ...gpu], s) : null, c = s < 1 ? line([...cpu, 0], s) : null
    return { gpuOwnMs: g, cpuOwnMs: c, totalMs: Math.max(g ?? 0, c ?? 0) + extra }
  } }
}
const formula = (name: string, G: number, C: number, k: number): Machine => ({ name, time: (s) => {
  const both = s > 0 && s < 1 ? k : 1
  const g = s > 0 ? both * s * G + 0.05 : null, c = s < 1 ? both * (1 - s) * C + 0.02 : null
  return { gpuOwnMs: g, cpuOwnMs: c, totalMs: Math.max(g ?? 0, c ?? 0) }
} })

const MACHINES: Machine[] = [
  table('blur 1024', [0.73, 1.16, 1.92, 2.3, 2.52, 1.23], [2, 1.84, 1.6, 1.15, 0.66, 0.38], 0.01),
  table('blur 2048', [1.75, 2.67, 4.58, 7, 4.47, 4.84], [10.09, 9.19, 7.62, 5.37, 2.97, 1.38], 0.01),
  table('blur 4096', [4.37, 9.19, 13.34, 16.65, 17.69, 18.44], [37.92, 35.83, 31.19, 21.82, 11.23, 4.73], 0.1),
  table('matrix 512', [1.5, 1.72, 2.54, 3.59, 2.57, 1.62], [2.49, 2.29, 1.99, 1.32, 0.81, 0.49], 0.1),
  table('matrix 1024', [4.03, 7.16, 8.74, 12.79, 11.61, 6.03], [19.12, 17.37, 14.35, 10.27, 4.93, 2.23], 0.3),
  table('matrix 2048', [16.55, 22.31, 29.79, 33.29, 38.3, 39.28], [151.03, 138.12, 120.33, 79.97, 46.26, 17.67], 1.3),
  formula('no slowdown', 20, 20, 1),
  formula('CPU much faster', 50, 2, 1.5),
  formula('both twice as slow', 10, 12, 2),
]

export type SmartCheck = { name: string; bestShare: number; bestMs: number; oldShare: number; oldMs: number
  newShare: number; newMs: number; newLearningMs: number; ok: boolean }

export function checkSmart(): SmartCheck[] {
  return MACHINES.map(({ name, time }) => {
    const all = Array.from({ length: 101 }, (_, i) => ({ share: i / 100, ms: time(i / 100).totalMs }))
    const best = all.reduce((a, b) => (b.ms < a.ms ? b : a))

    const old = new AdaptivePolicy()
    const steps = calibrationSteps(old)
    let step = steps.next()
    while (!step.done) step = steps.next(asMeasurement(step.value, time(step.value)))
    // Its share still moves after learning, so it gets 200 more runs. A share in the middle of a
    // trial does not count, only the option it has settled on.
    for (let i = 0; i < 200; i++) old.record(old.nextShare(), asMeasurement(old.nextShare(), time(old.nextShare())))
    const oldShare = old.mode === 'cpu-only' ? 0 : old.mode === 'gpu-only' ? 1 : old.controller.share

    const fresh = new SlowdownPolicy()
    let newLearningMs = 0
    while (fresh.learning) {
      const r = time(fresh.nextShare())
      newLearningMs += r.totalMs
      fresh.record(r)
    }
    const newShare = fresh.nextShare(), newMs = time(newShare).totalMs
    return { name, bestShare: best.share, bestMs: best.ms, oldShare, oldMs: time(oldShare).totalMs, newShare, newMs, newLearningMs,
      ok: newMs <= best.ms * 1.05 }
  })
}

const asMeasurement = (share: number, r: Run) => ({ gpuRows: share * 1000, cpuRows: (1 - share) * 1000,
  gpuDoneMs: r.gpuOwnMs, cpuDoneMs: r.cpuOwnMs, totalMs: r.totalMs })
