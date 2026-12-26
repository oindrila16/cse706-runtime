// Step 4, the real test of the new rules (smart.ts): old rules, new rules and fixed shares on both
// tasks. The best fixed share here is what a perfect runtime would have found.
import { AdaptivePolicy, calibrationSteps } from '../adaptive.ts'
import { maxThreads } from '../mm-wasm.ts'
import { warmUp } from '../steady.ts'
import { SlowdownPolicy, type Probe } from './smart.ts'
import { makeTask, startEngines, type Task, type TaskName } from './tasks.ts'
import { breathe, generator, median, QUICK, shuffled, spread, type Spread, type Status } from './stats.ts'

const CASES: [TaskName, number][] = QUICK ? [['matrix', 256], ['blur', 512]]
  : [['matrix', 512], ['matrix', 1024], ['matrix', 2048], ['blur', 1024], ['blur', 2048], ['blur', 4096]]
const SHARES = QUICK ? [0, 0.5, 0.9, 1] : [0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1]
const REPEATS = QUICK ? 1 : 3
const TIMED = QUICK ? 3 : 11
const AFTER = 25 // runs after learning; the last TIMED are the ones compared

export type FixedRow = { task: TaskName; size: number; repeat: number; share: number; run: number; total_ms: number
  gpu_own_ms: number | null; cpu_own_ms: number | null }
export type RulesRow = { task: TaskName; size: number; repeat: number; rules: 'old' | 'new'; share: number; ms: number
  learning_ms: number; learning_runs: number; relearned: number; runs: { share: number; ms: number }[]; probes: Probe[] }
export type RulesSummary = { task: TaskName; size: number; cpu: Spread; gpu: Spread; best_share: number; best: Spread
  old: Spread; old_shares: number[]; new: Spread; new_shares: number[]; old_learning_ms: number; new_learning_ms: number }
export type AdaptiveResults = { threads: number; fixed: FixedRow[]; rules: RulesRow[]; summary: RulesSummary[]; wrongAnswers: number }

export async function adaptiveStudy(status: Status): Promise<AdaptiveResults> {
  await startEngines()
  const random = generator(Date.now())
  const results: AdaptiveResults = { threads: maxThreads(), fixed: [], rules: [], summary: [], wrongAnswers: 0 }
  for (let repeat = 1; repeat <= REPEATS; repeat++) {
    for (const [name, size] of CASES) {
      const task = makeTask(name, size)
      const right = (await task.run(0)).answer
      const check = (answer: unknown) => { if (!task.same(answer, right)) results.wrongAnswers++ }
      const jobs: [string, () => Promise<void>][] = SHARES.map((share) => [`${Math.round(share * 100)}% GPU`, async () => {
        await warmUp(() => task.run(share))
        for (let run = 1; run <= TIMED; run++) {
          const r = await task.run(share)
          results.fixed.push({ task: name, size, repeat, share, run, total_ms: r.totalMs, gpu_own_ms: r.gpuOwnMs ?? null, cpu_own_ms: r.cpuOwnMs ?? null })
          if (run === TIMED) check(r.answer)
          await breathe()
        }
      }])
      jobs.push(['old rules', async () => { results.rules.push(await withRules('old', task, repeat, check)) }])
      jobs.push(['new rules', async () => { results.rules.push(await withRules('new', task, repeat, check)) }])
      for (const [label, job] of shuffled(jobs, random)) {
        status(`Adaptive test, repeat ${repeat} of ${REPEATS}: ${name} ${size}, ${label}`)
        await breathe()
        await job()
      }
    }
  }
  for (const [task, size] of CASES) results.summary.push(summarize(results, task, size))
  return results
}

async function withRules(rules: 'old' | 'new', task: Task, repeat: number, check: (answer: unknown) => void): Promise<RulesRow> {
  const row: RulesRow = { task: task.name, size: task.size, repeat, rules, share: 0, ms: 0, learning_ms: 0, learning_runs: 0, relearned: 0, runs: [], probes: [] }
  const old = new AdaptivePolicy(), fresh = new SlowdownPolicy()
  for (const share of [0, 1, 0.5]) await task.run(share) // the very first runs include one-off costs
  const t0 = performance.now()
  if (rules === 'old') {
    const steps = calibrationSteps(old)
    for (let step = steps.next(); !step.done; row.learning_runs++) step = steps.next(await task.run(step.value))
  } else {
    for (; fresh.learning; row.learning_runs++) fresh.record(await task.run(fresh.nextShare()))
  }
  row.learning_ms = performance.now() - t0
  row.probes = [...fresh.probes]

  // The GPU gets up to speed with the chosen share first, exactly as for the fixed shares.
  const one = async () => {
    const share = rules === 'old' ? old.nextShare() : fresh.nextShare()
    const r = await task.run(share)
    if (rules === 'old') old.record(share, r)
    else fresh.record(r)
    return { share, r }
  }
  await warmUp(one)
  for (let i = 1; i <= AFTER; i++) {
    const { share, r } = await one()
    row.runs.push({ share, ms: r.totalMs })
    if (i === AFTER) check(r.answer)
    await breathe()
  }
  const last = row.runs.slice(-TIMED)
  row.ms = median(last.map((x) => x.ms))
  row.share = median(last.map((x) => x.share))
  row.relearned = fresh.relearned
  return row
}

function summarize(all: AdaptiveResults, task: TaskName, size: number): RulesSummary {
  const at = (share: number) => spread(all.fixed.filter((r) => r.task === task && r.size === size && r.share === share).map((r) => r.total_ms))
  const best_share = SHARES.reduce((a, b) => (at(b).median < at(a).median ? b : a))
  const by = (rules: 'old' | 'new') => all.rules.filter((r) => r.task === task && r.size === size && r.rules === rules)
  const times = (rules: 'old' | 'new') => spread(by(rules).flatMap((r) => r.runs.slice(-TIMED).map((x) => x.ms)))
  return { task, size, cpu: at(0), gpu: at(1), best_share, best: at(best_share),
    old: times('old'), old_shares: by('old').map((r) => r.share), new: times('new'), new_shares: by('new').map((r) => r.share),
    old_learning_ms: median(by('old').map((r) => r.learning_ms)), new_learning_ms: median(by('new').map((r) => r.learning_ms)) }
}
