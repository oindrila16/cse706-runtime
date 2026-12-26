// Step 5: which share is best at 2048, and how much do the times vary?
//
//   Part 1: the decision map of week seven again (same sizes, shares and threads), with more timed runs.
//   Part 2: 2048 only, all threads, with many shares between 75% and 95%, three times.
//
// Run it on two different days and compare the two files. Every option is timed in its own block
// after a warm-up, in shuffled order, and every single time is saved, so the spread can be reported.
import { maxThreads } from '../mm-wasm.ts'
import { warmUp } from '../steady.ts'
import { makeTask, startEngines, type Task } from './tasks.ts'
import { breathe, generator, QUICK, shuffled, spread, type Spread, type Status } from './stats.ts'

const SIZES = QUICK ? [128, 256] : [128, 256, 512, 1024, 2048]
const SHARES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
const FINE_SIZE = QUICK ? 256 : 2048
const FINE_SHARES = QUICK ? [0.8, 0.9, 1] : [0, 0.7, 0.75, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.95, 1]
const TIMED = QUICK ? 3 : 11
const ROUNDS = QUICK ? 1 : 3

export type ShareRow = { part: 'map' | 'fine'; round: number; threads: number; size: number; share: number; run: number
  total_ms: number; gpu_own_ms: number | null; cpu_own_ms: number | null }
export type ShareCell = { part: 'map' | 'fine'; threads: number; size: number; share: number } & Spread
export type ShareResults = { rows: ShareRow[]; cells: ShareCell[]; wrongAnswers: number }

export async function shareStudy(status: Status): Promise<ShareResults> {
  await startEngines()
  const T = maxThreads()
  const threadList = [...new Set([1, 2, 4, T])].filter((t) => t <= T).sort((a, b) => a - b)
  const random = generator(Date.now()) // a new order every time, so day two is not a copy of day one
  const results: ShareResults = { rows: [], cells: [], wrongAnswers: 0 }
  const tasks = new Map<number, { task: Task; right: unknown }>()
  for (const n of new Set([...SIZES, FINE_SIZE])) {
    const task = makeTask('matrix', n)
    tasks.set(n, { task, right: (await task.run(0)).answer })
  }

  type Block = [ShareRow['part'], number, number, number, number] // part, round, threads, size, share
  const blocks: Block[] = shuffled(threadList.flatMap((t) => SIZES.flatMap((n) => SHARES.map((s): Block => ['map', 1, t, n, s]))), random)
  for (let round = 1; round <= ROUNDS; round++) blocks.push(...shuffled(FINE_SHARES.map((s): Block => ['fine', round, T, FINE_SIZE, s]), random))

  for (const [i, [part, round, threads, size, share]] of blocks.entries()) {
    status(`Share test, ${i + 1} of ${blocks.length}: size ${size}, ${Math.round(share * 100)}% GPU, ${threads} CPU thread${threads > 1 ? 's' : ''}`)
    await breathe()
    const { task, right } = tasks.get(size)!
    await warmUp(() => task.run(share, threads))
    let answer: unknown
    for (let run = 1; run <= TIMED; run++) {
      const r = await task.run(share, threads)
      answer = r.answer
      results.rows.push({ part, round, threads, size, share, run, total_ms: r.totalMs, gpu_own_ms: r.gpuOwnMs ?? null, cpu_own_ms: r.cpuOwnMs ?? null })
      await breathe()
    }
    if (!task.same(answer, right)) results.wrongAnswers++
  }
  for (const key of new Set(results.rows.map((r) => `${r.part}|${r.threads}|${r.size}|${r.share}`))) {
    const mine = results.rows.filter((r) => `${r.part}|${r.threads}|${r.size}|${r.share}` === key)
    const { part, threads, size, share } = mine[0]
    results.cells.push({ part, threads, size, share, ...spread(mine.map((r) => r.total_ms)) })
  }
  results.cells.sort((a, b) => a.threads - b.threads || a.size - b.size || a.share - b.share)
  return results
}
