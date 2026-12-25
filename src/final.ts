// Week five: the final benchmark run.
//
// Runs all three benchmarks (week two, week three, week four) one after the
// other, several times ("repeats"), with a cool-down pause before each one.
// After each benchmark it downloads one JSON file with all its timings, so a
// crash halfway through doesn't lose the earlier results.
//
// Settings come from the page address, for example
//   http://localhost:5173/?repeats=3&cooldown=60
//   http://localhost:5173/?repeats=1&cooldown=5&sizes=128,256   (a quick try)
import { log } from './log.ts'
import { runBenchmark, download } from './bench.ts'
import { runSplitBenchmark } from './bench-split.ts'
import { runAdaptiveBenchmark } from './bench-adaptive.ts'

export type FinalSettings = {
  repeats: number    // how many times to run all three benchmarks
  cooldownS: number  // seconds to wait before each benchmark (lets the Mac cool down)
  sizes: number[] | null // null = each benchmark uses its own sizes
}

function intParam(params: URLSearchParams, name: string, fallback: number): number {
  const v = Number(params.get(name))
  return params.has(name) && Number.isInteger(v) && v >= 0 ? v : fallback
}

export function finalSettings(): FinalSettings {
  const params = new URLSearchParams(location.search)
  const list = (params.get('sizes') ?? '').split(',').map(Number).filter((n) => Number.isInteger(n) && n > 0)
  return {
    repeats: Math.max(1, intParam(params, 'repeats', 3)),
    cooldownS: intParam(params, 'cooldown', 60),
    sizes: list.length ? list : null,
  }
}

// ---- Things that spoil timings: running on battery, and the tab being hidden ----

type BatteryInfo = { charging: boolean | null; level: number | null }
type BatteryManagerLike = { charging: boolean; level: number }

async function battery(): Promise<BatteryInfo> {
  // Chrome has navigator.getBattery(). Safari and Firefox don't, so we may not know.
  const nav = navigator as Navigator & { getBattery?: () => Promise<BatteryManagerLike> }
  if (!nav.getBattery) return { charging: null, level: null }
  const b = await nav.getBattery()
  return { charging: b.charging, level: Math.round(b.level * 100) }
}

// Chrome slows down timers in hidden tabs, which makes every timing wrong.
// We count how often the tab was hidden while a benchmark ran.
let hiddenCount = 0
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') hiddenCount++
})

// Asks the browser to keep the screen on (so the Mac doesn't sleep mid-run).
type WakeLockLike = { release: () => Promise<void> }
async function keepAwake(): Promise<WakeLockLike | null> {
  const nav = navigator as Navigator & { wakeLock?: { request: (type: 'screen') => Promise<WakeLockLike> } }
  try {
    return nav.wakeLock ? await nav.wakeLock.request('screen') : null
  } catch {
    return null
  }
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

async function coolDown(seconds: number): Promise<void> {
  if (seconds <= 0) return
  log(`Cooling down for ${seconds} s...`)
  for (let left = seconds; left > 0; left -= 10) {
    await sleep(Math.min(10, left) * 1000)
    if (left - 10 > 0) log(`  ${left - 10} s left`)
  }
}

// ---- The three benchmarks, in the order they run ----

type Kind = 'matmul' | 'split' | 'adaptive'
type Result = { rows: unknown[]; info: Record<string, unknown> }

const BENCHMARKS: { kind: Kind; title: string; run: (sizes: number[] | null) => Promise<Result> }[] = [
  { kind: 'matmul', title: 'Week two: TS / Wasm / GPU on their own',
    run: (s) => (s ? runBenchmark(s) : runBenchmark()) },
  { kind: 'split', title: 'Week three: fixed CPU/GPU splits',
    run: (s) => (s ? runSplitBenchmark(s) : runSplitBenchmark()) },
  { kind: 'adaptive', title: 'Week four: adaptive split',
    run: (s) => runAdaptiveBenchmark(s ?? undefined) },
]

export type FinalFile = { name: string; text: string }

// Runs everything. Returns the files it downloaded.
export async function runFinal(settings: FinalSettings = finalSettings()): Promise<FinalFile[]> {
  const { repeats, cooldownS, sizes } = settings
  const startBattery = await battery()
  if (startBattery.charging === false) {
    log('STOPPED: the Mac is running on battery. Plug in the charger and press the button again.')
    log('(macOS slows the chip down on battery, so the numbers would not be comparable.)')
    return []
  }

  const total = repeats * BENCHMARKS.length
  const minutes = ((total * cooldownS) / 60).toFixed(1)
  log(`Final run: ${repeats} repeats x ${BENCHMARKS.length} benchmarks = ${total} benchmarks, ` +
      `${cooldownS} s cool-down before each (${minutes} min of pauses).` +
      (sizes ? ` Sizes: ${sizes.join(', ')}.` : ' Each benchmark uses its own sizes.'))
  log('Keep this tab in front and don\'t use the Mac until it says "Final run done".')

  const wakeLock = await keepAwake()
  log(wakeLock ? 'Screen will stay on during the run.' : 'Could not keep the screen on: set it to never sleep (see the guide).')

  const files: FinalFile[] = []
  const t0 = performance.now()
  let n = 0

  try {
    for (let repeat = 1; repeat <= repeats; repeat++) {
      for (const b of BENCHMARKS) {
        n++
        log('')
        log(`######## Repeat ${repeat} of ${repeats}, benchmark ${n} of ${total}: ${b.title} ########`)
        await coolDown(n === 1 ? Math.min(cooldownS, 10) : cooldownS)

        const before = await battery()
        hiddenCount = 0
        const started = new Date().toISOString()
        const tb = performance.now()
        const { rows, info } = await b.run(sizes)
        const durationS = (performance.now() - tb) / 1000
        const after = await battery()

        const final = {
          repeat, repeats, cooldownS, started, durationS,
          chargingBefore: before.charging, chargingAfter: after.charging,
          batteryBefore: before.level, batteryAfter: after.level,
          tabHiddenTimes: hiddenCount,
          hardwareConcurrency: navigator.hardwareConcurrency,
        }
        if (hiddenCount > 0) log(`WARNING: the tab was hidden ${hiddenCount} time(s) during this benchmark; its timings may be too slow.`)
        if (after.charging === false) log('WARNING: the charger was unplugged during this benchmark.')

        const name = `final-r${repeat}-${b.kind}.json`
        const text = JSON.stringify({ kind: b.kind, info: { ...info, final }, rows }, null, 2)
        download(name, text, 'application/json')
        files.push({ name, text })
        log(`Saved ${name} (${rows.length} timings, ${durationS.toFixed(0)} s).`)
      }
    }
  } finally {
    await wakeLock?.release()
  }

  log('')
  log(`Final run done in ${((performance.now() - t0) / 60000).toFixed(1)} min: ${files.length} files saved to your Downloads folder.`)
  return files
}
