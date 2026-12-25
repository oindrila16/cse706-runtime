import './style.css'
import { log } from './log.ts'
import { runWasmCheck } from './wasm.ts'
import { runWebGpuCheck } from './gpu.ts'
import { runCorrectnessCheck } from './check.ts'
import { runBenchmark, toCsv, download } from './bench.ts'
import { runSplitCheck } from './check-split.ts'
import { runSplitBenchmark, splitToCsv } from './bench-split.ts'
import { runAdaptiveCheck } from './check-adaptive.ts'
import { runAdaptiveBenchmark, adaptiveToCsv } from './bench-adaptive.ts'
import { runFinal, finalSettings } from './final.ts'
import { runBugChecks } from './check-bugs.ts'
import { runOverheadStudy } from './overheads.ts'
import { runWhenStudy } from './when.ts'

const benchButton = document.querySelector<HTMLButtonElement>('#bench')!
const splitButton = document.querySelector<HTMLButtonElement>('#splitbench')!
const adaptiveButton = document.querySelector<HTMLButtonElement>('#adaptivebench')!
const finalButton = document.querySelector<HTMLButtonElement>('#final')!
const csvButton = document.querySelector<HTMLButtonElement>('#csv')!
const jsonButton = document.querySelector<HTMLButtonElement>('#json')!
const bugsButton = document.querySelector<HTMLButtonElement>('#bugs')!
const overheadsButton = document.querySelector<HTMLButtonElement>('#overheads')!
const whenButton = document.querySelector<HTMLButtonElement>('#when')!
const week7Buttons = [bugsButton, overheadsButton, whenButton]

// Results of the three correctness checks. The final run needs all three to pass.
const passed: boolean[] = []

async function main(): Promise<void> {
  // ---- Week one, task 1: cross-origin isolation ----
  log(`crossOriginIsolated = ${crossOriginIsolated}`)
  log(`SharedArrayBuffer available = ${typeof SharedArrayBuffer !== 'undefined'}`)
  if (!crossOriginIsolated) {
    log('PROBLEM: the COOP/COEP headers are missing. Check vite.config.ts and restart npm run dev.')
    return // everything below needs Wasm threads
  }

  // ---- Week one, task 2: C++ compiled to WebAssembly ----
  try {
    await runWasmCheck()
  } catch (err) {
    log(`Wasm check FAILED: ${err}`)
  }

  // ---- Week one, task 3: WebGPU compute shader ----
  try {
    await runWebGpuCheck()
  } catch (err) {
    log(`WebGPU check FAILED: ${err}`)
  }

  // ---- Week two: matrix multiply, three ways ----
  log('')
  log('Week two: matrix multiply correctness')
  try {
    const ok = await runCorrectnessCheck()
    passed.push(ok)
    if (ok) {
      benchButton.disabled = false
      log('Press "Run benchmark" to time all versions (takes about a minute).')
    }
  } catch (err) {
    log(`Correctness check FAILED: ${err}`)
  }

  // ---- Week three: CPU + GPU co-execution with fixed row splits ----
  log('')
  log('Week three: split check (GPU share 0%, 10%, 25%, 50%, 75%, 90%, 100%)')
  try {
    const ok = await runSplitCheck()
    passed.push(ok)
    if (ok) {
      splitButton.disabled = false
      log('Press "Run split benchmark" to time every split (takes a minute or two).')
    }
  } catch (err) {
    log(`Split check FAILED: ${err}`)
  }

  // ---- Week four: the runtime picks the split by itself ----
  log('')
  log('Week four: adaptive split check')
  try {
    const ok = await runAdaptiveCheck()
    passed.push(ok)
    if (ok) {
      adaptiveButton.disabled = false
      log('Press "Run adaptive benchmark" to compare adaptive with every fixed split (a few minutes).')
    }
  } catch (err) {
    log(`Adaptive check FAILED: ${err}`)
  }

  // ---- Week five: the final run ----
  log('')
  if (passed.length === 3 && passed.every(Boolean)) {
    const s = finalSettings()
    finalButton.disabled = false
    log(`Week five: all checks passed. "Run final benchmarks" will do ${s.repeats} repeats with a ${s.cooldownS} s cool-down` +
        (s.sizes ? ` at sizes ${s.sizes.join(', ')}.` : '.'))
  } else {
    log('Week five: fix the FAILED checks above before the final run.')
  }

  // ---- Week seven: bugs, overheads, when to split ----
  log('')
  for (const b of week7Buttons) b.disabled = false
  log('Week seven: press "Run bug checks" first (about a minute), then "Run overhead study" and "Run when-to-split study".')
  log('Each one saves its own JSON file (week7-bugs.json, week7-overheads.json, week7-when.json) when it finishes.')
}

// Week seven: runs one study with the other buttons off, then saves its JSON file.
async function runWeek7(name: string, label: string, study: () => Promise<object>): Promise<void> {
  const all = [benchButton, splitButton, adaptiveButton, finalButton, ...week7Buttons]
  const was = all.map((b) => b.disabled)
  for (const b of all) b.disabled = true
  log('')
  try {
    const result = await study()
    download(`week7-${name}.json`, JSON.stringify({ kind: name, ...result }, null, 2), 'application/json')
    log(`Saved week7-${name}.json to your Downloads folder.`)
  } catch (err) {
    log(`${label} FAILED: ${err}`)
  }
  all.forEach((b, i) => { b.disabled = was[i] })
}

bugsButton.addEventListener('click', () => runWeek7('bugs', 'Bug checks', runBugChecks))
overheadsButton.addEventListener('click', () => runWeek7('overheads', 'Overhead study', runOverheadStudy))
whenButton.addEventListener('click', () => runWeek7('when', 'When-to-split study', runWhenStudy))

// The Download buttons save whichever benchmark ran last.
let lastName = 'matmul-results'
let lastCsv = ''
let lastJson = ''

benchButton.addEventListener('click', async () => {
  benchButton.disabled = true
  log('')
  try {
    const { rows, info } = await runBenchmark()
    lastName = 'matmul-results'
    lastCsv = toCsv(rows)
    lastJson = JSON.stringify({ info, rows }, null, 2)
    csvButton.disabled = false
    jsonButton.disabled = false
  } catch (err) {
    log(`Benchmark FAILED: ${err}`)
  }
  benchButton.disabled = false
})

splitButton.addEventListener('click', async () => {
  splitButton.disabled = true
  log('')
  try {
    const { rows, info } = await runSplitBenchmark()
    lastName = 'split-results'
    lastCsv = splitToCsv(rows)
    lastJson = JSON.stringify({ info, rows }, null, 2)
    csvButton.disabled = false
    jsonButton.disabled = false
  } catch (err) {
    log(`Split benchmark FAILED: ${err}`)
  }
  splitButton.disabled = false
})

adaptiveButton.addEventListener('click', async () => {
  adaptiveButton.disabled = true
  log('')
  try {
    const { rows, info } = await runAdaptiveBenchmark()
    lastName = 'adaptive-results'
    lastCsv = adaptiveToCsv(rows)
    lastJson = JSON.stringify({ info, rows }, null, 2)
    csvButton.disabled = false
    jsonButton.disabled = false
  } catch (err) {
    log(`Adaptive benchmark FAILED: ${err}`)
  }
  adaptiveButton.disabled = false
})

finalButton.addEventListener('click', async () => {
  for (const b of [benchButton, splitButton, adaptiveButton, finalButton]) b.disabled = true
  log('')
  try {
    await runFinal() // saves its own files as it goes
  } catch (err) {
    log(`Final run FAILED: ${err}`)
  }
  for (const b of [benchButton, splitButton, adaptiveButton, finalButton]) b.disabled = false
})

csvButton.addEventListener('click', () => {
  download(`${lastName}.csv`, lastCsv, 'text/csv')
})

jsonButton.addEventListener('click', () => {
  download(`${lastName}.json`, lastJson, 'application/json')
})

main()
