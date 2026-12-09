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

const benchButton = document.querySelector<HTMLButtonElement>('#bench')!
const splitButton = document.querySelector<HTMLButtonElement>('#splitbench')!
const adaptiveButton = document.querySelector<HTMLButtonElement>('#adaptivebench')!
const csvButton = document.querySelector<HTMLButtonElement>('#csv')!
const jsonButton = document.querySelector<HTMLButtonElement>('#json')!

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
    if (ok) {
      adaptiveButton.disabled = false
      log('Press "Run adaptive benchmark" to compare adaptive with every fixed split (a few minutes).')
    }
  } catch (err) {
    log(`Adaptive check FAILED: ${err}`)
  }
}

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

csvButton.addEventListener('click', () => {
  download(`${lastName}.csv`, lastCsv, 'text/csv')
})

jsonButton.addEventListener('click', () => {
  download(`${lastName}.json`, lastJson, 'application/json')
})

main()