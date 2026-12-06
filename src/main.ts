import './style.css'
import { log } from './log.ts'
import { runWasmCheck } from './wasm.ts'
import { runWebGpuCheck } from './gpu.ts'
import { runCorrectnessCheck } from './check.ts'
import { runBenchmark, toCsv, download, type Row } from './bench.ts'

const benchButton = document.querySelector<HTMLButtonElement>('#bench')!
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
}

let lastRows: Row[] = []
let lastInfo: Record<string, unknown> = {}

benchButton.addEventListener('click', async () => {
  benchButton.disabled = true
  log('')
  try {
    const { rows, info } = await runBenchmark()
    lastRows = rows
    lastInfo = info
    csvButton.disabled = false
    jsonButton.disabled = false
  } catch (err) {
    log(`Benchmark FAILED: ${err}`)
  }
  benchButton.disabled = false
})

csvButton.addEventListener('click', () => {
  download('matmul-results.csv', toCsv(lastRows), 'text/csv')
})

jsonButton.addEventListener('click', () => {
  download('matmul-results.json', JSON.stringify({ info: lastInfo, rows: lastRows }, null, 2), 'application/json')
})

main()