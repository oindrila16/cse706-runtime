import './style.css'
import { log } from './log.ts'
import { runWasmCheck } from './wasm.ts'

async function main(): Promise<void> {
  // ---- Task 1: cross-origin isolation ----
  log(`crossOriginIsolated = ${crossOriginIsolated}`)
  log(`SharedArrayBuffer available = ${typeof SharedArrayBuffer !== 'undefined'}`)
  if (!crossOriginIsolated) {
    log('PROBLEM: the COOP/COEP headers are missing. Check vite.config.ts and restart npm run dev.')
  }

  // ---- Task 2: C++ compiled to WebAssembly ----
  // Wasm threads need SharedArrayBuffer, so skip this check if isolation is off.
  if (crossOriginIsolated) {
    try {
      await runWasmCheck()
    } catch (err) {
      log(`Wasm check FAILED: ${err}`)
    }
  } else {
    log('Wasm check SKIPPED: threads need crossOriginIsolated = true.')
  }
}

main()