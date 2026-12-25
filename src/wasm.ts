import { log } from './log.ts'

// hello.js and hello.wasm are made by ./build-wasm.sh from cpp/hello.cpp.
// hello.d.ts (also generated) tells TypeScript what functions it has.
import createHelloModule from './wasm/hello.js'

export async function runWasmCheck(): Promise<void> {
  // Download + start the Wasm module. This also starts 4 worker threads.
  const mod = await createHelloModule()

  // ---- SIMD: add two arrays inside Wasm memory ----
  const n = 8
  const bytes = n * 4 // a float is 4 bytes
  const aPtr = mod._malloc(bytes)
  const bPtr = mod._malloc(bytes)
  const outPtr = mod._malloc(bytes)

  // HEAPF32 is a Float32Array view of Wasm memory. Pointers are byte offsets,
  // so divide by 4 to get the index into HEAPF32.
  for (let i = 0; i < n; i++) {
    mod.HEAPF32[aPtr / 4 + i] = i       // 0, 1, 2, ...
    mod.HEAPF32[bPtr / 4 + i] = 10 * i  // 0, 10, 20, ...
  }
  mod._add_arrays(aPtr, bPtr, outPtr, n)
  const result = Array.from(mod.HEAPF32.subarray(outPtr / 4, outPtr / 4 + n))
  log(`Wasm SIMD add_arrays -> [${result.join(', ')}]`)

  mod._free(aPtr)
  mod._free(bPtr)
  mod._free(outPtr)

  // ---- Threads: sum 1..1,000,000 on 4 threads ----
  const total = mod._parallel_sum(1_000_000, 4)
  log(`Wasm parallel_sum(1..1000000, 4 threads) = ${total} (expected 500000500000)`)
  log(`Wasm memory is shared: ${mod.HEAPF32.buffer instanceof SharedArrayBuffer}`)
}
