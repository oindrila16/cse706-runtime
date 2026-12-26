// Answer checks for the blur. Every check compares whole pictures and allows 0 wrong pixels.
import { blurTS, randomImage, WEIGHTS, wrongPixels } from './image.ts'
import { blurGpu, gpuReady, initGpu, loseGpuForTest } from './gpu.ts'
import { blurWasm, initWasm, maxThreads, probeHeapTop } from './wasm.ts'
import { makeJob } from './job.ts'
import { blurSplit } from './split.ts'
import { AdaptiveBlur } from './adaptive.ts'

export type Check = { name: string; cases: number; failures: number; note: string }

const SHARES = [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]

// The full list, one check after the other. `quick` (when the page opens) does fewer random cases.
export async function runChecks(quick: boolean, report: (c: Check) => void): Promise<Check[]> {
  await initWasm()
  await initGpu()
  const T = maxThreads()
  const done: Check[] = []
  const add = (name: string, cases: number, failures: number, note = '') => {
    const c = { name, cases, failures, note }
    done.push(c)
    report(c)
  }

  // Can we trust the comparison itself? One changed bit in one pixel must be noticed.
  {
    const a = randomImage(50, 40, 1), b = a.slice()
    b[4321] ^= 1
    const ok = wrongPixels(a, a) === 0 && wrongPixels(a, b) === 1 && WEIGHTS.reduce((x, y) => x + y, 0) === 256
    add('The check itself notices one wrong pixel', 1, ok ? 0 : 1)
  }

  // Shapes that are easy to get wrong: smaller than the blur window, one pixel wide, odd sizes.
  {
    let cases = 0, bad = 0
    for (const [W, H] of [[1, 1], [1, 40], [40, 1], [3, 5], [16, 17], [17, 16], [20, 9], [33, 64], [127, 65]]) {
      const img = randomImage(W, H, W * 1000 + H), ref = blurTS(img, W, H)
      for (const share of SHARES) {
        cases++
        if (wrongPixels((await blurSplit(img, W, H, share, T)).out, ref)) bad++
      }
    }
    add('Tiny and odd-sized pictures at every GPU share', cases, bad)
  }

  // White must stay exactly white, black exactly black.
  {
    let bad = 0
    for (const v of [0, 255]) {
      const img = new Uint8Array(64 * 64 * 4).fill(v)
      for (const share of [0, 0.5, 1]) if (wrongPixels((await blurSplit(img, 64, 64, share, T)).out, img)) bad++
    }
    add('A plain black or white picture does not change', 6, bad)
  }

  // Random sizes, shares and thread counts.
  {
    const cases = quick ? 20 : 300
    let bad = 0, s = 706
    const rand = (max: number) => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s >>> 8) % max }
    const failed: string[] = []
    for (let i = 0; i < cases; i++) {
      const W = 1 + rand(160), H = 1 + rand(160), share = rand(101) / 100, threads = 1 + rand(T)
      const img = randomImage(W, H, i)
      if (wrongPixels((await blurSplit(img, W, H, share, threads)).out, blurTS(img, W, H))) {
        bad++
        failed.push(`${W}x${H} share ${share} threads ${threads}`)
      }
    }
    add('Random sizes, shares and thread counts', cases, bad, failed.slice(0, 5).join('; '))
  }

  // The adaptive runtime changes the share while it learns; every picture must still be right.
  {
    const n = 128, img = randomImage(n, n, 5), ref = blurTS(img, n, n)
    const runtime = new AdaptiveBlur(T)
    let cases = 0, bad = 0
    const look = (r: { out: Uint8Array }) => { cases++; if (wrongPixels(r.out, ref)) bad++ }
    await runtime.calibrate(img, n, n, look)
    for (let i = 0; i < 20; i++) look(await runtime.run(img, n, n))
    add('Adaptive runs, learning included', cases, bad)
  }
  if (quick) return done

  // Faults: a clear error or a clean fallback, never a wrong picture.
  {
    const n = 256, img = randomImage(n, n, 6), ref = blurTS(img, n, n)
    const job = () => { const out = new Uint8Array(img.length); return makeJob(img, out, n, n, 0, n) }
    const twice = async (run: (j: ReturnType<typeof job>) => Promise<unknown>) => {
      const j = job(), first = run(j)
      const error = await run(job()).then(() => '', String)
      await first
      return error.includes('already running') && wrongPixels(j.out, ref) === 0
    }
    add('Two GPU jobs at once: the second gets a clear error', 1, await twice((j) => blurGpu(j)) ? 0 : 1)
    add('Two CPU jobs at once: the second gets a clear error', 1, await twice((j) => blurWasm(j, T)) ? 0 : 1)

    // A picture that does not fit in the 256 MB of Wasm memory.
    const before = probeHeapTop()
    const big = new Uint8Array(8192 * 4096 * 4)
    const error = await blurSplit(big, 8192, 4096, 0, T).then(() => '', String)
    const works = wrongPixels((await blurSplit(img, n, n, 0, T)).out, ref) === 0
    add('Out of memory: clear error, and the next blur still works', 1, error.includes('out of memory') && works && probeHeapTop() <= before + 2 ** 20 ? 0 : 1)

    loseGpuForTest()
    for (let i = 0; i < 50 && gpuReady(); i++) await new Promise((r) => setTimeout(r, 20))
    const r = await blurSplit(img, n, n, 0.5, T)
    const tookOver = r.fallback && r.gpuRows === 0 && wrongPixels(r.out, ref) === 0
    await initGpu()
    const back = gpuReady() && wrongPixels((await blurSplit(img, n, n, 1, T)).out, ref) === 0
    add('GPU lost: the CPU takes over, then the GPU comes back', 2, +!tookOver + +!back)
  }

  // Many runs in a row: Wasm memory must not grow.
  {
    const before = probeHeapTop()
    let bad = 0
    for (let i = 0; i < 300; i++) {
      const W = 16 + ((i * 37) % 240), H = 16 + ((i * 53) % 240), img = randomImage(W, H, i)
      const r = await blurSplit(img, W, H, [0, 1, 0.4][i % 3], T)
      if (i % 25 === 0 && wrongPixels(r.out, blurTS(img, W, H))) bad++
    }
    const grew = probeHeapTop() - before
    add('300 runs in a row: right pictures, no memory leak', 13, bad + (grew > 2 ** 20 ? 1 : 0), `Memory moved by ${grew} bytes`)
  }
  return done
}
