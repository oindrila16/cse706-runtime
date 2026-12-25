// Week seven bug fix (bug 10): when is an engine up to speed?
//
// The week five results showed that the GPU changes speed. For exactly the same work
// (1024 x 1024, GPU only) its own clock measured 4.3 ms when GPU runs followed each
// other, but up to 9.9 ms in the first timed runs after split runs, and then it took
// about ten GPU-only runs to get back to 4.3 ms. So one run, or a few, says little.
// Everything that compares engines now repeats a run until its time stops improving.

//
// It can also stay slow for a while before it speeds up. In the live demo 12 runs (about
// 0.16 s) were sometimes too few, while a warm-up of 0.3 s was enough every time. So "the
// last few runs look the same" is not enough on its own: there is also a minimum time.

export const MIN_STEADY = 12 // GPU-only runs before we can tell
export const MIN_STEADY_OTHER = 6 // the CPU and a split don't need that long
export const MAX_STEADY = 100 // give up waiting after this many
const WARM_MS = 600          // GPU-only runs, and every warm-up, last at least this long in total
const WARM_MAX_MS = 1500     // and, for very slow runs, stops after this

export function median(values: number[]): number {
  const s = [...values].sort((x, y) => x - y)
  const m = Math.floor(s.length / 2)
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

// Is this option up to speed? True when the last 3 runs are no more than 3% faster than
// the 3 before them, and GPU-only runs have also gone on for long enough.
export function isSteady(times: number[], gpuOnly: boolean): boolean {
  if (times.length >= MAX_STEADY) return true
  if (times.length < (gpuOnly ? MIN_STEADY : MIN_STEADY_OTHER)) return false
  if (gpuOnly && times.reduce((a, b) => a + b, 0) < WARM_MS) return false
  return levelled(times)
}

function levelled(times: number[]): boolean {
  return median(times.slice(-3)) >= 0.97 * median(times.slice(-6, -3))
}

// The time to use for a finished trial.
export const steadyMs = (times: number[]) => median(times.slice(-3))

// Warm-up: repeats a run until it is steady, for at least 0.6 and at most about 1.5 seconds.
export async function warmUp(run: () => Promise<unknown>): Promise<number> {
  const times: number[] = []
  const start = performance.now()
  const passed = () => performance.now() - start
  const ready = () => times.length >= MIN_STEADY && passed() >= WARM_MS && levelled(times)
  while (!ready() && !(times.length >= 2 && passed() > WARM_MAX_MS)) {
    const t0 = performance.now()
    await run()
    times.push(performance.now() - t0)
  }
  return times.length
}
