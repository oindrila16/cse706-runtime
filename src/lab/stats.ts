// Small statistics helpers for the lab page, and the settings from the address bar.
import { median } from '../steady.ts'
export { median }

// The value below which a fraction q of the numbers lies (0.25 = first quartile).
export function quantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b)
  const pos = (s.length - 1) * q
  const low = Math.floor(pos)
  return s[low] + (s[Math.ceil(pos)] - s[low]) * (pos - low)
}

// The same seed always gives the same "random" numbers (mulberry32, as in ../matrix.ts).
export function generator(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), s | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function shuffled<T>(list: readonly T[], random: () => number): T[] {
  const a = [...list]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

export type Spread = {
  n: number; median: number
  q1: number; q3: number         // the middle half of the runs lies between these (the IQR)
  low: number; high: number      // 95% confidence interval of the median
}

// The confidence interval comes from a bootstrap: draw as many runs again from the measured
// ones (some twice, some not at all), take the median, repeat 1,000 times, and keep the middle 95%.
// It describes the noise inside one session. It says nothing about how much another day differs.
export function spread(values: number[]): Spread {
  const random = generator(706)
  const medians = Array.from({ length: 1000 }, () => median(values.map(() => values[Math.floor(random() * values.length)])))
  return { n: values.length, median: median(values), q1: quantile(values, 0.25), q3: quantile(values, 0.75),
    low: quantile(medians, 0.025), high: quantile(medians, 0.975) }
}

// lab.html?quick=1 : tiny sizes and few runs, only to see that everything works. Not for results.
export const QUICK = new URLSearchParams(location.search).has('quick')

export const breathe = () => new Promise((resolve) => setTimeout(resolve, 0))
export type Status = (text: string) => void
