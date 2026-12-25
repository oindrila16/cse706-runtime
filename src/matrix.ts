// Helpers for week two: making test matrices, the plain TypeScript
// reference multiply, and comparing two results.
//
// Every matrix is one Float32Array stored row by row ("row-major").
// A is M x K, B is K x N and C = A x B is M x N.
// The number in row r, column c of A is A[r * K + c].

// Makes a rows x cols matrix of random numbers between -1 and 1.
// The same seed always gives the same numbers, so runs can be repeated.
export function randomMatrix(rows: number, cols: number, seed: number): Float32Array {
  const m = new Float32Array(rows * cols)
  let s = seed >>> 0
  for (let i = 0; i < m.length; i++) {
    // "mulberry32", a tiny random number generator
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    const r = ((t ^ (t >>> 14)) >>> 0) / 4294967296 // 0 <= r < 1
    m[i] = 2 * r - 1
  }
  return m
}

// The reference answer: C = A x B in plain TypeScript.
// It is slow, but simple enough to trust. Sums are kept in 64-bit
// JavaScript numbers, so it is also the most accurate of the three versions.
export function matmulTS(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Float32Array {
  const C = new Float32Array(M * N)
  const row = new Float64Array(N) // one row of C while we add it up
  for (let i = 0; i < M; i++) {
    row.fill(0)
    for (let k = 0; k < K; k++) {
      const a = A[i * K + k]
      const bStart = k * N
      for (let j = 0; j < N; j++) row[j] += a * B[bStart + j]
    }
    C.set(row, i * N) // rounds to 32-bit floats
  }
  return C
}

// Compares a result with the reference.
// Floats are rounded slightly differently depending on the order the numbers
// are added in, so tiny differences are normal. We allow up to 1e-4 x K.
//
// Week seven bug fix: the old version kept the largest error with
// `if (!(err <= maxError)) maxError = err`. A NaN did set maxError to NaN, but the
// NEXT normal number then replaced it (anything compared with NaN is false), so a
// NaN was only caught if it was the very last number. Now any NaN fails at once.
// Infinity is allowed only where the reference has the same infinity.
export function compare(got: Float32Array, expected: Float32Array, K: number): { ok: boolean; maxError: number; tolerance: number } {
  const tolerance = 1e-4 * Math.max(K, 1)
  if (got.length !== expected.length) return { ok: false, maxError: Infinity, tolerance }
  let maxError = 0
  for (let i = 0; i < got.length; i++) {
    const g = got[i], e = expected[i]
    if (Number.isNaN(g) || Number.isNaN(e)) {
      if (Number.isNaN(g) && Number.isNaN(e)) continue // both NaN: they agree
      return { ok: false, maxError: NaN, tolerance }
    }
    if (!Number.isFinite(g) || !Number.isFinite(e)) {
      if (g === e) continue // the same infinity on both sides
      return { ok: false, maxError: Infinity, tolerance }
    }
    const err = Math.abs(g - e)
    if (err > maxError) maxError = err
  }
  return { ok: maxError <= tolerance, maxError, tolerance }
}
