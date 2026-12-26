// Image blur, the second task: the weights, test pictures, the plain TypeScript
// reference and the comparison.
//
// A picture is one Uint8Array, row by row, with 4 bytes per pixel (red, green, blue, alpha).

export const RADIUS = 8 // each pixel is averaged with neighbours up to 8 away: a 17 x 17 window
const SIGMA = 3.2       // how quickly the weights fall off with distance

// The Gaussian ("bell curve") weights as whole numbers that add up to exactly 256.
// Whole numbers make every engine's answer identical, so the check below allows no error at all.
export const WEIGHTS: Uint8Array = (() => {
  const raw = Array.from({ length: 2 * RADIUS + 1 }, (_, i) => Math.exp(-((i - RADIUS) ** 2) / (2 * SIGMA ** 2)))
  const sum = raw.reduce((a, b) => a + b, 0)
  const w = raw.map((x) => Math.round((256 * x) / sum))
  w[RADIUS] += 256 - w.reduce((a, b) => a + b, 0) // rounding leftovers go to the middle pixel
  return new Uint8Array(w)
})()

// A picture of random pixels. The same seed always gives the same picture.
export function randomImage(W: number, H: number, seed: number): Uint8Array {
  const px = new Uint32Array(W * H)
  let s = seed >>> 0
  for (let i = 0; i < px.length; i++) {
    // "mulberry32", the same generator as in matrix.ts
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), s | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    px[i] = t ^ (t >>> 14)
  }
  return new Uint8Array(px.buffer)
}

// The reference: the full 17 x 17 window for every pixel, exactly as the definition says.
// It is slow, and on purpose it does not use the two-pass shortcut the fast versions use,
// so a mistake in that shortcut can't hide.
export function blurTS(img: Uint8Array, W: number, H: number): Uint8Array {
  const out = new Uint8Array(img.length)
  const clamp = (v: number, max: number) => Math.min(max, Math.max(0, v))
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let r = 32768, g = 32768, b = 32768, a = 32768 // half of 65536, to round to the nearest
      for (let j = -RADIUS; j <= RADIUS; j++) {
        const row = clamp(y + j, H - 1) * W
        for (let k = -RADIUS; k <= RADIUS; k++) {
          const w = WEIGHTS[j + RADIUS] * WEIGHTS[k + RADIUS]
          const i = (row + clamp(x + k, W - 1)) * 4
          r += w * img[i]; g += w * img[i + 1]; b += w * img[i + 2]; a += w * img[i + 3]
        }
      }
      const o = (y * W + x) * 4
      out[o] = r >> 16; out[o + 1] = g >> 16; out[o + 2] = b >> 16; out[o + 3] = a >> 16
    }
  }
  return out
}

// How many pixels differ. The right answer is always 0.
export function wrongPixels(got: Uint8Array, expected: Uint8Array): number {
  if (got.length !== expected.length) return Infinity
  const a = new Uint32Array(got.buffer, got.byteOffset, got.length / 4)
  const b = new Uint32Array(expected.buffer, expected.byteOffset, expected.length / 4)
  let wrong = 0
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) wrong++
  return wrong
}
