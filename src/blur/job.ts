// One side's part of a blur: which rows it works out, and which rows it needs to see for that.
//
// This is what makes blur different from matrix multiply. A row of C needs only its own row of A,
// but a blurred row also needs the 8 rows above and below it. So at the seam between the GPU's
// and the CPU's rows, each side also gets up to 8 of the other side's input rows ("halo" rows).
import { RADIUS } from './image.ts'

export type Job = {
  input: Uint8Array // the rows this side can see
  W: number         // width in pixels
  inRows: number    // number of rows in `input`
  first: number     // the first row of `input` to work out
  rows: number      // how many rows to work out
  out: Uint8Array   // this side's part of the finished picture; the result is written here
}

export function makeJob(img: Uint8Array, out: Uint8Array, W: number, H: number, begin: number, end: number): Job {
  const from = Math.max(0, begin - RADIUS), to = Math.min(H, end + RADIUS)
  return {
    input: img.subarray(from * W * 4, to * W * 4), W, inRows: to - from, first: begin - from, rows: end - begin,
    out: out.subarray(begin * W * 4, end * W * 4),
  }
}
