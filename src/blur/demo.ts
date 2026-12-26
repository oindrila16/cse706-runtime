// The live demo of the blur page: one drawn picture, blurred by the CPU alone, the GPU alone and
// the adaptive runtime. Each has its own warmed-up block of runs, as in the timing tests.
import { median, warmUp } from '../steady.ts'
import { blurSplit } from './split.ts'
import { AdaptiveBlur } from './adaptive.ts'
import { maxThreads } from './wasm.ts'
import { wrongPixels } from './image.ts'

const TIMED = 10
const REPLAY_MS = 3000 // how long the slowest bar takes to grow
const CROP = 320       // the middle of the picture, shown at full size

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
const show = (x: number) => `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ms`
const pause = () => new Promise((resolve) => setTimeout(resolve, 50))

// Draws a simple landscape with some text and fine lines in the middle, where a blur is easy to see.
function drawPicture(n: number): Uint8Array {
  const canvas = new OffscreenCanvas(n, n)
  const c = canvas.getContext('2d', { willReadFrequently: true })!
  const sky = c.createLinearGradient(0, 0, 0, n)
  sky.addColorStop(0, '#2e75b6')
  sky.addColorStop(1, '#f7d9b0')
  c.fillStyle = sky
  c.fillRect(0, 0, n, n)
  c.translate(n / 2, n / 2)
  c.fillStyle = '#ffd34d'
  c.beginPath(); c.arc(95, -95, 38, 0, 7); c.fill()
  for (const [color, height, step] of [['#5b8f6a', 20, 190], ['#2f5d46', 75, 130]] as const) {
    c.fillStyle = color
    c.beginPath(); c.moveTo(-n, n)
    for (let x = -n; x <= n; x += step) c.lineTo(x, height + (Math.round(x / step) % 2 ? 0 : 60))
    c.lineTo(n, n); c.fill()
  }
  c.fillStyle = '#ffffff'
  c.font = '700 40px Montserrat, sans-serif'
  c.textAlign = 'center'
  c.fillText('CSE706', -40, -20)
  for (let i = 0; i < 20; i++) c.fillRect(-150 + i * 15, 110, 7, 34)
  return new Uint8Array(c.getImageData(0, 0, n, n).data.buffer)
}

function showMiddle(id: string, img: Uint8Array, n: number): void {
  const from = (n - CROP) / 2
  const crop = new ImageData(CROP, CROP)
  for (let y = 0; y < CROP; y++) {
    const start = ((from + y) * n + from) * 4
    crop.data.set(img.subarray(start, start + CROP * 4), y * CROP * 4)
  }
  $<HTMLCanvasElement>(id).getContext('2d')!.putImageData(crop, 0, 0)
}

// So the page shows the picture before the first race.
export async function showBefore(): Promise<void> {
  await document.fonts.load('700 40px Montserrat')
  showMiddle('#before', drawPicture(512), 512)
}

export function clearDemo(): void {
  for (const id of ['cpu', 'gpu', 'adaptive']) {
    $(`#lane-${id} .bar`).style.width = '0'
    $(`#lane-${id} .num`).textContent = ''
  }
  $('#demo-verdict').hidden = true
}

export async function runDemo(n: number, status: (text: string) => void): Promise<void> {
  const T = maxThreads()
  await document.fonts.load('700 40px Montserrat')
  const img = drawPicture(n)
  showMiddle('#before', img, n)

  const alone = async (name: string, share: number) => {
    status(`${name}: warming up, then ${TIMED} timed runs`)
    await pause()
    await warmUp(() => blurSplit(img, n, n, share, T))
    const times: number[] = []
    let out = img
    for (let i = 0; i < TIMED; i++) {
      const r = await blurSplit(img, n, n, share, T)
      times.push(r.totalMs)
      out = r.out
    }
    return { ms: median(times), out }
  }
  const cpu = await alone('CPU only', 0)
  const gpu = await alone('GPU only', 1)

  status('Adaptive: trying GPU only, CPU only and splitting, then choosing')
  await pause()
  const runtime = new AdaptiveBlur(T)
  let learning = 0
  await runtime.calibrate(img, n, n, () => { learning++ })
  const times: number[] = [], shares: number[] = []
  let out = img
  for (let i = 0; i < 2 * TIMED; i++) {
    const r = await runtime.run(img, n, n)
    times.push(r.totalMs)
    shares.push(r.gpuRows / n)
    out = r.out
  }
  const mode = runtime.mode
  const adaptive = { ms: median(times.slice(-TIMED)), out }
  const share = median(shares.slice(-TIMED))
  showMiddle('#after', out, n)

  // The race: a slow-motion replay, after all the timing. All bars grow at the same speed.
  const slowest = Math.max(cpu.ms, gpu.ms, adaptive.ms)
  status(`Replay, about ${Math.max(1, Math.round(REPLAY_MS / slowest))} times slower than real life`)
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches
  await Promise.all(([['cpu', cpu.ms, 0], ['gpu', gpu.ms, 1], ['adaptive', adaptive.ms, share]] as const).map(async ([id, ms, part]) => {
    const bar = $(`#lane-${id} .bar`)
    bar.innerHTML = `<i class="gpu" style="flex:${part}"></i><i class="cpu" style="flex:${1 - part}"></i>`
    bar.style.width = `${(100 * ms) / slowest}%`
    if (!still) await bar.animate([{ width: '0' }, { width: bar.style.width }], { duration: (REPLAY_MS * ms) / slowest }).finished
    $(`#lane-${id} .num`).textContent = show(ms)
  }))

  if (wrongPixels(cpu.out, gpu.out) || wrongPixels(cpu.out, adaptive.out)) throw new Error('WRONG: the three pictures are not the same')
  status('Finished. All three pictures are exactly the same, pixel for pixel.')
  const best = Math.min(cpu.ms, gpu.ms), slower = Math.max(cpu.ms, gpu.ms)
  const [name, other] = cpu.ms <= gpu.ms ? ['CPU', 'GPU'] : ['GPU', 'CPU']
  const close = slower <= best * 1.05
  let chose: string, versus: string
  if (mode === 'split') {
    const change = Math.round((adaptive.ms / best - 1) * 100)
    chose = `to split: ${Math.round(share * 100)}% of the rows to the GPU, the rest to the CPU`
    versus = Math.abs(change) <= 5 ? `Its time is within 5% of the ${name} alone, the faster single engine.`
      : `It took ${Math.abs(change)}% ${change < 0 ? 'less' : 'more'} time than the ${name} alone, the faster single engine.`
  } else {
    // It did the same work as one of the other two bars, so compare those two, not the timing noise.
    const mine = mode === 'cpu-only' ? 'CPU' : 'GPU'
    chose = `not to split and gave every row to the ${mine}`
    versus = close ? 'Here the CPU alone and the GPU alone are about equally fast.'
      : mine === name ? `Here the ${name} alone is ${(slower / best).toFixed(1)} times as fast as the ${other} alone.`
      : `This time the ${name} alone was faster, so that was not the best choice.`
  }
  $('#demo-verdict').textContent = `At ${n} × ${n}, after ${learning} learning runs, the runtime chose ${chose}. ${versus}`
  $('#demo-verdict').hidden = false
}
