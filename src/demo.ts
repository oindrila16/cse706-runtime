// The "Live demo" box: pick a matrix size, press the button, and the same multiply
// is done by the CPU alone, the GPU alone and the adaptive runtime.
//
// They run one after the other, each in its own block of runs, like the benchmarks.
// The first version of this demo took turns (CPU, GPU, adaptive, CPU, ...). That was
// unfair to the GPU: it slows down unless it runs steadily (see steady.ts), so at
// 1024 it looked more than twice as slow as in the benchmarks.
// The race on the page is a slow-motion replay, drawn after all the timing is finished.
import { randomMatrix, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { AdaptiveSplitter } from './adaptive.ts'
import { median, warmUp } from './steady.ts'

const TIMED_RUNS = 10    // each time shown is the median of 10 runs, as in the benchmarks
const ADAPTIVE_RUNS = 20 // adaptive runs after its calibration; the last 10 are the timed ones
const REPLAY_MS = 3000   // how long the slowest bar takes to grow

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
const button = $<HTMLButtonElement>('#demo-run')
const sizeBox = $<HTMLFieldSetElement>('#demo-sizes')
const status = $('#demo-status')
const show = (x: number) => `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ms`
const pause = () => new Promise((resolve) => setTimeout(resolve, 50)) // lets the page redraw, only between blocks
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0)) // between runs, as in the benchmarks

// ---- The button works only when all checks have passed and no experiment is running ----

let busy = false
const experiments = [...document.querySelectorAll<HTMLElement>('.exp')]
function updateButton(): void {
  if (busy) return
  const ready = !$<HTMLButtonElement>('#final').disabled && !experiments.some((e) => e.inert)
  button.disabled = !ready
  sizeBox.disabled = !ready
}
new MutationObserver(updateButton).observe($('#experiments'),
  { subtree: true, attributes: true, attributeFilter: ['disabled', 'inert'] })
updateButton()

// ---- The race ----

type Lane = { id: 'cpu' | 'gpu' | 'adaptive'; ms: number; share: number } // share: the GPU's part of the rows

function clearLanes(): void {
  for (const id of ['cpu', 'gpu', 'adaptive']) {
    $(`#lane-${id} .bar`).getAnimations().forEach((a) => a.cancel())
    $(`#lane-${id} .bar`).style.width = '0'
    $(`#lane-${id} .num`).textContent = ''
  }
  $('#demo-trace').textContent = ''
  $('#demo-trace-note').textContent = ''
  $('#demo-verdict').hidden = true
}

function drawTrace(learning: number[], after: number[]): void {
  const col = (share: number) => `<div><i class="gpu" style="flex:${share}"></i><i class="cpu" style="flex:${1 - share}"></i></div>`
  $('#demo-trace').innerHTML = learning.map(col).join('') + '<b></b>' + after.map(col).join('')
  $('#demo-trace-note').textContent = `Each column is one adaptive run. Before the gap: it tries GPU only, CPU only and splitting, then gets its choice up to speed (${learning.length} runs). After it: the next ${after.length} runs. The adaptive time above is from the last ${TIMED_RUNS}.`
}

// All bars grow at the same speed, so the fastest one stops first.
async function replay(lanes: Lane[]): Promise<void> {
  const slowest = Math.max(...lanes.map((l) => l.ms))
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches
  await Promise.all(lanes.map(async (l) => {
    const bar = $(`#lane-${l.id} .bar`)
    bar.innerHTML = `<i class="gpu" style="flex:${l.share}"></i><i class="cpu" style="flex:${1 - l.share}"></i>`
    const width = `${(100 * l.ms) / slowest}%`
    bar.style.width = width
    if (!still) await bar.animate([{ width: '0' }, { width }], { duration: (REPLAY_MS * l.ms) / slowest }).finished
    $(`#lane-${l.id} .num`).textContent = show(l.ms)
  }))
}

function verdict(n: number, cpu: number, gpu: number, adaptive: number, mode: string, share: number): string {
  if (mode !== 'split') {
    // It did the same work as one of the other two bars, so compare those two, not the timing noise.
    const [name, mine, otherName, other] = mode === 'cpu-only' ? ['CPU', cpu, 'GPU', gpu] : ['GPU', gpu, 'CPU', cpu]
    const start = `At ${n} × ${n}, the runtime chose not to split and gave every row to the ${name}.`
    if (mine > other * 1.05) return `${start} This time the ${otherName} alone was faster, so that was not the best choice.`
    if (other <= mine * 1.05) return `${start} Here the CPU alone and the GPU alone are about equally fast.`
    return `${start} Here the ${name} alone is ${(other / mine).toFixed(1)} times as fast as the ${otherName} alone.`
  }
  const best = Math.min(cpu, gpu)
  const bestName = cpu <= gpu ? 'CPU alone' : 'GPU alone'
  const percent = Math.round(Math.abs(1 - adaptive / best) * 100)
  const versus = adaptive < best * 0.95 ? `It took ${percent}% less time than the ${bestName}.`
    : adaptive <= best * 1.05 ? `Its time is within 5% of the ${bestName}, the faster single engine.`
    : `This time it took ${percent}% longer than the ${bestName}.`
  const g = Math.round(share * 100)
  return `At ${n} × ${n}, the runtime chose to split: ${g}% of the rows to the GPU and ${100 - g}% to the CPU. ${versus}`
}

async function runDemo(n: number): Promise<void> {
  const work = 2 * n ** 3
  const amount = work >= 1e9 ? `${(work / 1e9).toFixed(1)} billion` : `${Math.round(work / 1e6)} million`
  status.textContent = `Getting ready: ${amount} calculations for each multiply.`
  await pause()
  await initWasm()
  await initGpu()
  const threads = maxThreads()
  const seed = Math.floor(Math.random() * 1e6) // new numbers every time
  const A = randomMatrix(n, n, seed)
  const B = randomMatrix(n, n, seed + 1)

  // One engine alone: warm up until its time is steady, then the timed runs back to back.
  const alone = async (name: string, share: number) => {
    status.textContent = `${name}: warming up, then ${TIMED_RUNS} timed runs`
    await pause()
    const run = () => matmulSplit(A, B, n, n, n, share, threads)
    await warmUp(run)
    const times: number[] = []
    let C: Float32Array | null = null
    for (let i = 0; i < TIMED_RUNS; i++) {
      const r = await run()
      times.push(r.totalMs)
      C = r.C
      await breathe()
    }
    return { ms: median(times), C: C! }
  }
  const cpu = await alone('CPU only', 0)
  const gpu = await alone('GPU only', 1)

  status.textContent = 'Adaptive: trying GPU only, CPU only and splitting, then choosing'
  await pause()
  const splitter = new AdaptiveSplitter(threads)
  const learning: number[] = []
  await splitter.calibrate(A, B, n, n, n, 1, (r) => learning.push(r.gpuRows / n))
  const runs: Awaited<ReturnType<typeof splitter.run>>[] = []
  for (let i = 0; i < ADAPTIVE_RUNS; i++) {
    runs.push(await splitter.run(A, B, n, n, n))
    await breathe()
  }

  // The answers are checked after all the timing, so checking doesn't slow any run down.
  status.textContent = 'Checking the answers'
  await pause()
  const same = compare(gpu.C, cpu.C, n).ok && runs.every((r) => compare(r.C, cpu.C, n).ok)
  drawTrace(learning, runs.map((r) => r.gpuRows / n))
  const last = runs.slice(-TIMED_RUNS)
  const cpuMs = cpu.ms, gpuMs = gpu.ms, adaptiveMs = median(last.map((r) => r.totalMs))
  const share = splitter.mode === 'cpu-only' ? 0 : splitter.mode === 'gpu-only' ? 1 : median(last.map((r) => r.gpuRows / n))

  const lanes: Lane[] = [
    { id: 'cpu', ms: cpuMs, share: 0 },
    { id: 'gpu', ms: gpuMs, share: 1 },
    { id: 'adaptive', ms: adaptiveMs, share },
  ]
  const slower = REPLAY_MS / Math.max(...lanes.map((l) => l.ms))
  status.textContent = slower >= 2 ? `Replay, about ${Math.round(slower)} times slower than real life` : 'Replay'
  await replay(lanes)

  status.textContent = same
    ? 'Finished. The CPU, GPU and adaptive answers all match.'
    : 'WRONG: the answers do not match. Run the bug checks.'
  status.classList.toggle('wrong', !same)
  // If adaptive chose one engine but took clearly longer than that engine did alone, say so.
  const sameMs = splitter.mode === 'cpu-only' ? cpuMs : splitter.mode === 'gpu-only' ? gpuMs : Infinity
  const slowNote = adaptiveMs > sameMs * 1.1 ? ` The adaptive runs themselves took ${Math.round((adaptiveMs / sameMs - 1) * 100)}% longer this time.` : ''
  $('#demo-verdict').textContent = verdict(n, cpuMs, gpuMs, adaptiveMs, splitter.mode, share) + slowNote
  $('#demo-verdict').hidden = false
}

button.addEventListener('click', async () => {
  const n = Number($<HTMLInputElement>('#demo-sizes input:checked').value)
  busy = true
  button.disabled = sizeBox.disabled = true
  for (const e of experiments) e.inert = true // nothing else may run during the demo
  status.classList.remove('wrong')
  clearLanes()
  try {
    await runDemo(n)
  } catch (err) {
    status.textContent = `The demo stopped: ${err}`
    status.classList.add('wrong')
  }
  for (const e of experiments) e.inert = false
  busy = false
  updateButton()
})
