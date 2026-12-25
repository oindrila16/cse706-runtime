// The "Live demo" box: pick a matrix size, press the button, and the same multiply
// is done by the CPU alone, the GPU alone and the adaptive runtime.
//
// The three take turns (running them together would slow each other down). The race
// on the page is a slow-motion replay, drawn only after all the timing is finished.
import { randomMatrix, compare } from './matrix.ts'
import { initWasm, maxThreads } from './mm-wasm.ts'
import { initGpu } from './mm-gpu.ts'
import { matmulSplit } from './split.ts'
import { AdaptiveSplitter } from './adaptive.ts'

const TIMED_RUNS = 5     // each time shown is the median of 5 runs
const LEARNING_RUNS = 10 // the adaptive runtime's first runs, not timed
                         // (15 columns in style.css = 10 + 5)
const REPLAY_MS = 3000   // how long the slowest bar takes to grow

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
const button = $<HTMLButtonElement>('#demo-run')
const sizeBox = $<HTMLFieldSetElement>('#demo-sizes')
const status = $('#demo-status')
const show = (x: number) => `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ms`
const pause = () => new Promise((resolve) => setTimeout(resolve, 20)) // lets the page redraw between runs

function median(values: number[]): number {
  const s = [...values].sort((x, y) => x - y)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}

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

function addTrace(share: number): void {
  const col = document.createElement('div')
  col.innerHTML = `<i class="gpu" style="flex:${share}"></i><i class="cpu" style="flex:${1 - share}"></i>`
  $('#demo-trace').append(col)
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
    return mine <= other
      ? `${start} Here the ${name} alone is ${(other / mine).toFixed(1)} times as fast as the ${otherName} alone.`
      : `${start} This time the ${otherName} alone was faster, so that was not the best choice.`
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

  // First the runtime warms everything up and learns. Each column is one run.
  status.textContent = 'Adaptive: trying each option'
  await pause()
  const splitter = new AdaptiveSplitter(threads)
  await splitter.calibrate(A, B, n, n, n)
  $('#demo-trace-note').textContent = `How the adaptive runtime shared the rows in its ${LEARNING_RUNS + TIMED_RUNS} runs, first to last`
  const adaptiveRun = async () => {
    const r = await splitter.run(A, B, n, n, n)
    addTrace(r.gpuRows / n)
    return r
  }
  for (let i = 1; i <= LEARNING_RUNS; i++) {
    status.textContent = `Adaptive: learning, run ${i} of ${LEARNING_RUNS}`
    await pause()
    await adaptiveRun()
  }

  // Then the timed rounds. All three take a turn in each round, so they get the same conditions.
  const times = { cpu: [] as number[], gpu: [] as number[], adaptive: [] as number[] }
  const shares: number[] = []
  let same = true
  for (let i = 1; i <= TIMED_RUNS; i++) {
    status.textContent = `Timing all three: round ${i} of ${TIMED_RUNS}`
    await pause()
    const c = await matmulSplit(A, B, n, n, n, 0, threads)
    const g = await matmulSplit(A, B, n, n, n, 1, threads)
    const a = await adaptiveRun()
    times.cpu.push(c.totalMs)
    times.gpu.push(g.totalMs)
    times.adaptive.push(a.totalMs)
    shares.push(a.gpuRows / n)
    if (!compare(g.C, c.C, n).ok || !compare(a.C, c.C, n).ok) same = false
  }
  const cpuMs = median(times.cpu), gpuMs = median(times.gpu), adaptiveMs = median(times.adaptive)
  const share = splitter.mode === 'cpu-only' ? 0 : splitter.mode === 'gpu-only' ? 1 : median(shares)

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
  $('#demo-verdict').textContent = verdict(n, cpuMs, gpuMs, adaptiveMs, splitter.mode, share)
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
