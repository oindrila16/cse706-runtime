// Step 2: how much slower is the GPU after a pause?
//
// Part 1, pause length: the same GPU job again and again, with a pause of fixed length before each
//   run. Eight different jobs, because a pause may hurt calculating and copying differently.
// Part 2, kind of pause: what happens during the pause. If only an idle GPU slows down, tiny GPU
//   jobs during the pause should prevent it.
// Part 3, recovery: after one long pause, how many runs until the GPU is back to full speed?
//
// It uses only the GPU, so it also runs in browsers where the CPU part of the project does not.
import { randomMatrix } from '../matrix.ts'
import { initGpu as initMatmul, matmulGpu } from '../mm-gpu.ts'
import { initGpu as initBlur, blurGpu } from '../blur/gpu.ts'
import { makeJob } from '../blur/job.ts'
import { randomImage } from '../blur/image.ts'
import { warmUp } from '../steady.ts'
import { generator, median, QUICK, shuffled, type Status } from './stats.ts'

const PAUSES = QUICK ? [0, 5, 50] : [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] // ms
const ROUNDS = QUICK ? 1 : 2
const TIMED = QUICK ? 3 : 10
const SKIP = 2 // the first two paused runs still profit from the warm-up, so they are not counted
const KIND_PAUSES = QUICK ? [20] : [20, 100]
const RECOVERIES = QUICK ? 1 : 5
const RECOVERY_PAUSE = QUICK ? 100 : 1000
const RECOVERY_MS = 1000

export const KINDS = ['no pause', 'rest', 'page busy', 'CPU cores busy', 'tiny GPU jobs'] as const
export type Kind = typeof KINDS[number]

// total_ms: from starting the job to having its answer. shader_ms: the GPU's own clock (null if the
// browser has none). pause_ms: how long the pause really was, since timers are never exact.
export type PauseRow = { round: number; job: string; kind: Kind; wanted_ms: number; run: number; counted: boolean
  pause_ms: number; total_ms: number; shader_ms: number | null }
export type RecoveryRow = { job: string; repeat: number; run: number; since_ms: number; total_ms: number; shader_ms: number | null }
export type PauseSummary = { job: string; kind: Kind; wanted_ms: number; pause_ms: number; total_ms: number
  shader_ms: number | null; slowdown: number; shader_slowdown: number | null }
export type PauseResults = { timestamps: boolean; clockStepMs: number; loops: Record<string, number>
  rows: PauseRow[]; summary: PauseSummary[]; recovery: RecoveryRow[] }

type Job = { name: string; run: () => Promise<number | null> } // gives back the shader time

// ---- Two made-up GPU jobs: one only calculates, the other only reads memory ----

const shader = (body: string) => /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> data : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out  : array<f32>;
@group(0) @binding(2) var<uniform>             loops : vec4<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  var v = vec4<f32>(f32(id.x), 1.0, 2.0, 3.0);
  ${body}
  out[id.x] = v.x + v.y + v.z + v.w;
}`
const THREADS = 65536
const WORDS = QUICK ? 1 << 18 : 1 << 22 // vec4s in the big buffer: 64 MB, more than the GPU's caches hold
const CODE = {
  // Numbers stay small because fract() keeps only the part after the point.
  calculate: shader('for (var i = 0u; i < loops.x; i++) { v = fract(v * 1.37 + v.yzwx); } if (loops.y == 1u) { v += data[id.x]; }'),
  memory: shader(`for (var i = 0u; i < loops.x; i++) { v += data[(id.x + i * ${THREADS}u) % ${WORDS}u]; }`),
}

class MadeUpJobs {
  timestamps = false
  loops: Record<string, number> = {}
  private dev!: GPUDevice
  private out!: GPUBuffer
  private read!: GPUBuffer
  private uniform!: GPUBuffer
  private big!: GPUBuffer
  private query?: GPUQuerySet
  private times?: GPUBuffer
  private pipes: Record<string, GPUComputePipeline> = {}
  private groups: Record<string, GPUBindGroup> = {}
  private copyData = new Uint8Array(QUICK ? 1 << 18 : 1 << 24)
  private copyRead!: GPUBuffer

  async start(): Promise<void> {
    const adapter = await navigator.gpu?.requestAdapter()
    if (!adapter) throw new Error('no GPU found: this browser has no WebGPU, or it is switched off')
    this.timestamps = adapter.features.has('timestamp-query')
    const dev = this.dev = await adapter.requestDevice({ requiredFeatures: this.timestamps ? ['timestamp-query'] : [] })
    const S = GPUBufferUsage
    this.big = dev.createBuffer({ size: WORDS * 16, usage: S.STORAGE | S.COPY_DST | S.COPY_SRC })
    this.out = dev.createBuffer({ size: THREADS * 4, usage: S.STORAGE | S.COPY_SRC })
    this.uniform = dev.createBuffer({ size: 16, usage: S.UNIFORM | S.COPY_DST })
    this.read = dev.createBuffer({ size: 32, usage: S.MAP_READ | S.COPY_DST })
    this.copyRead = dev.createBuffer({ size: this.copyData.length, usage: S.MAP_READ | S.COPY_DST })
    if (this.timestamps) {
      this.query = dev.createQuerySet({ type: 'timestamp', count: 2 })
      this.times = dev.createBuffer({ size: 16, usage: S.QUERY_RESOLVE | S.COPY_SRC })
    }
    const layout = dev.createBindGroupLayout({ entries: (['storage', 'storage', 'uniform'] as const).map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) })
    for (const [name, code] of Object.entries(CODE)) {
      this.pipes[name] = await dev.createComputePipelineAsync({
        layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } })
      this.groups[name] = dev.createBindGroup({ layout, entries: [this.big, this.out, this.uniform]
        .map((buffer, binding) => ({ binding, resource: { buffer } })) })
    }
  }

  async run(name: string, loops: number, threads = THREADS): Promise<number | null> {
    const dev = this.dev
    dev.queue.writeBuffer(this.uniform, 0, new Uint32Array([loops, 0, 0, 0]))
    const enc = dev.createCommandEncoder()
    const pass = enc.beginComputePass(this.query ? { timestampWrites: { querySet: this.query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {})
    pass.setPipeline(this.pipes[name])
    pass.setBindGroup(0, this.groups[name])
    pass.dispatchWorkgroups(threads / 64)
    pass.end()
    enc.copyBufferToBuffer(this.out, 0, this.read, 0, 4)
    if (this.query && this.times) {
      enc.resolveQuerySet(this.query, 0, 2, this.times, 0)
      enc.copyBufferToBuffer(this.times, 0, this.read, 16, 16)
    }
    dev.queue.submit([enc.finish()])
    await this.read.mapAsync(GPUMapMode.READ)
    const t = new BigUint64Array(this.read.getMappedRange(16, 16).slice(0))
    this.read.unmap()
    return this.query && t[1] > t[0] ? Number(t[1] - t[0]) / 1e6 : null
  }

  // 16 MB to the GPU and back, with no shader at all.
  async copy(): Promise<null> {
    this.dev.queue.writeBuffer(this.big, 0, this.copyData)
    const enc = this.dev.createCommandEncoder()
    enc.copyBufferToBuffer(this.big, 0, this.copyRead, 0, this.copyData.length)
    this.dev.queue.submit([enc.finish()])
    await this.copyRead.mapAsync(GPUMapMode.READ)
    this.copyData.set(new Uint8Array(this.copyRead.getMappedRange()))
    this.copyRead.unmap()
    return null
  }

  // Finds how many loops take about `ms` when the GPU is at full speed, so the jobs are about as
  // long in every browser.
  async tune(name: string, ms: number): Promise<number> {
    let loops = 16
    for (let i = 0; i < 12; i++) {
      const times: number[] = []
      const run = async () => {
        const t0 = performance.now()
        await this.run(name, loops)
        times.push(performance.now() - t0)
      }
      if (i === 0) await warmUp(run)
      else for (let k = 0; k < 12; k++) await run()
      const got = median(times.slice(-6))
      if (got > ms * 0.8 && got < ms * 1.25) break
      loops = Math.max(1, Math.round(loops * Math.min(8, Math.max(1 / 8, ms / Math.max(got, 0.05)))))
    }
    return loops
  }

  stop(): void { this.dev?.destroy() }
}

// ---- What to do during a pause ----

// Workers that sleep until they are told to calculate, one for every CPU core but one.
class BusyCores {
  private flag = new Int32Array(new SharedArrayBuffer(4))
  private workers: Worker[] = []
  async start(): Promise<void> {
    const code = `onmessage = (e) => { const f = e.data; postMessage(0); let x = 0
      for (;;) { Atomics.wait(f, 0, 0); while (Atomics.load(f, 0) === 1) for (let i = 0; i < 1000; i++) x = Math.sqrt(x + i) } }`
    const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))
    await Promise.all(Array.from({ length: Math.max(1, navigator.hardwareConcurrency - 1) }, () => new Promise<void>((ready, fail) => {
      const w = new Worker(url)
      w.onmessage = () => ready()
      w.onerror = () => fail(new Error('a worker could not start'))
      w.postMessage(this.flag)
      this.workers.push(w)
    })))
    URL.revokeObjectURL(url)
  }
  set(busy: boolean): void {
    Atomics.store(this.flag, 0, busy ? 1 : 0)
    Atomics.notify(this.flag, 0)
  }
  stop(): void { this.workers.forEach((w) => w.terminate()) }
}

const rest = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))

// The smallest step of performance.now(). Browsers make this clock coarse on purpose, and not equally.
function clockStep(): number {
  let smallest = Infinity
  for (let i = 0; i < 50; i++) {
    const t = performance.now()
    let u = t
    while (u === t) u = performance.now()
    smallest = Math.min(smallest, u - t)
  }
  return smallest
}

// ---- The study ----

export async function pauseStudy(status: Status): Promise<PauseResults> {
  const made = new MadeUpJobs()
  const cores = new BusyCores()
  const results: PauseResults = { timestamps: false, clockStepMs: clockStep(), loops: {}, rows: [], summary: [], recovery: [] }
  try {
    status('Getting the GPU jobs ready')
    await made.start()
    await initMatmul()
    await initBlur()
    await cores.start()
    results.timestamps = made.timestamps
    const loops = results.loops = {
      'calculate, short': await made.tune('calculate', 2),
      'calculate, long': await made.tune('calculate', 20),
      'read memory': await made.tune('memory', 5),
    }
    const matrix = (n: number): Job => {
      const A = randomMatrix(n, n, 1), B = randomMatrix(n, n, 2)
      return { name: `matrix ${n}`, run: async () => (await matmulGpu(A, B, n, n, n)).kernelMs }
    }
    const pixels = QUICK ? 256 : 2048
    const img = randomImage(pixels, pixels, 1), blurred = new Uint8Array(img.length)
    const jobs: Job[] = [
      { name: 'calculate, short', run: () => made.run('calculate', loops['calculate, short']) },
      { name: 'calculate, long', run: () => made.run('calculate', loops['calculate, long']) },
      { name: 'read memory', run: () => made.run('memory', loops['read memory']) },
      { name: 'copy 16 MB', run: () => made.copy() },
      ...(QUICK ? [128, 256] : [512, 1024, 2048]).map(matrix),
      { name: `blur ${pixels}`, run: async () => { await blurGpu(makeJob(img, blurred, pixels, pixels, 0, pixels)); return null } },
    ]
    const main = [jobs[0], jobs[QUICK ? 4 : 5]] // the jobs for part 2 and 3

    const pause: Record<Kind, (ms: number) => Promise<void>> = {
      'no pause': async () => {},
      rest,
      'page busy': async (ms) => { const end = performance.now() + ms; while (performance.now() < end); },
      'CPU cores busy': async (ms) => { cores.set(true); await rest(ms); cores.set(false) },
      'tiny GPU jobs': async (ms) => { const end = performance.now() + ms; while (performance.now() < end) await made.run('calculate', 1, 64) },
    }

    // One block: warm up without pauses, then pause, run, pause, run...
    const block = async (round: number, job: Job, kind: Kind, wanted: number) => {
      await warmUp(job.run)
      let ended = performance.now()
      for (let i = 1; i <= TIMED + SKIP; i++) {
        await pause[kind](wanted)
        const t0 = performance.now()
        const shader_ms = await job.run()
        const t1 = performance.now()
        results.rows.push({ round, job: job.name, kind, wanted_ms: wanted, run: i, counted: i > SKIP, pause_ms: t0 - ended, total_ms: t1 - t0, shader_ms })
        ended = t1
      }
    }

    // The order is shuffled, so a laptop that slowly gets warm does not always hurt the same pause.
    const random = generator(1)
    type Block = [number, Job, Kind, number]
    const blocks: Block[] = []
    for (let round = 1; round <= ROUNDS; round++) {
      blocks.push(...shuffled(jobs.flatMap((job) => PAUSES.map((ms): Block => [round, job, ms ? 'rest' : 'no pause', ms])), random))
      blocks.push(...shuffled(main.flatMap((job) => KIND_PAUSES.flatMap((ms) =>
        KINDS.slice(2).map((kind): Block => [round, job, kind, ms]))), random))
    }
    for (const [i, b] of blocks.entries()) {
      status(`Pause test, ${i + 1} of ${blocks.length}: ${b[1].name}, ${b[3] ? `${b[3]} ms pause (${b[2]})` : 'no pause'}`)
      await rest(0)
      await block(...b)
    }

    for (let repeat = 1; repeat <= RECOVERIES; repeat++) {
      for (const job of main) {
        status(`Recovery after a pause, ${repeat} of ${RECOVERIES}: ${job.name}`)
        await warmUp(job.run)
        await rest(RECOVERY_PAUSE)
        const start = performance.now()
        for (let run = 1; performance.now() - start < RECOVERY_MS; run++) {
          const t0 = performance.now()
          const shader_ms = await job.run()
          results.recovery.push({ job: job.name, repeat, run, since_ms: t0 - start, total_ms: performance.now() - t0, shader_ms })
        }
      }
    }
    results.summary = summarize(results.rows)
    return results
  } finally {
    made.stop()
    cores.stop()
  }
}

function summarize(rows: PauseRow[]): PauseSummary[] {
  const counted = rows.filter((r) => r.counted)
  const mid = (list: PauseRow[]) => {
    const shaders = list.map((r) => r.shader_ms).filter((x) => x !== null)
    return { pause_ms: median(list.map((r) => r.pause_ms)), total_ms: median(list.map((r) => r.total_ms)), shader_ms: shaders.length ? median(shaders) : null }
  }
  const out: PauseSummary[] = []
  for (const job of new Set(counted.map((r) => r.job))) {
    const mine = counted.filter((r) => r.job === job)
    const base = mid(mine.filter((r) => r.kind === 'no pause'))
    for (const key of new Set(mine.map((r) => `${r.kind}|${r.wanted_ms}`))) {
      const [kind, ms] = key.split('|') as [Kind, string]
      const m = mid(mine.filter((r) => r.kind === kind && r.wanted_ms === Number(ms)))
      out.push({ job, kind, wanted_ms: Number(ms), ...m, slowdown: m.total_ms / base.total_ms,
        shader_slowdown: m.shader_ms !== null && base.shader_ms ? m.shader_ms / base.shader_ms : null })
    }
  }
  return out.sort((a, b) => a.wanted_ms - b.wanted_ms)
}
