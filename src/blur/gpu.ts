// Image blur on the GPU, with two WGSL compute shaders: pass 1 across, pass 2 down.
// It follows the same steps as ../mm-gpu.ts.
import { RADIUS, WEIGHTS } from './image.ts'
import type { Job } from './job.ts'

// One line of shader code for each of the 17 weights, so the GPU doesn't have to look them up.
const taps = (line: (offset: number, weight: number) => string) =>
  Array.from(WEIGHTS, (w, i) => '  ' + line(i - RADIUS, w)).join('\n')

const GROUP = 16 // each workgroup does 16 x 16 pixels
const shaderCode = /* wgsl */ `
struct Params { W : i32, inRows : i32, first : i32, rows : i32 }

@group(0) @binding(0) var<storage, read>       image  : array<u32>;        // one pixel = 4 bytes in one u32
@group(0) @binding(1) var<storage, read_write> middle : array<vec2<u32>>;  // after pass 1: (red + blue, green + alpha)
@group(0) @binding(2) var<storage, read_write> result : array<u32>;
@group(0) @binding(3) var<uniform>             p      : Params;

// Past the edge of the picture, the edge pixel is used again.
fn pixel(x : i32, row : i32) -> vec2<u32> {
  let v = image[row + clamp(x, 0, p.W - 1)];
  // Two colors share one u32, 16 bits each. The largest sum is 255 x 256, so they never run into each other.
  return vec2<u32>(v & 0x00ff00ffu, (v >> 8u) & 0x00ff00ffu);
}

@compute @workgroup_size(${GROUP}, ${GROUP})
fn across(@builtin(global_invocation_id) id : vec3<u32>) {
  let x = i32(id.x);
  let y = i32(id.y);
  if (x >= p.W || y >= p.inRows) { return; }
  let row = y * p.W;
  var sum = vec2<u32>(0u);
${taps((o, w) => `sum += ${w}u * pixel(x + ${o}, row);`)}
  middle[row + x] = sum;
}

// The four colors of one pixel of pass 1, each in its own u32.
fn colors(x : i32, y : i32) -> vec4<u32> {
  let v = middle[clamp(y, 0, p.inRows - 1) * p.W + x];
  return vec4<u32>(v.x & 0xffffu, v.y & 0xffffu, v.x >> 16u, v.y >> 16u); // red, green, blue, alpha
}

@compute @workgroup_size(${GROUP}, ${GROUP})
fn down(@builtin(global_invocation_id) id : vec3<u32>) {
  let x = i32(id.x);
  let y = i32(id.y);
  if (x >= p.W || y >= p.rows) { return; }
  let mid = p.first + y;
  var sum = vec4<u32>(32768u); // half of 65536, to round to the nearest
${taps((o, w) => `sum += ${w}u * colors(x, mid + ${o});`)}
  let c = sum >> vec4<u32>(16u);
  result[y * p.W + x] = c.x | (c.y << 8u) | (c.z << 16u) | (c.w << 24u);
}
`

export type GpuPhases = { uploadMs: number; shaderMs: number; readbackMs: number }

type Buffers = {
  inCap: number; outCap: number // capacity in pixels; they only grow, as in ../mm-gpu.ts
  all: GPUBuffer[]
  image: GPUBuffer; result: GPUBuffer; params: GPUBuffer; read: GPUBuffer
  bindGroup: GPUBindGroup
}

let device: GPUDevice | null = null
let layout: GPUBindGroupLayout
let passes: GPUComputePipeline[] = []
let buffers: Buffers | null = null
let lost = false
let busy = false

export const gpuReady = () => device !== null && passes.length === 2 && !lost

export async function initGpu(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser')
  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) throw new Error('no GPU adapter found')
  freeBuffers()
  passes = []
  const dev = await adapter.requestDevice()
  device = dev
  lost = busy = false
  dev.lost.then(() => {
    if (device !== dev) return // an old device we replaced on purpose
    lost = true
    buffers = null
  })
  const module = dev.createShaderModule({ code: shaderCode })
  layout = dev.createBindGroupLayout({
    entries: (['read-only-storage', 'storage', 'storage', 'uniform'] as const).map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
  })
  const pipelineLayout = dev.createPipelineLayout({ bindGroupLayouts: [layout] })
  passes = await Promise.all(['across', 'down'].map((entryPoint) =>
    dev.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } })))
}

function freeBuffers(): void {
  buffers?.all.forEach((b) => b.destroy())
  buffers = null
}

function getBuffers(dev: GPUDevice, inPixels: number, outPixels: number): Buffers {
  if (buffers && buffers.inCap >= inPixels && buffers.outCap >= outPixels) return buffers
  const inCap = Math.max(inPixels, buffers?.inCap ?? 0)
  const outCap = Math.max(outPixels, buffers?.outCap ?? 0)
  freeBuffers()
  const S = GPUBufferUsage
  const image = dev.createBuffer({ size: inCap * 4, usage: S.STORAGE | S.COPY_DST })
  const middle = dev.createBuffer({ size: inCap * 8, usage: S.STORAGE })
  const result = dev.createBuffer({ size: outCap * 4, usage: S.STORAGE | S.COPY_SRC })
  const params = dev.createBuffer({ size: 16, usage: S.UNIFORM | S.COPY_DST })
  const read = dev.createBuffer({ size: outCap * 4, usage: S.MAP_READ | S.COPY_DST })
  const bindGroup = dev.createBindGroup({
    layout, entries: [image, middle, result, params].map((buffer, binding) => ({ binding, resource: { buffer } })),
  })
  return buffers = { inCap, outCap, all: [image, middle, result, params, read], image, result, params, read, bindGroup }
}

// For the fault test: pretend the GPU was lost.
export function loseGpuForTest(): void {
  device?.destroy()
}

// Blurs the job's rows. With `stepByStep` it waits after each step, so the steps can be timed.
// That makes it slower overall: use it only to see where the time goes, never for speed results.
export async function blurGpu(job: Job, stepByStep = false): Promise<GpuPhases> {
  const dev = device
  if (!dev || passes.length < 2) throw new Error('call initGpu() first')
  if (lost) throw new Error('the GPU was lost: call initGpu() again')
  if (busy) throw new Error('a GPU job is already running: wait for it before starting another')
  busy = true
  try {
    const { W, inRows, first, rows } = job
    const bytes = job.out.length
    const t0 = performance.now()

    // 1. Upload the picture rows.
    const b = getBuffers(dev, W * inRows, W * rows)
    dev.queue.writeBuffer(b.image, 0, job.input as Uint8Array<ArrayBuffer>)
    dev.queue.writeBuffer(b.params, 0, new Int32Array([W, inRows, first, rows]))
    if (stepByStep) await dev.queue.onSubmittedWorkDone()
    const t1 = performance.now()

    // 2. Run both passes. Pass 1 also does the halo rows, because pass 2 needs them.
    let encoder = dev.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setBindGroup(0, b.bindGroup)
    ;[inRows, rows].forEach((height, i) => {
      pass.setPipeline(passes[i])
      pass.dispatchWorkgroups(Math.ceil(W / GROUP), Math.ceil(height / GROUP))
    })
    pass.end()
    if (stepByStep) {
      dev.queue.submit([encoder.finish()])
      await dev.queue.onSubmittedWorkDone()
      encoder = dev.createCommandEncoder()
    }
    const t2 = performance.now()

    // 3. Read the result back, straight into this side's part of the finished picture.
    encoder.copyBufferToBuffer(b.result, 0, b.read, 0, bytes)
    dev.queue.submit([encoder.finish()])
    await b.read.mapAsync(GPUMapMode.READ, 0, bytes)
    job.out.set(new Uint8Array(b.read.getMappedRange(0, bytes)))
    b.read.unmap()
    return { uploadMs: t1 - t0, shaderMs: t2 - t1, readbackMs: performance.now() - t2 }
  } finally {
    busy = false
  }
}
