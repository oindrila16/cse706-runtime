// Matrix multiply on the GPU with a tiled WGSL compute shader.

// Each workgroup works out one 16 x 16 tile of C. Its 256 threads first copy
// a 16 x 16 tile of A and of B into fast shared "workgroup" memory, then
// each thread uses them for its own number of C. This means each value of
// A and B is read from slow GPU memory 16 times less often.
const TILE = 16
const shaderCode = /* wgsl */ `
struct Dims { M : u32, K : u32, N : u32, pad : u32 }

@group(0) @binding(0) var<storage, read>       A    : array<f32>;
@group(0) @binding(1) var<storage, read>       B    : array<f32>;
@group(0) @binding(2) var<storage, read_write> C    : array<f32>;
@group(0) @binding(3) var<uniform>             dims : Dims;

const TILE : u32 = ${TILE}u;
var<workgroup> tileA : array<array<f32, ${TILE}>, ${TILE}>;
var<workgroup> tileB : array<array<f32, ${TILE}>, ${TILE}>;

@compute @workgroup_size(${TILE}, ${TILE})
fn main(@builtin(global_invocation_id) gid : vec3<u32>,
        @builtin(local_invocation_id)  lid : vec3<u32>) {
  let row = gid.y;   // which row of C this thread works out
  let col = gid.x;   // which column of C
  var sum = 0.0;

  let numTiles = (dims.K + TILE - 1u) / TILE;
  for (var t = 0u; t < numTiles; t++) {
    // Each thread copies one number of A and one of B into the tiles.
    // Outside the matrix (when sizes are not multiples of 16) we use 0.
    let aCol = t * TILE + lid.x;
    let bRow = t * TILE + lid.y;
    if (row < dims.M && aCol < dims.K) {
      tileA[lid.y][lid.x] = A[row * dims.K + aCol];
    } else {
      tileA[lid.y][lid.x] = 0.0;
    }
    if (bRow < dims.K && col < dims.N) {
      tileB[lid.y][lid.x] = B[bRow * dims.N + col];
    } else {
      tileB[lid.y][lid.x] = 0.0;
    }
    workgroupBarrier(); // wait until the whole tile is copied

    for (var k = 0u; k < TILE; k++) {
      sum += tileA[lid.y][k] * tileB[k][lid.x];
    }
    workgroupBarrier(); // wait before the tiles are overwritten
  }

  if (row < dims.M && col < dims.N) {
    C[row * dims.N + col] = sum;
  }
}
`

export type GpuResult = {
  C: Float32Array
  kernelMs: number | null // GPU time for the shader only (null if the browser can't measure it)
}

let device: GPUDevice | null = null
let pipeline: GPUComputePipeline | null = null
let hasTimestamps = false

// Week seven bug fix: the GPU can be "lost" (the Mac sleeps, the driver resets, the
// browser takes it back). Before, nothing noticed and every later run failed. Now we
// listen for it; split.ts then lets the CPU do all the rows until initGpu() runs again.
let lost = false
let lostReason = ''
export function gpuReady(): boolean { return device !== null && pipeline !== null && !lost }
export function gpuLostReason(): string { return lostReason }

// Week seven bug fix: there is one buffer for reading C back. Two runs at the same
// time would both try to "map" it and the second would crash with a confusing error.
// Now the second one gets a clear message instead.
let busy = false

// Gets the GPU and compiles the shader once. Returns how long that took.
export async function initGpu(): Promise<{ setupMs: number; timestamps: boolean }> {
  const t0 = performance.now()
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser')
  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) throw new Error('no GPU adapter found')

  // "timestamp-query" lets us time the shader on the GPU itself. Ask for it if we can.
  hasTimestamps = adapter.features.has('timestamp-query')
  // Buffers made for an earlier device can't be used with the new one: forget them.
  freeBuffers()
  const dev = await adapter.requestDevice({
    requiredFeatures: hasTimestamps ? ['timestamp-query'] : [],
  })
  device = dev
  lost = false
  lostReason = ''
  busy = false
  dev.lost.then((info) => {
    if (device !== dev) return // an old device we replaced on purpose
    lost = true
    lostReason = `${info.reason}: ${info.message}`
    buffers = null // they belonged to the lost device
  })
  pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: shaderCode }), entryPoint: 'main' },
  })
  return { setupMs: performance.now() - t0, timestamps: hasTimestamps }
}

// GPU buffers, kept and reused between runs because making them is slow.
// Week four: the adaptive split changes the number of GPU rows on almost every
// run, so the buffers are sized by how many numbers they can HOLD (capacity),
// not by one exact matrix size. They only get remade when a run needs more room.
type Buffers = {
  aCap: number; bCap: number; cCap: number // capacity, in numbers (floats)
  a: GPUBuffer; b: GPUBuffer; c: GPUBuffer; dims: GPUBuffer; read: GPUBuffer
  bindGroup: GPUBindGroup
  query?: GPUQuerySet; queryBuf?: GPUBuffer; queryRead?: GPUBuffer
}
let buffers: Buffers | null = null

function freeBuffers(): void {
  if (!buffers) return
  for (const buf of [buffers.a, buffers.b, buffers.c, buffers.dims, buffers.read, buffers.queryBuf, buffers.queryRead]) buf?.destroy()
  buffers.query?.destroy()
  buffers = null
}

function getBuffers(dev: GPUDevice, pipe: GPUComputePipeline, M: number, K: number, N: number): Buffers {
  const needA = M * K, needB = K * N, needC = M * N
  if (buffers && buffers.aCap >= needA && buffers.bCap >= needB && buffers.cCap >= needC) {
    // Big enough already. Only the sizes the shader reads change.
    dev.queue.writeBuffer(buffers.dims, 0, new Uint32Array([M, K, N, 0]))
    return buffers
  }
  // Too small: grow. Keep the old capacity if it was bigger, so sizes don't bounce.
  const aCap = Math.max(needA, buffers?.aCap ?? 0)
  const bCap = Math.max(needB, buffers?.bCap ?? 0)
  const cCap = Math.max(needC, buffers?.cCap ?? 0)
  freeBuffers() // throw the old, smaller buffers away
  const S = GPUBufferUsage
  // WebGPU buffers can't be 0 bytes, hence the Math.max(4, ...).
  const a = dev.createBuffer({ size: Math.max(4, aCap * 4), usage: S.STORAGE | S.COPY_DST })
  const b = dev.createBuffer({ size: Math.max(4, bCap * 4), usage: S.STORAGE | S.COPY_DST })
  const c = dev.createBuffer({ size: Math.max(4, cCap * 4), usage: S.STORAGE | S.COPY_SRC })
  const read = dev.createBuffer({ size: Math.max(4, cCap * 4), usage: S.MAP_READ | S.COPY_DST })
  const dims = dev.createBuffer({ size: 16, usage: S.UNIFORM | S.COPY_DST })
  dev.queue.writeBuffer(dims, 0, new Uint32Array([M, K, N, 0]))
  const bindGroup = dev.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: a } },
      { binding: 1, resource: { buffer: b } },
      { binding: 2, resource: { buffer: c } },
      { binding: 3, resource: { buffer: dims } },
    ],
  })
  buffers = { aCap, bCap, cCap, a, b, c, dims, read, bindGroup }
  if (hasTimestamps) {
    buffers.query = dev.createQuerySet({ type: 'timestamp', count: 2 })
    buffers.queryBuf = dev.createBuffer({ size: 16, usage: S.QUERY_RESOLVE | S.COPY_SRC })
    buffers.queryRead = dev.createBuffer({ size: 16, usage: S.MAP_READ | S.COPY_DST })
  }
  return buffers
}

// For the fault test: pretend the GPU was lost (destroys the device).
export function loseGpuForTest(): void {
  device?.destroy()
}

export async function matmulGpu(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<GpuResult> {
  if (!device || !pipeline) throw new Error('call initGpu() first')
  if (lost) throw new Error(`the GPU was lost (${lostReason}): call initGpu() again`)
  if (busy) throw new Error('a GPU job is already running: wait for it before starting another')
  busy = true
  try {
    return await runOnGpu(device, pipeline, A, B, M, K, N)
  } finally {
    busy = false
  }
}

async function runOnGpu(device: GPUDevice, pipeline: GPUComputePipeline, A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<GpuResult> {
  const bufs = getBuffers(device, pipeline, M, K, N)

  // 1. Upload A and B.
  device.queue.writeBuffer(bufs.a, 0, A)
  device.queue.writeBuffer(bufs.b, 0, B)

  // 2. Run the shader: one workgroup per 16 x 16 tile of C.
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass(
    bufs.query ? { timestampWrites: { querySet: bufs.query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
  )
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bufs.bindGroup)
  pass.dispatchWorkgroups(Math.ceil(N / TILE), Math.ceil(M / TILE))
  pass.end()

  // 3. Copy C (and the two timestamps) to buffers the CPU may read.
  encoder.copyBufferToBuffer(bufs.c, 0, bufs.read, 0, M * N * 4)
  if (bufs.query && bufs.queryBuf && bufs.queryRead) {
    encoder.resolveQuerySet(bufs.query, 0, 2, bufs.queryBuf, 0)
    encoder.copyBufferToBuffer(bufs.queryBuf, 0, bufs.queryRead, 0, 16)
  }
  device.queue.submit([encoder.finish()])

  // 4. Wait for the GPU and read C back.
  // The read buffer may be bigger than this C, so map only the first M * N numbers.
  await bufs.read.mapAsync(GPUMapMode.READ, 0, M * N * 4)
  const C = new Float32Array(bufs.read.getMappedRange(0, M * N * 4).slice(0))
  bufs.read.unmap()

  let kernelMs: number | null = null
  if (bufs.queryRead) {
    await bufs.queryRead.mapAsync(GPUMapMode.READ)
    const t = new BigUint64Array(bufs.queryRead.getMappedRange().slice(0))
    bufs.queryRead.unmap()
    if (t[1] > t[0]) kernelMs = Number(t[1] - t[0]) / 1e6 // nanoseconds to milliseconds
  }
  return { C, kernelMs }
}

// ---- Week seven: the same multiply, timed step by step (for the overhead study) ----
//
// The normal matmulGpu sends everything in one go, so we can't see how long each
// step takes. This version waits after each step (onSubmittedWorkDone), which makes
// it a little slower overall, but shows where the time goes. Use it only for the
// overhead study, never for the speed results.
export type GpuPhases = {
  buffersMs: number  // making (or reusing) the GPU buffers
  uploadMs: number   // copying A and B to the GPU, until the GPU has them
  kernelMs: number   // running the shader, seen from the page (submit until done)
  shaderMs: number | null // the shader alone, measured by the GPU itself (timestamps)
  readbackMs: number // copying C back and reading it in JavaScript
  totalMs: number
}

export async function matmulGpuPhased(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<{ C: Float32Array; phases: GpuPhases }> {
  if (!device || !pipeline || lost) throw new Error('GPU not ready: call initGpu() first')
  if (busy) throw new Error('a GPU job is already running')
  busy = true
  const dev = device, pipe = pipeline
  try {
    const t0 = performance.now()
    const bufs = getBuffers(dev, pipe, M, K, N)
    const t1 = performance.now()

    dev.queue.writeBuffer(bufs.a, 0, A)
    dev.queue.writeBuffer(bufs.b, 0, B)
    await dev.queue.onSubmittedWorkDone()
    const t2 = performance.now()

    const enc = dev.createCommandEncoder()
    const pass = enc.beginComputePass(
      bufs.query ? { timestampWrites: { querySet: bufs.query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
    )
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bufs.bindGroup)
    pass.dispatchWorkgroups(Math.ceil(N / TILE), Math.ceil(M / TILE))
    pass.end()
    if (bufs.query && bufs.queryBuf && bufs.queryRead) {
      enc.resolveQuerySet(bufs.query, 0, 2, bufs.queryBuf, 0)
      enc.copyBufferToBuffer(bufs.queryBuf, 0, bufs.queryRead, 0, 16)
    }
    dev.queue.submit([enc.finish()])
    await dev.queue.onSubmittedWorkDone()
    const t3 = performance.now()

    const enc2 = dev.createCommandEncoder()
    enc2.copyBufferToBuffer(bufs.c, 0, bufs.read, 0, M * N * 4)
    dev.queue.submit([enc2.finish()])
    await bufs.read.mapAsync(GPUMapMode.READ, 0, M * N * 4)
    const C = new Float32Array(bufs.read.getMappedRange(0, M * N * 4).slice(0))
    bufs.read.unmap()
    const t4 = performance.now()

    let shaderMs: number | null = null
    if (bufs.queryRead) {
      await bufs.queryRead.mapAsync(GPUMapMode.READ)
      const t = new BigUint64Array(bufs.queryRead.getMappedRange().slice(0))
      bufs.queryRead.unmap()
      if (t[1] > t[0]) shaderMs = Number(t[1] - t[0]) / 1e6
    }
    return { C, phases: { buffersMs: t1 - t0, uploadMs: t2 - t1, kernelMs: t3 - t2, shaderMs, readbackMs: t4 - t3, totalMs: t4 - t0 } }
  } finally {
    busy = false
  }
}
