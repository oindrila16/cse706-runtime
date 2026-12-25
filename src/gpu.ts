import { log } from './log.ts'

// WGSL compute shader: each GPU thread adds one pair of numbers.
const shaderCode = /* wgsl */ `
@group(0) @binding(0) var<storage, read>       a   : array<f32>;
@group(0) @binding(1) var<storage, read>       b   : array<f32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  let i = id.x;
  if (i < arrayLength(&out)) {
    out[i] = a[i] + b[i];
  }
}
`

export async function runWebGpuCheck(): Promise<void> {
  // 1. Is WebGPU available in this browser?
  if (!navigator.gpu) {
    log('WebGPU is NOT available in this browser. Use Chrome or Edge 113+, or Safari 26+.')
    return
  }

  // 2. Get an adapter (the physical GPU) and a device (our connection to it).
  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) {
    log('WebGPU: no GPU adapter found.')
    return
  }
  const device = await adapter.requestDevice()

  // 3. Input data on the CPU side.
  const n = 1000
  const a = new Float32Array(n)
  const b = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    a[i] = i
    b[i] = 2 * i
  }
  const size = a.byteLength // n * 4 bytes

  // 4. GPU buffers. STORAGE = shader can use it. COPY_DST = we can write into it.
  const aBuf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  const bBuf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  const outBuf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  // A separate buffer the CPU is allowed to read (map) after the GPU finishes.
  const readBuf = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

  device.queue.writeBuffer(aBuf, 0, a)
  device.queue.writeBuffer(bBuf, 0, b)

  // 5. Compile the shader and build a pipeline.
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: shaderCode }), entryPoint: 'main' },
  })

  // 6. Connect our buffers to binding 0, 1, 2 in the shader.
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: aBuf } },
      { binding: 1, resource: { buffer: bBuf } },
      { binding: 2, resource: { buffer: outBuf } },
    ],
  })

  // 7. Record the commands: run the shader, then copy the result to readBuf.
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bindGroup)
  pass.dispatchWorkgroups(Math.ceil(n / 64)) // 64 threads per workgroup
  pass.end()
  encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, size)
  device.queue.submit([encoder.finish()])

  // 8. Wait for the GPU, then read the numbers back.
  await readBuf.mapAsync(GPUMapMode.READ)
  const result = new Float32Array(readBuf.getMappedRange().slice(0))
  readBuf.unmap()

  // 9. Check every answer: a[i] + b[i] should be 3 * i.
  let wrong = 0
  for (let i = 0; i < n; i++) if (result[i] !== 3 * i) wrong++
  log(`WebGPU add: first values [${Array.from(result.slice(0, 5)).join(', ')}], last ${result[n - 1]}`)
  log(wrong === 0 ? `WebGPU check PASSED (${n} numbers correct)` : `WebGPU check FAILED: ${wrong} wrong values`)
}
