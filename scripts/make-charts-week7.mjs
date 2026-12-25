// Week seven: charts and a summary for the bug checks, the overhead study and the
// when-to-split study.
//
//   npm run charts7                       (reads results/week7/)
//   npm run charts7 -- some/other/folder
//
// Reads week7-bugs.json, week7-overheads.json and week7-when.json (if there are
// several copies, like "week7-when (1).json", the newest one is used) and writes,
// into <folder>/charts/:
//   5-gpu-overheads.svg/.png      where the GPU's time goes, by size
//   6-wasm-overheads.svg/.png     where the CPU's (Wasm) time goes, by size
//   7-fixed-cost-fit.svg/.png     measured time vs the "fixed cost + work / speed" fit
//   8-decision-map.svg/.png       which option wins, by size and CPU thread count
//   9-interference.svg/.png       adaptive vs fixed when a background load comes and goes
//   summary-week7.md              the tables behind the charts + the when / when-not guideline
import fs from 'node:fs'
import path from 'node:path'
import { Resvg } from '@resvg/resvg-js'

const folder = path.resolve(process.argv[2] ?? 'results/week7')
const outDir = path.join(folder, 'charts')
if (!fs.existsSync(folder)) {
  console.error(`No folder ${folder}. Move your week7-*.json files there first (see the guide).`)
  process.exit(1)
}
function newest(kind) {
  const files = fs.readdirSync(folder).filter((f) => new RegExp(`^week7-${kind}( \\(\\d+\\))?\\.json$`).test(f))
  if (!files.length) return null
  files.sort((a, b) => fs.statSync(path.join(folder, b)).mtimeMs - fs.statSync(path.join(folder, a)).mtimeMs)
  console.log(`Using ${files[0]}`)
  return JSON.parse(fs.readFileSync(path.join(folder, files[0]), 'utf8'))
}
const bugs = newest('bugs'), over = newest('overheads'), when = newest('when')
if (!bugs && !over && !when) {
  console.error(`No week7-*.json files in ${folder}.`)
  process.exit(1)
}
fs.mkdirSync(outDir, { recursive: true })

const median = (v) => {
  const s = [...v].sort((x, y) => x - y)
  const m = Math.floor(s.length / 2)
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}
const uniq = (v) => [...new Set(v)].sort((a, b) => a - b)
const pct = (x) => `${(x * 100).toFixed(0)}%`
const f2 = (x) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x >= 1 ? x.toFixed(2) : x.toFixed(3))
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
function browserName(ua) {
  const m = ua.match(/(Edg|Chrome|Firefox|Version)\/(\d+)/)
  if (!m) return 'browser'
  return `${{ Edg: 'Edge', Chrome: 'Chrome', Firefox: 'Firefox', Version: 'Safari' }[m[1]]} ${m[2]}`
}
const machineOf = (info) => `${browserName(info.userAgent)}, ${info.cpuThreads} CPU threads, ${info.date.slice(0, 10)}`

// ---------------------------------------------------------------- chart drawing (plain SVG)

// Colors: categorical slots in fixed order, an ordinal blue ramp for sizes (small = light),
// gray text and grid. Light background, because these go on slides and in the report.
const C = {
  surface: '#ffffff', text: '#191919', text2: '#666666', grid: '#e6e6e6', axis: '#9c9c9c',
  series: ['#257de0', '#f47230', '#00b894', '#f2a600'],
  sizeRamp: ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96', '#0e3d7e'],
}
const FONT = 'Helvetica Neue, Helvetica, Arial, sans-serif'
const W = 1280, H = 720 // 16:9, the shape of a slide
const PAD = { left: 100, right: 190, top: 130, bottom: 110 }

function sizeColors(sizes) {
  // Spread the sizes over the ramp, keeping the lightest step for the smallest size.
  const r = C.sizeRamp
  return Object.fromEntries(sizes.map((s, i) => [s, r[sizes.length === 1 ? 3 : Math.round((i * (r.length - 1)) / (sizes.length - 1))]]))
}

// A y axis: linear from 0, or log (powers of 10, with 2 and 5 between when there's room).
function yScale(values, { log = false, from0 = true, min: forcedMin, max: forcedMax } = {}) {
  const top = PAD.top, bottom = H - PAD.bottom
  if (log) {
    // Axis ends snap to 1, 2 or 5 times a power of 10, so there's no empty decade.
    const steps = []
    for (let e = -4; e <= 6; e++) steps.push(10 ** e, 2 * 10 ** e, 5 * 10 ** e)
    const lo = [...steps].reverse().find((v) => v <= Math.min(...values) * 0.95) ?? steps[0]
    const hi = steps.find((v) => v >= Math.max(...values) * 1.05) ?? steps[steps.length - 1]
    const y = (v) => bottom - (Math.log10(v / lo) / Math.log10(hi / lo)) * (bottom - top)
    const decades = Math.log10(hi / lo)
    const ticks = steps.filter((v) => v >= lo * 0.999 && v <= hi * 1.001 && (decades <= 3 || Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9))
      .map((v) => +v.toPrecision(1))
    return { y, ticks }
  }
  let lo = from0 ? 0 : Math.min(...values), hi = Math.max(...values)
  if (forcedMin !== undefined) lo = forcedMin
  if (forcedMax !== undefined) hi = forcedMax
  const step0 = (hi - lo) / 5
  const mag = 10 ** Math.floor(Math.log10(step0 || 1))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? 10 * mag
  hi = Math.ceil(hi / step) * step
  lo = Math.floor(lo / step) * step
  const y = (v) => bottom - ((v - lo) / (hi - lo || 1)) * (bottom - top)
  const ticks = []
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toFixed(10))
  return { y, ticks }
}

function frame({ title, subtitle, note, yLabel, yTicks, y, tickFmt = (v) => String(v) }) {
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="${FONT}">`,
    `<rect width="${W}" height="${H}" fill="${C.surface}"/>`,
    `<text x="${PAD.left - 60}" y="52" font-size="30" font-weight="600" fill="${C.text}">${esc(title)}</text>`,
    `<text x="${PAD.left - 60}" y="88" font-size="20" fill="${C.text2}">${esc(subtitle)}</text>`,
  ]
  for (const t of yTicks) {
    const yy = y(t).toFixed(1)
    parts.push(`<line x1="${PAD.left}" x2="${W - PAD.right}" y1="${yy}" y2="${yy}" stroke="${C.grid}" stroke-width="1"/>`)
    parts.push(`<text x="${PAD.left - 12}" y="${yy}" dy="6" font-size="17" text-anchor="end" fill="${C.text2}">${esc(tickFmt(t))}</text>`)
  }
  parts.push(`<text transform="translate(${PAD.left - 75} ${(PAD.top + H - PAD.bottom) / 2}) rotate(-90)" font-size="18" text-anchor="middle" fill="${C.text2}">${esc(yLabel)}</text>`)
  parts.push(`<text x="${PAD.left - 60}" y="${H - 22}" font-size="15" fill="${C.text2}">${esc(note)}</text>`)
  return parts
}

function xAxis(parts, ticks, xLabel) {
  const base = H - PAD.bottom
  parts.push(`<line x1="${PAD.left}" x2="${W - PAD.right}" y1="${base}" y2="${base}" stroke="${C.axis}" stroke-width="1"/>`)
  for (const { x, label } of ticks) {
    parts.push(`<text x="${x.toFixed(1)}" y="${base + 28}" font-size="17" text-anchor="middle" fill="${C.text2}">${esc(label)}</text>`)
  }
  parts.push(`<text x="${(PAD.left + W - PAD.right) / 2}" y="${base + 62}" font-size="18" text-anchor="middle" fill="${C.text2}">${esc(xLabel)}</text>`)
}

// Legend in one row under the subtitle. Items: { label, color, kind: 'line' | 'box' }
function legend(parts, items) {
  let x = PAD.left
  for (const it of items) {
    if (it.kind === 'box') parts.push(`<rect x="${x}" y="105" width="16" height="16" rx="3" fill="${it.color}"/>`)
    else parts.push(`<line x1="${x}" x2="${x + 22}" y1="113" y2="113" stroke="${it.color}" stroke-width="3" stroke-linecap="round"/><circle cx="${x + 11}" cy="113" r="4.5" fill="${it.color}" stroke="${C.surface}" stroke-width="2"/>`)
    parts.push(`<text x="${x + 30}" y="119" font-size="17" fill="${C.text}">${esc(it.label)}</text>`)
    x += 30 + it.label.length * 8.6 + 30
  }
}

// Labels at the right end of lines, nudged apart so they don't overlap.
function endLabels(parts, items) { // { x, y, label }
  const sorted = [...items].sort((a, b) => a.y - b.y)
  for (let i = 1; i < sorted.length; i++) sorted[i].y = Math.max(sorted[i].y, sorted[i - 1].y + 22)
  // If the stack ran off the bottom of the plot, push it back up.
  const floor = H - PAD.bottom - 6
  for (let i = sorted.length - 1; i >= 0; i--) {
    const limit = i === sorted.length - 1 ? floor : sorted[i + 1].y - 22
    sorted[i].y = Math.min(sorted[i].y, limit)
  }
  for (const it of sorted) parts.push(`<text x="${it.x + 14}" y="${it.y.toFixed(1)}" dy="6" font-size="17" fill="${C.text}">${esc(it.label)}</text>`)
}

function line(parts, pts, color) { // pts: [{x, y, lo?, hi?}] in pixels
  for (const p of pts) {
    if (p.lo !== undefined && Math.abs(p.lo - p.hi) > 1) {
      parts.push(`<line x1="${p.x.toFixed(1)}" x2="${p.x.toFixed(1)}" y1="${p.lo.toFixed(1)}" y2="${p.hi.toFixed(1)}" stroke="${color}" stroke-width="2" stroke-opacity="0.55"/>`)
    }
  }
  const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
  parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`)
  for (const p of pts) parts.push(`<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${p.big ? 8 : 5}" fill="${color}" stroke="${C.surface}" stroke-width="2"/>`)
}

function save(name, parts) {
  parts.push('</svg>')
  const svg = parts.join('\n')
  fs.writeFileSync(path.join(outDir, `${name}.svg`), svg)
  const png = new Resvg(svg, { fitTo: { mode: 'zoom', value: 2 }, font: { loadSystemFonts: true, defaultFontFamily: 'Helvetica' } }).render().asPng()
  fs.writeFileSync(path.join(outDir, `${name}.png`), png)
  console.log(`  wrote charts/${name}.svg and .png`)
}


// ---------------------------------------------------------------- extra drawing helpers

// A stacked bar from the bottom up. segs: [{ value (0..1), color }]
function stackedBar(parts, x, w, y, segs) {
  let acc = 0
  for (const s of segs) {
    if (s.value <= 0) continue
    const top = y(acc + s.value), bottom = y(acc)
    parts.push(`<rect x="${x.toFixed(1)}" y="${top.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(0.5, bottom - top - 1).toFixed(1)}" fill="${s.color}"/>`)
    if (bottom - top > 24 && s.value >= 0.08) {
      parts.push(`<text x="${(x + w / 2).toFixed(1)}" y="${((top + bottom) / 2).toFixed(1)}" dy="6" font-size="15" text-anchor="middle" fill="#ffffff">${pct(s.value)}</text>`)
    }
    acc += s.value
  }
}

const md = ['# CSE706 week seven results', '']
const guide = [] // the when / when-not guideline, sentence by sentence

// ---------------------------------------------------------------- bugs

if (bugs) {
  const cases = bugs.tests.reduce((s, t) => s + t.cases, 0)
  const fails = bugs.tests.reduce((s, t) => s + t.failures, 0)
  md.push('## Bug checks', '', `${bugs.tests.length} tests, ${cases} cases, ${fails} failures (${machineOf(bugs.info)}; fuzz ${bugs.info.fuzz}, stress ${bugs.info.stress}).`, '')
  md.push('| Group | Test | Passed | Finding |', '|---|---|---|---|')
  for (const t of bugs.tests) md.push(`| ${t.part} | ${t.name} | ${t.cases - t.failures} of ${t.cases} | ${t.note || '-'} |`)
  md.push('')
}

// ---------------------------------------------------------------- overheads

if (over) {
  const machine = machineOf(over.info)
  const sizes = uniq(over.rows.map((r) => r.n))
  const T = over.info.cpuThreads
  const W = 1280, plotW = W - PAD.left - PAD.right
  // The browser rounds the GPU's own clock to steps of about 0.066 ms, so for small sizes the shader
  // time comes back empty: count it as 0. The rest of the "kernel" step is waiting for the GPU.
  if (over.rows.some((r) => r.engine === 'gpu' && r.shader_ms !== null)) {
    for (const r of over.rows) if (r.engine === 'gpu') {
      r.shader_ms = Math.min(r.kernel_ms, r.shader_ms ?? 0)
      r.gpu_wait_ms = r.kernel_ms - r.shader_ms
    }
  } else for (const r of over.rows) if (r.engine === 'gpu') { r.shader_ms = r.kernel_ms; r.gpu_wait_ms = 0 }
  const med = (engine, n, key) => median(over.rows.filter((r) => r.engine === engine && r.n === n && r[key] !== null).map((r) => r[key]))

  const breakdown = (engine, keys) => sizes.map((n) => {
    const vals = keys.map((k) => (k.key === 'other' ? 0 : Math.max(0, med(engine, n, k.key))))
    const total = med(engine, n, 'total_ms')
    const other = Math.max(0, total - vals.reduce((s, v) => s + v, 0))
    const all = keys.map((k, i) => (k.key === 'other' ? other : vals[i]))
    const sum = all.reduce((s, v) => s + v, 0) || 1
    return { n, total, parts: keys.map((k, i) => ({ ...k, ms: all[i], value: all[i] / sum })) }
  })

  const drawBreakdown = (name, title, subtitle, keys, data) => {
    const { y, ticks } = yScale([0, 1], { from0: true, max: 1 })
    const parts = frame({ title, subtitle, note: `${machine}. Median of ${over.info.timedRuns} runs per size, each step timed on its own.`,
      yLabel: 'Share of the time', yTicks: ticks, y, tickFmt: (v) => pct(v) })
    legend(parts, keys.map((k) => ({ label: k.label, color: k.color, kind: 'box' })))
    const groupW = plotW / data.length
    const barW = Math.min(90, groupW * 0.6)
    xAxis(parts, data.map((d, i) => ({ x: PAD.left + groupW * (i + 0.5), label: `${d.n}: ${f2(d.total)} ms` })), 'Matrix size n: total time per multiply')
    data.forEach((d, i) => {
      const x = PAD.left + groupW * (i + 0.5) - barW / 2
      stackedBar(parts, x, barW, y, d.parts)
    })
    save(name, parts)
  }

  const gpuKeys = [
    { key: 'shader_ms', label: 'Shader (useful work)', color: C.series[0] },
    { key: 'gpu_wait_ms', label: 'Waiting for the GPU', color: '#8a63c9' },
    { key: 'upload_ms', label: 'Upload A, B', color: C.series[1] },
    { key: 'readback_ms', label: 'Read C back', color: C.series[2] },
    { key: 'other', label: 'Other', color: '#b5b5b5' },
  ]
  const wasmKeys = [
    { key: 'wait_ms', label: 'Threads computing (useful work)', color: C.series[0] },
    { key: 'copy_in_ms', label: 'Copy A, B in', color: C.series[1] },
    { key: 'copy_out_ms', label: 'Copy C out', color: C.series[2] },
    { key: 'start_ms', label: 'Start threads', color: C.series[3] },
    { key: 'other', label: 'Other', color: '#b5b5b5' },
  ]
  const gpuData = breakdown('gpu', gpuKeys)
  const wasmData = breakdown(`wasm-${T}t`, wasmKeys)
  drawBreakdown('5-gpu-overheads', 'Where does the GPU\'s time go?', 'Share of one GPU multiply spent in each step; total time on top', gpuKeys, gpuData)
  drawBreakdown('6-wasm-overheads', `Where does the CPU's time go? (Wasm, ${T} threads)`, 'Share of one Wasm multiply spent in each step; total time on top', wasmKeys, wasmData)

  // Chart 7: the fit.
  const engines = over.fits.map((fit, i) => ({ ...fit, color: C.series[i % 4],
    label: fit.engine === 'gpu' ? 'WebGPU' : `Wasm, ${fit.engine.match(/(\d+)t/)[1]} thread${fit.engine.startsWith('wasm-1t') ? '' : 's'}` }))
  const allMs = engines.flatMap((e) => e.points.map((p) => p.ms))
  const { y, ticks } = yScale(allMs, { log: true })
  const lo = Math.log2(sizes[0]), hi = Math.log2(sizes[sizes.length - 1])
  const xOf = (n) => PAD.left + 30 + ((Math.log2(n) - lo) / (hi - lo || 1)) * (plotW - 60)
  const parts = frame({ title: 'Time = fixed cost + work / speed', subtitle: 'Dots: measured (median). Lines: the fitted model, labelled fixed cost + top speed. Log scales.',
    note: `${machine}. Fit weights every size equally (relative error).`, yLabel: 'Time per multiply, ms (log)', yTicks: ticks, y,
    tickFmt: (v) => String(+v.toPrecision(2)) })
  legend(parts, engines.map((e) => ({ label: e.label, color: e.color, kind: 'line' })))
  const ends7 = []
  xAxis(parts, sizes.map((n) => ({ x: xOf(n), label: `${n}` })), 'Matrix size n (log scale)')
  for (const e of engines) {
    const ns = e.points.map((p) => p.n)
    const curve = []
    for (let t = Math.log2(ns[0]); t <= Math.log2(ns[ns.length - 1]) + 1e-9; t += 0.05) {
      const n = 2 ** t
      const ms = e.a_ms + e.b_ms_per_gflop * (2 * n ** 3) / 1e9
      if (y(ms) <= 720 - PAD.bottom && y(ms) >= PAD.top) curve.push(`${curve.length ? 'L' : 'M'}${xOf(n).toFixed(1)} ${y(ms).toFixed(1)}`)
    }
    const last = e.points[e.points.length - 1]
    ends7.push({ x: xOf(last.n), y: y(last.ms), label: `${f2(e.a_ms)} ms + ${f2(e.gflops)} GF/s` })
    parts.push(`<path d="${curve.join(' ')}" fill="none" stroke="${e.color}" stroke-width="2.5" stroke-opacity="0.8"/>`)
    for (const p of e.points) parts.push(`<circle cx="${xOf(p.n).toFixed(1)}" cy="${y(p.ms).toFixed(1)}" r="6" fill="${e.color}" stroke="${C.surface}" stroke-width="2"/>`)
  }
  endLabels(parts, ends7)
  save('7-fixed-cost-fit', parts)

  md.push('## Overheads', '', `${machine}.`, '')
  md.push('### Fixed cost and top speed of each engine', '', '| Engine | Fixed cost per call | Top speed | Fit R² |', '|---|---|---|---|')
  for (const e of engines) md.push(`| ${e.label} | ${f2(e.a_ms)} ms | ${f2(e.gflops)} GFLOP/s | ${e.r2.toFixed(3)} |`)
  md.push('', '### GPU: median ms per step', '', `| Size | Total | ${gpuKeys.map((k) => k.label).join(' | ')} |`, `|---|---|${gpuKeys.map(() => '---').join('|')}|`)
  for (const d of gpuData) md.push(`| ${d.n} | ${f2(d.total)} | ${d.parts.map((p) => `${f2(p.ms)} (${pct(p.value)})`).join(' | ')} |`)
  md.push('', 'Shader times below about 0.066 ms show as 0, because the browser rounds the GPU\'s clock.')
  md.push('', `### Wasm, ${T} threads: median ms per step`, '', `| Size | Total | ${wasmKeys.map((k) => k.label).join(' | ')} |`, `|---|---|${wasmKeys.map(() => '---').join('|')}|`)
  for (const d of wasmData) md.push(`| ${d.n} | ${f2(d.total)} | ${d.parts.map((p) => `${f2(p.ms)} (${pct(p.value)})`).join(' | ')} |`)
  const ex = over.extras
  md.push('', '### One-off and runtime costs', '',
    `- Getting the GPU and compiling the shader: ${f2(median(ex.gpuSetupMs))} ms (once per page).`,
    `- Loading Wasm and starting its workers: ${f2(ex.wasmInitMs)} ms (once per page).`,
    `- The adaptive controller's arithmetic: ${ex.controllerUsPerRun.toFixed(2)} µs per run.`)
  for (const c of ex.calibration) md.push(`- Calibration at n = ${c.n}: ${f2(c.calibration_ms)} ms, the time of ${f2(c.runs_worth)} runs on the best single engine.`)
  if (ex.gpuSpeed?.length) {
    md.push('', '### Does the GPU keep its speed?', '', `The same GPU-only multiply at n = ${ex.gpuSpeed[0].n}, median ms.`, '',
      '| What came just before | Total | Shader only |', '|---|---|---|')
    for (const r of ex.gpuSpeed) md.push(`| ${r.situation} | ${f2(r.total_ms)} | ${r.shader_ms === null ? '-' : f2(r.shader_ms)} |`)
  }
  md.push('')
  if (ex.gpuSpeed?.length === 3) {
    const [steady, pause, cpu] = ex.gpuSpeed
    guide.push(`The GPU is only fast when it works steadily. The same multiply (n = ${steady.n}) took ${f2(steady.total_ms)} ms back to back, ${f2(pause.total_ms)} ms ${pause.situation} and ${f2(cpu.total_ms)} ms ${cpu.situation}. The results below are for steady work.`)
  }
  const half = (data) => data.find((d) => d.parts[0].value >= 0.5)?.n
  const g50 = half(gpuData), w50 = half(wasmData)
  guide.push(`Overheads: the GPU spends at least half its time on the shader itself only from n = ${g50 ?? `more than ${sizes[sizes.length - 1]}`}; ` +
    `Wasm reaches that from n = ${w50 ?? `more than ${sizes[sizes.length - 1]}`}. Below that, overheads take most of the time.`)
  const gpuFit = engines.find((e) => e.engine === 'gpu'), cpuFit = engines.find((e) => e.engine === `wasm-${T}t`)
  if (gpuFit && cpuFit) guide.push(`Fixed cost per call: GPU ${f2(gpuFit.a_ms)} ms vs Wasm ${f2(cpuFit.a_ms)} ms; top speed: GPU ${f2(gpuFit.gflops)} vs Wasm ${f2(cpuFit.gflops)} GFLOP/s.`)
  if (ex.calibration.length) guide.push(`Adaptive learning costs the time of ${ex.calibration.map((c) => `${f2(c.runs_worth)} normal runs at n = ${c.n}`).join(', ')}, so a job that runs only a few times is better off with a fixed choice.`)
}

// ---------------------------------------------------------------- when / when not

if (when) {
  const machine = machineOf(when.info)
  const g = when.grid
  const W = 1280, plotW = W - PAD.left - PAD.right
  const sizes = g.sizes, threads = g.threadList
  const winColor = { 'cpu-only': C.series[0], 'gpu-only': C.series[1], split: C.series[2] }
  const winLabel = { 'cpu-only': 'CPU only', 'gpu-only': 'GPU only', split: 'Split' }

  // Chart 8: decision map.
  const parts = frame({ title: 'When does splitting pay off?', subtitle: 'Fastest option measured, by matrix size and CPU threads; the line under it says what the model predicted',
    note: `${machine}. A split counts as the winner only if it is ${pct(when.info.margin)} faster than the best single engine. Model = with slow-down factors.`,
    yLabel: 'CPU threads', yTicks: [], y: () => 0 })
  legend(parts, Object.keys(winLabel).map((k) => ({ label: winLabel[k], color: winColor[k], kind: 'box' })))
  const top = PAD.top + 10, bottom = 720 - PAD.bottom
  const cw = plotW / sizes.length, ch = (bottom - top) / threads.length
  xAxis(parts, sizes.map((n, i) => ({ x: PAD.left + cw * (i + 0.5), label: `${n}` })), 'Matrix size n')
  threads.forEach((t, j) => {
    const yy = bottom - ch * (j + 1)
    parts.push(`<text x="${PAD.left - 14}" y="${(yy + ch / 2).toFixed(1)}" dy="6" font-size="17" text-anchor="end" fill="${C.text2}">${t}</text>`)
    sizes.forEach((n, i) => {
      const c = g.cells.find((x) => x.threads === t && x.n === n)
      const x = PAD.left + cw * i
      parts.push(`<rect x="${(x + 3).toFixed(1)}" y="${(yy + 3).toFixed(1)}" width="${(cw - 6).toFixed(1)}" height="${(ch - 6).toFixed(1)}" rx="6" fill="${winColor[c.measured.winner]}"/>`)
      const label = `${winLabel[c.measured.winner]}${c.measured.winner === 'split' ? ` ${pct(c.measured.best_share)}` : ''}`
      parts.push(`<text x="${(x + cw / 2).toFixed(1)}" y="${(yy + ch / 2 - 6).toFixed(1)}" font-size="18" font-weight="600" text-anchor="middle" fill="#ffffff">${esc(label)}</text>`)
      const m = c.modelContention
      const agree = m.winner === c.measured.winner
      parts.push(`<text x="${(x + cw / 2).toFixed(1)}" y="${(yy + ch / 2 + 18).toFixed(1)}" font-size="14" text-anchor="middle" fill="#ffffff">${agree ? 'model agrees' : `model: ${esc(winLabel[m.winner])}`}</text>`)
    })
  })
  save('8-decision-map', parts)

  // Chart 9: interference.
  const it = when.interference
  const strategies = [
    { key: 'adaptive', label: 'Adaptive', color: C.series[0] },
    { key: 'fixed-best', label: it.bestFixed === 1 ? 'GPU only, first block' : it.bestFixed === 0 ? 'CPU only, first block' : `Fixed ${pct(it.bestFixed)} (best before the load)`, color: C.series[2] },
    { key: 'cpu-only', label: it.bestFixed === 0 ? 'CPU only, second block' : 'CPU only', color: C.series[3] },
    { key: 'gpu-only', label: it.bestFixed === 1 ? 'GPU only, second block' : 'GPU only', color: C.series[1] },
  ]
  const rounds = uniq(it.rows.map((r) => r.round))
  const vals = it.rows.map((r) => r.total_ms)
  const useLog = Math.max(...vals) / Math.min(...vals) > 15
  const sc = yScale(vals, { log: useLog })
  const xOf = (r) => PAD.left + 20 + ((r - rounds[0]) / (rounds[rounds.length - 1] - rounds[0] || 1)) * (plotW - 40)
  const p9 = frame({ title: 'What happens when another program hogs the CPU?', subtitle: `n = ${it.n}. Shaded: ${it.load} busy background workers running. Lower is better${useLog ? '; log scale' : ''}.`,
    note: `${machine}. ${it.ownBlocks ? 'Each option runs in its own block of runs, one after the other, so slow drift (for example heat) can differ between them.' : 'Options took turns each round, which can slow the GPU down.'}`, yLabel: 'Time per multiply, ms', yTicks: sc.ticks, y: sc.y,
    tickFmt: (v) => String(+v.toPrecision(2)) })
  const busy = it.rows.filter((r) => r.phase === 'busy').map((r) => r.round)
  if (busy.length) {
    const x1 = xOf(Math.min(...busy)) - 6, x2 = xOf(Math.max(...busy)) + 6
    p9.splice(4, 0, `<rect x="${x1.toFixed(1)}" y="${PAD.top}" width="${(x2 - x1).toFixed(1)}" height="${720 - PAD.bottom - PAD.top}" fill="#f2f2f2"/>`)
    p9.push(`<text x="${((x1 + x2) / 2).toFixed(1)}" y="${PAD.top + 20}" font-size="16" text-anchor="middle" fill="${C.text2}">CPU busy</text>`)
  }
  legend(p9, strategies.map((s) => ({ label: s.label, color: s.color, kind: 'line' })))
  const xStep = rounds.length > 60 ? 20 : 5
  const xt = rounds.filter((r) => r === 1 || r % xStep === 0).map((r) => ({ x: xOf(r), label: `${r}` }))
  xAxis(p9, xt, 'Round')
  for (const s of strategies) {
    const pts = it.rows.filter((r) => r.strategy === s.key).sort((a, b) => a.round - b.round).map((r) => `${xOf(r.round).toFixed(1)} ${sc.y(r.total_ms).toFixed(1)}`)
    p9.push(`<path d="M${pts.join(' L')}" fill="none" stroke="${s.color}" stroke-width="${s.key === 'adaptive' ? 3 : 2}" stroke-opacity="${s.key === 'adaptive' ? 1 : 0.75}" stroke-linejoin="round"/>`)
  }
  save('9-interference', p9)

  md.push('## When does splitting pay off?', '', `${machine}.`, '')
  md.push('### Model inputs', '', `GPU: fixed cost ${f2(g.gpuFit.a)} ms, ${f2(1000 / g.gpuFit.b)} GFLOP/s.`, '',
    '| CPU threads | CPU fixed cost | CPU speed | GPU slow-down while splitting | CPU slow-down while splitting |', '|---|---|---|---|---|')
  for (const t of threads) { const m = g.models[t]; md.push(`| ${t} | ${f2(m.aC)} ms | ${f2(1000 / m.bC)} GFLOP/s | ${m.kG.toFixed(2)}x | ${m.kC.toFixed(2)}x |`) }
  md.push('', '### Winners', '', '| CPU threads | Size | CPU only ms | GPU only ms | Measured winner | Plain model | Model with slow-down |', '|---|---|---|---|---|---|---|')
  const show = (w) => `${winLabel[w.winner]}${w.winner === 'split' ? ` ${pct(w.best_share)}` : ''}, ${f2(w.best_ms)} ms`
  for (const c of g.cells) md.push(`| ${c.threads} | ${c.n} | ${f2(c.measured.cpu_ms)} | ${f2(c.measured.gpu_ms)} | ${show(c.measured)} | ${show(c.model)} | ${show(c.modelContention)} |`)
  md.push('', `The plain model picked the measured winner in ${g.agreePlain} of ${g.cells.length} cases; with slow-down factors, ${g.agreeCont} of ${g.cells.length}.`, '')
  md.push('### Interference', '', `n = ${it.n}, ${it.rounds} rounds per phase, ${it.load} busy workers in the middle phase.`, '',
    '| Phase | Adaptive | Fixed best-before | CPU only | GPU only | Adaptive / best option |', '|---|---|---|---|---|---|')
  for (const s of it.summary) md.push(`| ${s.phase} | ${f2(s.adaptive)} | ${f2(s.fixed)} | ${f2(s.cpu)} | ${f2(s.gpu)} | ${s.adaptiveVsOracle.toFixed(2)}x |`)
  if (it.bestFixed === 0 || it.bestFixed === 1) md.push('', `"Fixed best-before" was ${it.bestFixed ? 'GPU only' : 'CPU only'}, so that column and the ${it.bestFixed ? 'GPU only' : 'CPU only'} column time the same work in two blocks. Their difference is drift, not a real gain, so don't quote the last column as a win or a loss.`)
  md.push('')

  // Guideline sentences.
  const T = Math.max(...threads)
  const atT = g.cells.filter((c) => c.threads === T)
  const gpuFrom = atT.find((c) => c.measured.gpu_ms < c.measured.cpu_ms)?.n
  guide.push(gpuFrom ? `With all ${T} CPU threads, GPU only beats CPU only from n = ${gpuFrom}; below that, use the CPU.`
    : `With all ${T} CPU threads, CPU only beat GPU only at every size tested (up to ${sizes[sizes.length - 1]}).`)
  const splitCells = g.cells.filter((c) => c.measured.winner === 'split')
  guide.push(splitCells.length
    ? `A split won in ${splitCells.length} of ${g.cells.length} cases: ${splitCells.map((c) => `n = ${c.n} with ${c.threads} thread${c.threads > 1 ? 's' : ''} (${pct(c.measured.best_share)} GPU, ${f2(Math.min(c.measured.cpu_ms, c.measured.gpu_ms) / c.measured.best_ms)}x faster than the best single engine)`).join('; ')}.`
    : `A split never beat the best single engine by ${pct(when.info.margin)} or more. Splitting does not pay off on this machine at these sizes.`)
  const kG = median(threads.map((t) => g.models[t].kG)), kC = median(threads.map((t) => g.models[t].kC))
  guide.push(`While both run at once, the GPU runs ${kG.toFixed(2)}x and the CPU ${kC.toFixed(2)}x slower than alone (median). ` +
    (kG > 1.1 || kC > 1.1 ? 'This eats much of the gain from splitting. Possible reasons: they share memory and power, and the GPU rests while the CPU finishes.' : 'They hardly get in each other\'s way.'))
  const busy2 = it.summary.find((s) => s.phase === 'busy')
  const single = it.bestFixed === 0 || it.bestFixed === 1
  if (busy2 && single) {
    // The best fixed option was one engine only, so the same work was timed in two blocks.
    const twin = it.bestFixed === 1 ? 'gpu' : 'cpu'
    const name = it.bestFixed === 1 ? 'GPU only' : 'CPU only'
    const inBusy = it.rows.filter((r) => r.phase === 'busy' && r.strategy === 'adaptive')
    const same = inBusy.filter((r) => r.share === it.bestFixed).length
    guide.push(`Under background CPU load, adaptive used ${name} in ${same} of ${inBusy.length} runs (${f2(busy2.adaptive)} ms). ${name} itself took ${f2(busy2.fixed)} ms in one block and ${f2(busy2[twin])} ms in another, ` +
      `so the machine's speed was drifting. These blocks can't show that adaptive is faster than ${name}. They do show that ${it.bestFixed === 1 ? `CPU only suffers most (${f2(busy2.cpu)} ms)` : `GPU only took ${f2(busy2.gpu)} ms`}.`)
  } else if (busy2) guide.push(`Under background CPU load, adaptive ran at ${busy2.adaptiveVsOracle.toFixed(2)}x the best option for that phase, while the fixed split chosen before the load ran at ${(busy2.fixed / busy2.oracle).toFixed(2)}x.`)
}

// ---------------------------------------------------------------- write summary

md.splice(2, 0, '## Guideline: when to split and when not to', '', ...guide.map((s) => `- ${s}`), '')
fs.writeFileSync(path.join(outDir, 'summary-week7.md'), md.join('\n'))
console.log('  wrote charts/summary-week7.md')
console.log('\nGuideline:\n' + guide.map((s) => `  - ${s}`).join('\n'))
console.log(`\nDone. Open ${path.relative(process.cwd(), outDir) || outDir} to see the charts.`)
