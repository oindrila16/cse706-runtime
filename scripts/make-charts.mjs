// Week five: turns the final-run JSON files into charts and summary tables.
//
//   npm run charts                       (reads results/final/)
//   npm run charts -- some/other/folder  (reads another folder)
//
// Reads every final-r<repeat>-<kind>.json in the folder and writes, into <folder>/charts/:
//   1-baseline-gflops.svg/.png    week two: speed of TS, Wasm and GPU on their own
//   2-split-speedup.svg/.png      week three: every fixed split vs CPU only
//   3-adaptive-vs-fixed.svg/.png  week four: adaptive vs GPU only and the best fixed split
//   4-adaptive-trace.svg/.png     week four: the GPU share the runtime chose, run by run
//   summary.md                    the numbers behind the charts, as tables, plus run conditions
//   all-matmul.csv, all-split.csv, all-adaptive.csv   every timing, with a "repeat" column
//
// How repeats are combined: within one repeat we take the median of the timed runs
// (like the page does). Across repeats we show the median of those medians, and the
// lowest-to-highest range as a thin whisker.
import fs from 'node:fs'
import path from 'node:path'
import { Resvg } from '@resvg/resvg-js'

const folder = path.resolve(process.argv[2] ?? 'results/final')
const outDir = path.join(folder, 'charts')

// ---------------------------------------------------------------- reading

if (!fs.existsSync(folder)) {
  console.error(`No folder ${folder}. Move your final-r*.json files there first (see the guide).`)
  process.exit(1)
}
const files = fs.readdirSync(folder).filter((f) => /^final-r\d+-(matmul|split|adaptive)( \(\d+\))?\.json$/.test(f)).sort()
if (files.length === 0) {
  console.error(`No final-r*.json files in ${folder}.`)
  process.exit(1)
}
const runs = { matmul: [], split: [], adaptive: [] } // each: { repeat, info, rows, file }
for (const f of files) {
  const data = JSON.parse(fs.readFileSync(path.join(folder, f), 'utf8'))
  const repeat = data.info?.final?.repeat ?? Number(f.match(/^final-r(\d+)/)[1])
  if (runs[data.kind].some((r) => r.repeat === repeat)) {
    console.error(`Two ${data.kind} files for repeat ${repeat} (one is ${f}). Keep one, delete the other, and try again.`)
    process.exit(1)
  }
  runs[data.kind].push({ repeat, info: data.info, rows: data.rows, file: f })
}
for (const k of Object.keys(runs)) runs[k].sort((a, b) => a.repeat - b.repeat)
console.log(`Read ${files.length} files: ` + Object.entries(runs).map(([k, v]) => `${v.length} ${k}`).join(', '))

// ---------------------------------------------------------------- small helpers

const median = (v) => {
  const s = [...v].sort((x, y) => x - y)
  const m = Math.floor(s.length / 2)
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}
const uniq = (v) => [...new Set(v)].sort((a, b) => a - b)
// Median + range of one number per repeat.
const across = (perRepeat) => ({ mid: median(perRepeat), lo: Math.min(...perRepeat), hi: Math.max(...perRepeat), all: perRepeat })
const gflops = (n, ms) => (2 * n ** 3) / (ms * 1e6)
const pct = (x) => `${(x * 100).toFixed(0)}%`
const f2 = (x) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2))
const range = (a) => (a.all.length > 1 ? ` (${f2(a.lo)}–${f2(a.hi)})` : '')
const spread = (a) => (a.mid > 0 ? (a.hi - a.lo) / a.mid : 0)
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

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

// ---------------------------------------------------------------- the machine, for chart footnotes

const anyInfo = (runs.matmul[0] ?? runs.split[0] ?? runs.adaptive[0]).info
function browserName(ua) {
  const m = ua.match(/(Edg|Chrome|Firefox|Version)\/(\d+)/)
  if (!m) return 'browser'
  const name = { Edg: 'Edge', Chrome: 'Chrome', Firefox: 'Firefox', Version: 'Safari' }[m[1]]
  return `${name} ${m[2]}`
}
const repeatCount = Math.max(...Object.values(runs).map((v) => v.length))
const machine = `${browserName(anyInfo.userAgent)}, ${anyInfo.cpuThreads} CPU threads, ${anyInfo.date.slice(0, 10)}`
const noteFor = (n) => `${machine}. ${n} repeat${n === 1 ? '' : 's'}, each the median of ${anyInfo.timedRuns ?? 10} timed runs; whiskers = lowest to highest repeat.`

// ---------------------------------------------------------------- tables we build up for summary.md

const md = []
const warnings = []
md.push('# CSE706 final benchmark results', '')
md.push(`Made by \`npm run charts\` from ${files.length} files in \`${path.relative(process.cwd(), folder) || '.'}\`.`, '')
md.push(`Machine: ${machine}. Browser string: \`${anyInfo.userAgent}\`.`, '')
const findings = [] // short sentences for slides
fs.mkdirSync(outDir, { recursive: true })

// ---------------------------------------------------------------- 1. baseline (week two)

const METHOD_LABEL = (m, t) => (m === 'ts' ? 'TypeScript' : m === 'gpu' ? 'WebGPU' : `Wasm, ${t} thread${t === 1 ? '' : 's'}`)
if (runs.matmul.length) {
  const all = runs.matmul.flatMap((r) => r.rows.map((x) => ({ ...x, repeat: r.repeat })))
  const sizes = uniq(all.map((x) => x.M))
  const methods = []
  for (const x of all) if (!methods.some((m) => m.method === x.method && m.threads === x.threads)) methods.push({ method: x.method, threads: x.threads })
  const stats = methods.map((m) => ({
    ...m, label: METHOD_LABEL(m.method, m.threads),
    bySize: Object.fromEntries(sizes.flatMap((n) => {
      const per = runs.matmul.map((r) => r.rows.filter((x) => x.method === m.method && x.threads === m.threads && x.M === n).map((x) => x.total_ms))
        .filter((v) => v.length).map(median)
      return per.length ? [[n, across(per)]] : []
    })),
  }))

  const gf = stats.flatMap((s) => Object.entries(s.bySize).flatMap(([n, a]) => [gflops(+n, a.lo), gflops(+n, a.hi)]))
  const { y, ticks } = yScale(gf, { log: true })
  const xOf = (n) => PAD.left + 40 + (sizes.indexOf(n) / Math.max(1, sizes.length - 1)) * (W - PAD.left - PAD.right - 80)
  const parts = frame({
    title: 'How fast is each version on its own?',
    subtitle: 'Matrix multiply speed in GFLOP/s (higher is better), log scale',
    note: noteFor(runs.matmul.length), yLabel: 'GFLOP/s (log scale)', yTicks: ticks, y,
    tickFmt: (v) => (v >= 1 ? String(v) : String(+v.toPrecision(1))),
  })
  legend(parts, stats.map((s, i) => ({ label: s.label, color: C.series[i % 4], kind: 'line' })))
  xAxis(parts, sizes.map((n) => ({ x: xOf(n), label: `${n}` })), 'Matrix size n (n x n times n x n)')
  const ends = []
  stats.forEach((s, i) => {
    const ns = Object.keys(s.bySize).map(Number)
    const pts = ns.map((n) => { const a = s.bySize[n]; return { x: xOf(n), y: y(gflops(n, a.mid)), lo: y(gflops(n, a.hi)), hi: y(gflops(n, a.lo)) } })
    line(parts, pts, C.series[i % 4])
    const last = pts[pts.length - 1]
    ends.push({ x: last.x, y: last.y, label: `${f2(gflops(ns[ns.length - 1], s.bySize[ns[ns.length - 1]].mid))}` })
  })
  endLabels(parts, ends)
  save('1-baseline-gflops', parts)

  md.push('## 1. Each version on its own (week two)', '')
  md.push('Median total time in ms (range across repeats in brackets), then GFLOP/s.', '')
  md.push(`| Size | ${stats.map((s) => s.label).join(' | ')} |`, `|---|${stats.map(() => '---').join('|')}|`)
  for (const n of sizes) {
    md.push(`| ${n} | ${stats.map((s) => (s.bySize[n] ? `${f2(s.bySize[n].mid)} ms${range(s.bySize[n])}, ${f2(gflops(n, s.bySize[n].mid))} GFLOP/s` : '-')).join(' | ')} |`)
  }
  md.push('')
  const big = sizes[sizes.length - 1]
  const gpu = stats.find((s) => s.method === 'gpu')?.bySize[big]
  const wasmT = stats.find((s) => s.method === 'wasm' && s.threads > 1)?.bySize[big]
  if (gpu && wasmT) {
    const r = wasmT.mid / gpu.mid
    findings.push(`At ${big} x ${big}, WebGPU alone takes ${f2(gpu.mid)} ms and Wasm on ${stats.find((s) => s.method === 'wasm' && s.threads > 1).threads} threads ${f2(wasmT.mid)} ms, ` +
      `so the GPU is ${r >= 1 ? `${f2(r)}x faster` : `${f2(1 / r)}x slower`} than the CPU there.`)
  }
  for (const s of stats) for (const [n, a] of Object.entries(s.bySize)) if (a.all.length > 1 && a.mid >= 1 && spread(a) > 0.15) warnings.push(`${s.label} at ${n}: repeats differ by ${pct(spread(a))}.`)
}

// ---------------------------------------------------------------- 2. fixed splits (week three)

if (runs.split.length) {
  const all = runs.split.flatMap((r) => r.rows)
  const sizes = uniq(all.map((x) => x.M))
  const shares = uniq(all.map((x) => x.gpu_share))
  const colors = sizeColors(sizes)
  // Per repeat: median ms per share; speedup = CPU-only ms / this share's ms.
  const per = sizes.map((n) => {
    const reps = runs.split.map((r) => {
      const ms = Object.fromEntries(shares.map((s) => [s, median(r.rows.filter((x) => x.M === n && x.gpu_share === s).map((x) => x.total_ms))]))
      return ms
    })
    const ms = Object.fromEntries(shares.map((s) => [s, across(reps.map((r) => r[s]))]))
    const speed = Object.fromEntries(shares.map((s) => [s, across(reps.map((r) => r[0] / r[s]))]))
    const best = shares.reduce((a, b) => (ms[b].mid < ms[a].mid ? b : a))
    const bestPerRepeat = reps.map((r) => shares.reduce((a, b) => (r[b] < r[a] ? b : a)))
    return { n, ms, speed, best, bestPerRepeat }
  })

  const vals = per.flatMap((p) => shares.flatMap((s) => [p.speed[s].lo, p.speed[s].hi]))
  const useLog = Math.max(...vals) / Math.min(...vals) > 20
  const { y, ticks } = yScale([...vals, 1], { log: useLog })
  const xOf = (s) => PAD.left + 30 + s * (W - PAD.left - PAD.right - 60)
  const parts = frame({
    title: 'Splitting the rows between CPU and GPU',
    subtitle: `Speed-up over CPU only (higher is better) for each fixed GPU share; big dot = fastest share${useLog ? '; log scale' : ''}`,
    note: noteFor(runs.split.length), yLabel: 'Speed-up over CPU only', yTicks: ticks, y,
    tickFmt: (v) => `${+v.toPrecision(2)}x`,
  })
  legend(parts, sizes.map((n) => ({ label: `${n} x ${n}`, color: colors[n], kind: 'line' })))
  xAxis(parts, shares.map((s) => ({ x: xOf(s), label: pct(s) })), 'GPU share of the rows (0% = all CPU, 100% = all GPU)')
  parts.push(`<line x1="${PAD.left}" x2="${W - PAD.right}" y1="${y(1).toFixed(1)}" y2="${y(1).toFixed(1)}" stroke="${C.axis}" stroke-width="1.5" stroke-dasharray="6 5"/>`)
  parts.push(`<text x="${W - PAD.right - 4}" y="${(y(1) - 8).toFixed(1)}" font-size="15" text-anchor="end" fill="${C.text2}">CPU only = 1x</text>`)
  const ends = []
  for (const p of per) {
    const pts = shares.map((s) => ({ x: xOf(s), y: y(p.speed[s].mid), lo: y(p.speed[s].lo), hi: y(p.speed[s].hi), big: s === p.best }))
    line(parts, pts, colors[p.n])
    ends.push({ x: pts[pts.length - 1].x, y: pts[pts.length - 1].y, label: `${p.n}` })
  }
  endLabels(parts, ends)
  save('2-split-speedup', parts)

  md.push('## 2. Fixed splits (week three)', '')
  md.push('Median total ms for each GPU share (range across repeats in brackets). **Bold** = fastest.', '')
  md.push(`| Size | ${shares.map((s) => `GPU ${pct(s)}`).join(' | ')} | Best share (each repeat) |`, `|---|${shares.map(() => '---').join('|')}|---|`)
  for (const p of per) {
    md.push(`| ${p.n} | ${shares.map((s) => { const t = `${f2(p.ms[s].mid)}${range(p.ms[s])}`; return s === p.best ? `**${t}**` : t }).join(' | ')} | ${p.bestPerRepeat.map(pct).join(', ')} |`)
  }
  md.push('')
  const p = per[per.length - 1]
  findings.push(`With fixed splits at ${p.n} x ${p.n}, the fastest GPU share was ${pct(p.best)}: ` +
    `${f2(p.speed[p.best].mid)}x the speed of CPU only and ${f2(p.ms[1].mid / p.ms[p.best].mid)}x the speed of GPU only.`)
  for (const q of per) if (new Set(q.bestPerRepeat).size > 1) warnings.push(`Split ${q.n}: the fastest share changed between repeats (${q.bestPerRepeat.map(pct).join(', ')}), so neighbouring shares are close.`)
}

// ---------------------------------------------------------------- 3 and 4. adaptive (week four)

if (runs.adaptive.length) {
  const sizes = uniq(runs.adaptive.flatMap((r) => r.rows.map((x) => x.M)))
  const colors = sizeColors(sizes)
  const per = sizes.map((n) => {
    const reps = runs.adaptive.map((r) => {
      const fixedMs = (s) => median(r.rows.filter((x) => x.mode === 'fixed' && x.M === n && x.gpu_share === s).map((x) => x.total_ms))
      const shares = uniq(r.rows.filter((x) => x.mode === 'fixed' && x.M === n).map((x) => x.gpu_share))
      const fixed = shares.map((s) => ({ s, ms: fixedMs(s) }))
      const best = fixed.reduce((a, b) => (b.ms < a.ms ? b : a))
      const sum = (r.info.summary ?? []).find((x) => x.n === n) ?? {}
      const ad = r.rows.filter((x) => x.mode === 'adaptive' && x.M === n)
      const settled = ad.slice(-(r.info.settledRuns ?? 10))
      const settledMs = median(settled.map((x) => x.total_ms))
      return {
        cpu: fixedMs(0), gpu: fixedMs(1), best: best.ms, bestShare: best.s,
        adaptive: settledMs, adaptiveAll: median(ad.map((x) => x.total_ms)),
        mode: sum.finalMode ?? ad[ad.length - 1]?.adaptive_mode, share: median(settled.map((x) => x.gpu_share)),
        settledAfter: sum.settledAfter, wrong: sum.wrong ?? 0,
      }
    })
    const a = (k) => across(reps.map((r) => r[k]))
    const sp = (k) => across(reps.map((r) => r.cpu / r[k])) // speed-up over CPU only, per repeat
    return { n, reps, cpu: a('cpu'), gpu: a('gpu'), best: a('best'), adaptive: a('adaptive'), adaptiveAll: a('adaptiveAll'),
      ratio: across(reps.map((r) => r.adaptive / r.best)), spGpu: sp('gpu'), spBest: sp('best'), spAdaptive: sp('adaptive') }
  })

  // Chart 3: grouped bars, speed-up over CPU only.
  const groups = [
    { key: 'spGpu', label: 'GPU only', color: C.series[1] },
    { key: 'spBest', label: 'Best fixed split (found by trying all)', color: C.series[2] },
    { key: 'spAdaptive', label: 'Adaptive (last 10 runs)', color: C.series[0] },
  ]
  const vals = per.flatMap((p) => groups.flatMap((g) => [p[g.key].hi, p[g.key].lo]))
  const { y, ticks } = yScale([...vals.map((v) => v * 1.12), 1.12], { from0: true })
  const plotW = W - PAD.left - PAD.right
  const groupW = plotW / sizes.length
  const barW = Math.min(70, (groupW * 0.7) / groups.length)
  const parts = frame({
    title: 'Does the adaptive runtime find a good split by itself?',
    subtitle: 'Speed-up over CPU only (higher is better); dashed line = CPU only',
    note: noteFor(runs.adaptive.length), yLabel: 'Speed-up over CPU only', yTicks: ticks, y,
    tickFmt: (v) => `${+v.toPrecision(3)}x`,
  })
  legend(parts, groups.map((g) => ({ label: g.label, color: g.color, kind: 'box' })))
  xAxis(parts, sizes.map((n, i) => ({ x: PAD.left + groupW * (i + 0.5), label: `${n} x ${n}` })), 'Matrix size')
  per.forEach((p, i) => {
    const x0 = PAD.left + groupW * (i + 0.5) - (groups.length * (barW + 2)) / 2
    groups.forEach((g, j) => {
      const a = p[g.key]
      const x = x0 + j * (barW + 2)
      const top = y(a.mid), base = y(0)
      const h = Math.max(1, base - top)
      // Rounded top, square bottom.
      const r = Math.min(4, h / 2, barW / 2)
      parts.push(`<path d="M${x} ${base} V${top + r} Q${x} ${top} ${x + r} ${top} H${x + barW - r} Q${x + barW} ${top} ${x + barW} ${top + r} V${base} Z" fill="${g.color}"/>`)
      if (a.all.length > 1 && Math.abs(y(a.lo) - y(a.hi)) > 1) {
        const cx = x + barW / 2
        parts.push(`<line x1="${cx}" x2="${cx}" y1="${y(a.lo)}" y2="${y(a.hi)}" stroke="${C.text}" stroke-width="1.5" stroke-opacity="0.6"/>`)
      }
      if (g.key === 'spAdaptive') {
        parts.push(`<text x="${x + barW / 2}" y="${Math.min(y(a.hi), top) - 10}" font-size="16" font-weight="600" text-anchor="middle" fill="${C.text}">${f2(a.mid)}x</text>`)
      }
    })
  })
  parts.push(`<line x1="${PAD.left}" x2="${W - PAD.right}" y1="${y(1).toFixed(1)}" y2="${y(1).toFixed(1)}" stroke="${C.text2}" stroke-width="1.5" stroke-dasharray="6 5"/>`)
  save('3-adaptive-vs-fixed', parts)

  // Chart 4: the GPU share the runtime used, run by run (first repeat).
  const r1 = runs.adaptive[0]
  const maxRun = Math.max(...r1.rows.filter((x) => x.mode === 'adaptive').map((x) => x.run))
  const y4 = yScale([0, 1], { from0: true, max: 1 })
  const xOf = (run) => PAD.left + 30 + (run / maxRun) * (W - PAD.left - PAD.right - 60)
  const parts4 = frame({
    title: 'How the runtime picks the GPU share, run by run',
    subtitle: 'GPU share used in each adaptive run (cal. = the 50/50 calibration run). 0% = CPU only, 100% = GPU only',
    note: `${machine}. Repeat ${r1.repeat}. Single runs, not medians.`, yLabel: 'GPU share', yTicks: y4.ticks, y: y4.y,
    tickFmt: (v) => pct(v),
  })
  legend(parts4, sizes.map((n) => ({ label: `${n} x ${n}`, color: colors[n], kind: 'line' })))
  const xt = []
  for (let k = 0; k <= maxRun; k += maxRun > 10 ? 5 : 1) xt.push({ x: xOf(k), label: k === 0 ? 'cal.' : `${k}` })
  xAxis(parts4, xt, 'Run')
  const ends4 = []
  for (const n of sizes) {
    const rows = r1.rows.filter((x) => x.M === n && (x.mode === 'calibration' || x.mode === 'adaptive')).sort((a, b) => a.run - b.run)
    const pts = rows.map((x) => ({ x: xOf(x.run), y: y4.y(x.gpu_share) }))
    line(parts4, pts, colors[n])
    const last = pts[pts.length - 1]
    ends4.push({ x: last.x, y: last.y, label: `${n}: ${pct(rows[rows.length - 1].gpu_share)}` })
  }
  endLabels(parts4, ends4)
  save('4-adaptive-trace', parts4)

  md.push('## 3. Adaptive vs fixed (week four)', '')
  md.push('Medians across repeats (range in brackets). "Adaptive ms" is the median of its last 10 runs. ' +
    '"Adaptive / best fixed" under 1.05 means within 5% of the best fixed split.', '')
  md.push('| Size | CPU only ms | GPU only ms | Best fixed share | Best fixed ms | Adaptive mode | Adaptive share | Adaptive ms | Adaptive / best fixed | Runs to settle |',
    '|---|---|---|---|---|---|---|---|---|---|')
  for (const p of per) {
    md.push(`| ${p.n} | ${f2(p.cpu.mid)}${range(p.cpu)} | ${f2(p.gpu.mid)}${range(p.gpu)} | ${p.reps.map((r) => pct(r.bestShare)).join(', ')} | ` +
      `${f2(p.best.mid)}${range(p.best)} | ${uniq(p.reps.map((r) => r.mode)).join(', ')} | ${p.reps.map((r) => `${(r.share * 100).toFixed(1)}%`).join(', ')} | ` +
      `${f2(p.adaptive.mid)}${range(p.adaptive)} | ${p.ratio.mid.toFixed(2)}${p.ratio.all.length > 1 ? ` (${p.ratio.lo.toFixed(2)}–${p.ratio.hi.toFixed(2)})` : ''} | ` +
      `${p.reps.map((r) => r.settledAfter ?? '-').join(', ')} |`)
  }
  md.push('', 'Where a cell has several values separated by commas, there is one per repeat.', '')
  const within = per.filter((p) => p.ratio.mid <= 1.05).map((p) => p.n)
  findings.push(`Adaptive got within 5% of the best fixed split at ${within.length} of ${per.length} sizes` +
    `${within.length && within.length < per.length ? ` (${within.join(', ')})` : ''}, without trying every split first.`)
  const pb = per[per.length - 1]
  findings.push(`At ${pb.n} x ${pb.n}, adaptive ran ${f2(pb.spAdaptive.mid)}x the speed of CPU only and ${f2(pb.gpu.mid / pb.adaptive.mid)}x the speed of GPU only.`)
  const wrong = per.reduce((s, p) => s + p.reps.reduce((t, r) => t + r.wrong, 0), 0)
  if (wrong) warnings.push(`${wrong} adaptive results were WRONG. Look at the page log before using these numbers.`)
}

// ---------------------------------------------------------------- run conditions

md.push('## Run conditions', '')
md.push('| File | Started | Took | Charger | Battery | Tab hidden |', '|---|---|---|---|---|---|')
for (const kind of ['matmul', 'split', 'adaptive']) {
  for (const r of runs[kind]) {
    const f = r.info.final ?? {}
    const ch = f.chargingBefore === null || f.chargingBefore === undefined ? 'unknown' : f.chargingBefore && f.chargingAfter ? 'in' : 'OUT'
    md.push(`| ${r.file} | ${(f.started ?? r.info.date ?? '').replace('T', ' ').slice(0, 19)} | ${f.durationS ? `${f.durationS.toFixed(0)} s` : '-'} | ${ch} | ` +
      `${f.batteryBefore ?? '-'}${f.batteryAfter !== undefined && f.batteryAfter !== null ? `→${f.batteryAfter}` : ''}% | ${f.tabHiddenTimes ?? '-'} |`)
    if (ch === 'OUT') warnings.push(`${r.file}: the charger was not plugged in.`)
    if (f.tabHiddenTimes > 0) warnings.push(`${r.file}: the tab was hidden ${f.tabHiddenTimes} time(s), so some timings may be too slow.`)
  }
}
md.push('')
const reps = Object.fromEntries(Object.entries(runs).map(([k, v]) => [k, v.length]))
if (new Set(Object.values(reps)).size > 1) warnings.push(`Not every benchmark has the same number of repeats: ${JSON.stringify(reps)}.`)

md.splice(6, 0, '## Key numbers (for slides)', '', ...findings.map((s) => `- ${s}`), '',
  '## Things to check', '', ...(warnings.length ? warnings.map((s) => `- ${s}`) : ['- Nothing: charger in, tab visible, repeats agree within 15%.']), '')
fs.writeFileSync(path.join(outDir, 'summary.md'), md.join('\n'))
console.log('  wrote charts/summary.md')

// ---------------------------------------------------------------- combined CSV files

for (const kind of ['matmul', 'split', 'adaptive']) {
  if (!runs[kind].length) continue
  const cols = Object.keys(runs[kind][0].rows[0])
  const lines = [['repeat', ...cols].join(',')]
  for (const r of runs[kind]) for (const x of r.rows) lines.push([r.repeat, ...cols.map((c) => (x[c] === null ? '' : x[c]))].join(','))
  fs.writeFileSync(path.join(outDir, `all-${kind}.csv`), lines.join('\n') + '\n')
  console.log(`  wrote charts/all-${kind}.csv`)
}

console.log('')
console.log(findings.length ? 'Key numbers:\n' + findings.map((s) => `  - ${s}`).join('\n') : '')
if (warnings.length) console.log('Things to check:\n' + warnings.map((s) => `  - ${s}`).join('\n'))
console.log(`\nDone. Open ${path.relative(process.cwd(), outDir) || outDir} to see the charts.`)
