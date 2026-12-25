// The look of the page: the check list, the "running" bar and the result charts.
//
// Nothing here measures anything. It only reads the lines the other files pass to
// log() and draws them, so the benchmarks work exactly as before. If a log line's
// wording changes, its chart may stop updating, but the full log still has it.
//
// There are no animations on purpose: they would use the GPU while it is being timed.

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
// False if index.html is an older version without the new sections. Then this file does nothing.
const ready = document.querySelector('#checks') !== null
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`)
const ms = (x: number) => `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ms`

// ---------------------------------------------------------------------------
// 1. The check list

type State = 'waiting' | 'ok' | 'bad'
const checks: Record<string, { name: string; note: string; state: State }> = {
  isolation: { name: 'Shared memory', note: 'Lets threads work on the same data', state: 'waiting' },
  wasm: { name: 'WebAssembly', note: 'C++ running on several CPU threads', state: 'waiting' },
  gpu: { name: 'WebGPU', note: 'A small program running on the GPU', state: 'waiting' },
  matmul: { name: 'Matrix multiply', note: 'CPU and GPU against the reference', state: 'waiting' },
  split: { name: 'Fixed splits', note: 'Every share gives the right answer', state: 'waiting' },
  adaptive: { name: 'Adaptive split', note: 'Right answers while the share changes', state: 'waiting' },
}

function setCheck(id: string, state: State, note?: string): void {
  const c = checks[id]
  if (c.state === 'bad') return // a failure stays visible
  c.state = state
  if (note) c.note = note
  drawChecks()
}

function drawChecks(): void {
  const all = Object.values(checks)
  const word = { waiting: 'Waiting', ok: 'Passed', bad: 'Failed' }
  $('#checks').innerHTML = all.map((c) =>
    `<li class="${c.state}"><b>${word[c.state]}</b><strong>${c.name}</strong><span>${esc(c.note)}</span></li>`).join('')
  const bad = all.filter((c) => c.state === 'bad').length
  const ok = all.filter((c) => c.state === 'ok').length
  $('#checks-title').textContent = bad ? `${bad} of ${all.length} checks failed`
    : ok === all.length ? `All ${ok} checks passed`
    : `Checking this browser: ${ok} of ${all.length} done`
  if (bad) $<HTMLDetailsElement>('#log-box').open = true
}

function readCheck(line: string): void {
  let m: RegExpMatchArray | null
  if ((m = line.match(/^crossOriginIsolated = (\w+)/))) {
    if (m[1] === 'true') setCheck('isolation', 'ok')
    else setCheck('isolation', 'bad', 'The COOP/COEP headers are missing')
  } else if ((m = line.match(/^Wasm parallel_sum\(.*\) = (\d+) \(expected (\d+)\)/))) {
    if (m[1] === m[2]) setCheck('wasm', 'ok')
    else setCheck('wasm', 'bad', 'The threads added up to the wrong number')
  } else if (/^Wasm check FAILED/.test(line)) setCheck('wasm', 'bad', line)
  else if (/^WebGPU check PASSED/.test(line)) setCheck('gpu', 'ok')
  else if (/^WebGPU( check FAILED| is NOT available|: no GPU)/.test(line)) setCheck('gpu', 'bad', line)
  else if ((m = line.match(/^(Correctness|Split|Adaptive|Controller) check (PASSED|FAILED)(.*)/))) {
    const id = { Correctness: 'matmul', Split: 'split', Adaptive: 'adaptive', Controller: 'adaptive' }[m[1]]!
    const count = m[3].match(/(\d+) of (\d+)/)
    if (m[2] === 'FAILED') setCheck(id, 'bad', line)
    else if (m[1] !== 'Controller') setCheck(id, 'ok', count ? `${count[1]} of ${count[2]} answers correct` : undefined)
  }
}

// ---------------------------------------------------------------------------
// 2. The "running" bar

let running: HTMLButtonElement | null = null
let trouble = '' // the last line that reported a problem during this run
let step = ''    // "benchmark 4 of 9" during the final run

// Runs before main.ts handles the click.
document.addEventListener('click', (e) => {
  const b = (e.target as Element).closest<HTMLButtonElement>('#experiments button')
  if (!b || b.disabled || running) return
  running = b
  trouble = step = ''
  // Two experiments at once would spoil each other's timings.
  for (const other of document.querySelectorAll<HTMLElement>('.exp')) other.inert = true
  drawStatus('Starting...')
}, true)

// main.ts disables the button while its experiment runs and enables it at the end.
const watcher = new MutationObserver(() => {
  if (!running || running.disabled) return
  const name = running.textContent!.replace(/^Run /, '')
  running = null
  for (const e of document.querySelectorAll<HTMLElement>('.exp')) e.inert = false
  const box = $('#status')
  box.className = trouble ? 'status bad' : 'status ok'
  $('#status-title').textContent = trouble ? `Problem in ${name}` : `Finished: ${name}`
  $('#status-line').textContent = trouble || 'The results are below.'
  if (trouble) $<HTMLDetailsElement>('#log-box').open = true
})
if (ready) watcher.observe($('#experiments'), { subtree: true, attributes: true, attributeFilter: ['disabled'] })

function drawStatus(line: string): void {
  if (!running) return
  const box = $('#status')
  box.hidden = false
  box.className = 'status'
  $('#status-title').textContent = `Running ${running.textContent!.replace(/^Run /, '')}${step}. Keep this tab in front.`
  if (line.trim()) $('#status-line').textContent = line.replace(/^[=#\s]+|[=#\s]+$/g, '')
}

function readStatus(line: string): void {
  if (!running) return
  const m = line.match(/^#+ Repeat (\d+) of (\d+), benchmark (\d+) of (\d+)/)
  if (m) step = `, part ${m[3]} of ${m[4]}`
  if (/FAILED|WRONG|^STOPPED|^WARNING/.test(line)) trouble = line.trim()
  drawStatus(line)
}

// ---------------------------------------------------------------------------
// 3. The result charts

type Bar = { label: string; ms: number; share: number | null; wrong: boolean } // share: GPU part, null = not CPU/GPU
type Panel = { title: string; intro: string; sizes: Map<number, { bars: Bar[]; extra: string }>; html: string }

const panel = (title: string, intro: string): Panel => ({ title, intro, sizes: new Map(), html: '' })
const panels: Record<string, Panel> = {
  base: panel('Each engine alone', 'Median time for one multiply. Shorter is faster.'),
  split: panel('Fixed splits', 'Median time for each GPU share of the rows. Shorter is faster.'),
  adaptive: panel('Adaptive split', 'Median times, with the adaptive runtime after it has settled. Shorter is faster.'),
  bugs: panel('Bug checks', ''),
  overheads: panel('Overheads', 'What every call costs before any useful work, and the top speed after that.'),
  when: panel('When to split', 'The fastest option measured for each case. A split must win by at least 5% to count.'),
}
let current = ''     // the panel the log lines belong to right now
let size = 0         // the matrix size, for the adaptive benchmark
let runs: { mode: string; share: number; ok: boolean }[] = []
let bestFixed: Bar | null = null
let ends: Bar[] = []
let items: string[] = []
let speeds: string[] = []
let cells: { threads: number; n: number; winner: string }[] = []

function start(name: string): void {
  current = name
  panels[name].sizes.clear()
  panels[name].html = ''
  items = []
  speeds = []
  cells = []
}

function addBar(name: string, n: number, bar: Bar): void {
  const p = panels[name]
  if (!p.sizes.has(n)) p.sizes.set(n, { bars: [], extra: '' })
  p.sizes.get(n)!.bars.push(bar)
  drawPanel(name)
}

function drawSize(n: number, bars: Bar[], extra: string): string {
  const slowest = Math.max(...bars.map((b) => b.ms))
  const fastest = Math.min(...bars.filter((b) => !b.wrong).map((b) => b.ms))
  const rows = bars.map((b) => {
    const parts = b.share === null ? '<i class="ts" style="flex:1"></i>'
      : `<i class="gpu" style="flex:${b.share}"></i><i class="cpu" style="flex:${1 - b.share}"></i>`
    const note = b.wrong ? '<em class="wrong">Wrong answer</em>' : b.ms === fastest && bars.length > 1 ? '<em>Fastest</em>' : ''
    return `<div class="row"><span>${b.label}</span><div class="track"><div class="bar" style="width:${(100 * b.ms) / slowest}%">${parts}</div></div>` +
      `<span class="num">${ms(b.ms)} ${note}</span></div>`
  }).join('')
  return `<div class="size"><h4>${n} × ${n}</h4>${rows}${extra}</div>`
}

function drawPanel(name: string): void {
  const p = panels[name]
  $('#empty').hidden = true
  let el = document.querySelector<HTMLElement>(`#panel-${name}`)
  if (!el) {
    el = document.createElement('article')
    el.id = `panel-${name}`
    $('#results').prepend(el) // newest on top
  }
  const key = p.sizes.size
    ? `<p class="key"><i class="gpu"></i>GPU rows <i class="cpu"></i>CPU rows${name === 'base' ? ' <i class="ts"></i>Plain TypeScript' : ''}</p>` : ''
  el.innerHTML = `<h3>${p.title}</h3><p>${p.intro}</p>${key}<div class="sizes">` +
    [...p.sizes].map(([n, s]) => drawSize(n, s.bars, s.extra)).join('') + `</div>${p.html}`
}

// The 20 adaptive runs as 20 columns: GPU part on top, CPU part below.
function drawTrace(): string {
  const cols = runs.map((r) => `<div><i class="gpu" style="flex:${r.share}"></i><i class="cpu" style="flex:${1 - r.share}"></i></div>`).join('')
  return `<div class="trace" role="img" aria-label="Rows given to the GPU and the CPU in each adaptive run">${cols}</div>` +
    `<p class="small">Who did the rows in each of the ${runs.length} adaptive runs, first to last</p>`
}

function readResult(line: string): void {
  let m: RegExpMatchArray | null

  // Which experiment is starting?
  if (/^Benchmark: /.test(line)) return start('base')
  if (/^Split benchmark: /.test(line)) return start('split')
  if (/^Adaptive benchmark at /.test(line)) return start('adaptive')
  if (/^Week seven: bug checks/.test(line)) return start('bugs')
  if (/^Overhead study: /.test(line)) return start('overheads')
  if (/^Part A: decision map/.test(line)) return start('when')
  if (/(benchmark|study) done/i.test(line)) { current = ''; return }

  if (current === 'base') {
    // wasm x8       512       4.10        3.90     65.47  OK
    m = line.match(/^(ts|gpu|wasm x(\d+))\s+(\d+)\s+([\d.]+)\s+(?:[\d.]+|-)\s+[\d.]+\s+(ref|OK|WRONG)$/)
    if (!m) return
    const label = m[1] === 'ts' ? 'TypeScript' : m[1] === 'gpu' ? 'GPU' : `CPU, ${m[2]} thread${m[2] === '1' ? '' : 's'}`
    addBar('base', +m[3], { label, ms: +m[4], share: m[1] === 'ts' ? null : m[1] === 'gpu' ? 1 : 0, wrong: m[5] === 'WRONG' })
  } else if (current === 'split') {
    //  512        25%       128      3.20 ...  OK
    m = line.match(/^\s*(\d+)\s+(\d+)%\s+\d+\s+([\d.]+)\s.*\s(ref|OK|WRONG)$/)
    if (!m) return
    const label = m[2] === '0' ? 'CPU only' : m[2] === '100' ? 'GPU only' : `${m[2]}% GPU`
    addBar('split', +m[1], { label, ms: +m[3], share: +m[2] / 100, wrong: m[4] === 'WRONG' })
  } else if (current === 'adaptive') readAdaptive(line)
  else if (current === 'bugs') {
    m = line.match(/^\s+(OK|WRONG)\s+(.*)/)
    if (m) items.push(`<li class="${m[1] === 'OK' ? 'ok' : 'bad'}"><b>${m[1] === 'OK' ? 'Passed' : 'Failed'}</b><span>${esc(m[2])}</span></li>`)
    else if (/PASSED|FAILED/.test(line)) panels.bugs.intro = esc(line)
    else return
    panels.bugs.html = `<ul class="list">${items.join('')}</ul>`
    drawPanel('bugs')
  } else if (current === 'overheads') {
    if ((m = line.match(/^\s+GPU (.+): ([\d.]+) ms in total, shader ([\d.]+|-)/))) {
      speeds.push(`<tr><th scope="row">GPU ${esc(m[1])}</th><td>${ms(+m[2])}</td><td>${m[3] === '-' ? '-' : ms(+m[3])}</td></tr>`)
      drawOverheads()
      return
    }
    m = line.match(/^\s+(gpu|wasm-(\d+)t)\s+fixed cost ([\d.]+) ms per call, top speed (\S+) GFLOP/)
    if (!m) return
    const who = m[1] === 'gpu' ? 'GPU' : `CPU, ${m[2]} thread${m[2] === '1' ? '' : 's'}`
    items.push(`<tr><th scope="row">${who}</th><td>${ms(+m[3])}</td><td>${esc(m[4])} GFLOP/s</td></tr>`)
    drawOverheads()
  } else if (current === 'when') {
    m = line.match(/^\s+(\d+)\s+(\d+) \| (cpu-only|gpu-only|split)(?: (\d+)%)?/)
    if (!m) return
    const winner = m[3] === 'split' ? `<td class="split">Split, ${m[4]}% GPU</td>`
      : m[3] === 'cpu-only' ? '<td class="cpu">CPU only</td>' : '<td class="gpu">GPU only</td>'
    cells.push({ threads: +m[1], n: +m[2], winner })
    drawMap()
  }
}

function drawOverheads(): void {
  const table = (head: string, rows: string[]) => `<table><thead><tr>${head}</tr></thead><tbody>${rows.join('')}</tbody></table>`
  panels.overheads.html = table('<th>Engine</th><th>Fixed cost per call</th><th>Top speed</th>', items) +
    (speeds.length ? table('<th>Same GPU multiply...</th><th>Total time</th><th>Shader only</th>', speeds) : '')
  drawPanel('overheads')
}

function readAdaptive(line: string): void {
  let m: RegExpMatchArray | null
  if ((m = line.match(/^== (\d+) x/))) {
    size = +m[1]
    runs = []
    ends = []
    bestFixed = null
  } else if (/^fixed: /.test(line)) {
    const all = [...line.matchAll(/(\d+)% ([\d.]+) ms/g)].map((x) => ({ share: +x[1] / 100, ms: +x[2] }))
    if (!all.length) return
    const at = (share: number) => all.find((x) => x.share === share)
    const cpu = at(0), gpu = at(1)
    if (cpu) ends.push({ label: 'CPU only', ms: cpu.ms, share: 0, wrong: false })
    if (gpu) ends.push({ label: 'GPU only', ms: gpu.ms, share: 1, wrong: false })
    // Only the shares in between: 0% and 100% already have their own bars.
    const between = all.filter((x) => x.share > 0 && x.share < 1)
    if (between.length) {
      const b = between.reduce((x, y) => (y.ms < x.ms ? y : x))
      bestFixed = { label: `Best split, ${Math.round(b.share * 100)}%`, ms: b.ms, share: b.share, wrong: false }
    }
  } else if ((m = line.match(/^\s*\d+\s+(split|cpu-only|gpu-only|probe|check|trial)\s+([\d.]+)%\s.*\s(OK|WRONG)$/))) {
    runs.push({ mode: m[1], share: +m[2] / 100, ok: m[3] === 'OK' }) // drawn only once all runs are in
  } else if ((m = line.match(/adaptive ended in mode (\S+), settled at GPU share ([\d.]+)% after \d+ runs, ([\d.]+) ms/))) {
    const bars = [...ends]
    if (bestFixed) bars.push(bestFixed)
    bars.push({ label: 'Adaptive', ms: +m[3], share: +m[2] / 100, wrong: runs.some((r) => !r.ok) })
    panels.adaptive.sizes.set(size, { bars, extra: drawTrace() })
    drawPanel('adaptive')
  }
}

function drawMap(): void {
  const sizes = [...new Set(cells.map((c) => c.n))]
  const threads = [...new Set(cells.map((c) => c.threads))]
  const head = sizes.map((n) => `<th scope="col">${n} × ${n}</th>`).join('')
  const body = threads.map((t) => `<tr><th scope="row">${t} CPU thread${t > 1 ? 's' : ''}</th>` +
    sizes.map((n) => cells.find((c) => c.threads === t && c.n === n)?.winner ?? '<td></td>').join('') + '</tr>').join('')
  panels.when.html = `<div class="scroll"><table class="map"><thead><tr><th>Matrix size</th>${head}</tr></thead><tbody>${body}</tbody></table></div>`
  drawPanel('when')
}

// ---------------------------------------------------------------------------

export function onLog(message: string): void {
  if (!ready) return
  readCheck(message)
  readStatus(message)
  readResult(message)
}

// Show the week seven buttons only when the week seven files are there.
const week7 = Object.keys(import.meta.glob('./check-bugs.ts')).length > 0
for (const el of document.querySelectorAll<HTMLElement>('[data-week7]')) el.hidden = !week7
if (ready) drawChecks()
