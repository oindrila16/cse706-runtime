// The page lab.html: extra tests for the pause effect, the new adaptive rules and the best share at 2048.
import '../style.css'
import { battery } from '../blur/study.ts'
import { adaptiveStudy, type AdaptiveResults } from './adaptive-test.ts'
import { KINDS, pauseStudy, type PauseResults } from './pause.ts'
import { shareStudy, type ShareResults } from './shares.ts'
import { checkSmart, type SmartCheck } from './smart-check.ts'
import { QUICK, type Spread } from './stats.ts'

type Results = { kind: 'lab'; quick: boolean; info: Record<string, unknown>; smartCheck: SmartCheck[]
  pause?: PauseResults; adaptive?: AdaptiveResults; shares?: ShareResults
  hidden: Record<string, number>; errors: Record<string, string> }

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
const all = $<HTMLButtonElement>('#run-all'), pauseOnly = $<HTMLButtonElement>('#run-pause')
const ms = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2))
const pct = (x: number) => `${Math.round(x * 100)}%`
const range = (s: Spread) => `${ms(s.median)} <span class="small">(${ms(s.q1)} to ${ms(s.q3)})</span>`
const table = (head: string[], rows: string[][]) => `<div class="scroll"><table><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead>` +
  `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join('')}</tr>`).join('')}</tbody></table></div>`

function box(kind: '' | 'ok' | 'bad', title: string, line: string): void {
  $('#status').hidden = false
  $('#status').className = `status ${kind}`
  $('#status-title').textContent = title
  $('#status-line').textContent = line
}

function browserName(): string {
  const ua = navigator.userAgent
  return /Edg\//.test(ua) ? 'edge' : /Firefox\//.test(ua) ? 'firefox' : /Chrome\//.test(ua) ? 'chrome' : /Safari\//.test(ua) ? 'safari' : 'browser'
}

// ---- Results ----

function draw(r: Results): void {
  let html = ''
  if (r.pause) {
    const s = r.pause.summary, jobs = [...new Set(r.pause.rows.map((x) => x.job))].sort()
    const pauses = [...new Set(s.filter((x) => x.kind === 'rest').map((x) => x.wanted_ms))]
    html += `<article><h3>How much slower after a pause</h3><p>1.0 is the speed without pauses. 2.0 means the same job took twice as long.</p>` +
      table(['GPU job', 'No pause', ...pauses.map((p) => `${p} ms`)], jobs.map((job) => {
        const base = s.find((x) => x.job === job && x.kind === 'no pause')!
        return [job, `${ms(base.total_ms)} ms`, ...pauses.map((p) => s.find((x) => x.job === job && x.kind === 'rest' && x.wanted_ms === p)!.slowdown.toFixed(1))]
      })) + '</article>'
    const kinds = [...new Set(s.filter((x) => x.kind === 'tiny GPU jobs').map((x) => `${x.job}|${x.wanted_ms}`))]
    html += `<article><h3>What happens during the pause</h3><p>Times slower than without a pause.</p>` +
      table(['GPU job and pause', ...KINDS.slice(1)], kinds.map((k) => {
        const [job, p] = k.split('|')
        return [`${job}, ${p} ms`, ...KINDS.slice(1).map((kind) => s.find((x) => x.job === job && x.kind === kind && x.wanted_ms === Number(p))?.slowdown.toFixed(1) ?? '')]
      })) + '</article>'
  }
  if (r.adaptive) {
    html += `<article><h3>Old and new adaptive rules</h3><p>Median ms, with the middle half of the runs in brackets. The best fixed share is what a perfect runtime would choose.</p>` +
      table(['Task', 'GPU only', 'Best fixed share', 'Old rules', 'New rules', 'Old choices', 'New choices', 'Learning, old and new'], r.adaptive.summary.map((a) =>
        [`${a.task} ${a.size}`, range(a.gpu), `${pct(a.best_share)}: ${range(a.best)}`, range(a.old), range(a.new), a.old_shares.map(pct).join(', '), a.new_shares.map(pct).join(', '),
          `${(a.old_learning_ms / 1000).toFixed(1)} s, ${(a.new_learning_ms / 1000).toFixed(1)} s`])) + '</article>'
  }
  if (r.shares) {
    const fine = r.shares.cells.filter((c) => c.part === 'fine')
    const gpu = fine.find((c) => c.share === 1)!.median
    html += `<article><h3>Matrix size ${fine[0].size}: every share</h3><p>All CPU threads. The last column is the 95% confidence interval of the median, for this session only.</p>` +
      table(['GPU share', 'Median ms (middle half)', 'Compared with GPU only', '95% interval'], fine.map((c) =>
        [pct(c.share), range(c), `${((c.median / gpu - 1) * 100).toFixed(1)}%`, `${ms(c.low)} to ${ms(c.high)}`])) + '</article>'
    const map = r.shares.cells.filter((c) => c.part === 'map')
    const shares = [...new Set(map.map((c) => c.share))]
    const rows = [...new Set(map.map((c) => `${c.threads}|${c.size}`))]
    html += `<article><h3>The decision map again</h3><p>Median ms for each GPU share, with the middle half of the runs in brackets.</p>` +
      table(['CPU threads, size', ...shares.map(pct)], rows.map((k) => {
        const mine = map.filter((c) => `${c.threads}|${c.size}` === k)
        return [k.replace('|', ', '), ...shares.map((s) => range(mine.find((c) => c.share === s)!))]
      })) + '</article>'
  }
  if (html) $('#empty').hidden = true
  $('#results').innerHTML = html
}

function save(r: Results): string {
  const when = new Date()
  const two = (x: number) => String(x).padStart(2, '0')
  const name = `lab-${r.quick ? 'quick-' : ''}${browserName()}-${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())}-${two(when.getHours())}${two(when.getMinutes())}.json`
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([JSON.stringify(r)], { type: 'application/json' }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
  return name
}

// ---- Running ----

async function run(parts: ('pause' | 'adaptive' | 'shares')[]): Promise<void> {
  const power = await battery()
  if (power?.charging === false) {
    box('bad', 'Please plug in the charger', 'The laptop slows down on battery, so the times would be wrong. Plug it in and press the button again.')
    return
  }
  all.disabled = pauseOnly.disabled = true
  const started = performance.now()
  const r: Results = { kind: 'lab', quick: QUICK, smartCheck: smart, hidden: {}, errors: {},
    info: { date: new Date().toISOString(), userAgent: navigator.userAgent, cpuThreads: navigator.hardwareConcurrency, parts, chargingBefore: power?.charging ?? null } }
  let part = ''
  const count = () => { if (document.visibilityState === 'hidden') r.hidden[part] = (r.hidden[part] ?? 0) + 1 }
  document.addEventListener('visibilitychange', count)
  const lock = await navigator.wakeLock?.request('screen').catch(() => null)
  const status = (text: string) => box('', `Running for ${Math.floor((performance.now() - started) / 60000)} min. Keep this tab in front and don't use the laptop.`, text)
  for (part of parts) {
    try { // a problem in one part does not lose the others
      if (part === 'pause') r.pause = await pauseStudy(status)
      if (part === 'adaptive') r.adaptive = await adaptiveStudy(status)
      if (part === 'shares') r.shares = await shareStudy(status)
    } catch (err) {
      r.errors[part] = String(err)
    }
    draw(r)
  }
  document.removeEventListener('visibilitychange', count)
  await lock?.release().catch(() => {})
  Object.assign(r.info, { chargingAfter: (await battery())?.charging ?? null, durationS: Math.round((performance.now() - started) / 1000) })
  const file = save(r)
  const wrong = (r.adaptive?.wrongAnswers ?? 0) + (r.shares?.wrongAnswers ?? 0)
  const problems = [...Object.entries(r.errors).map(([k, v]) => `${k}: ${v}`), ...(wrong ? [`${wrong} wrong answers`] : [])]
  if (problems.length) box('bad', 'There was a problem', `${problems.join('. ')}. What was measured is saved as ${file} in your Downloads folder.`)
  else if (Object.keys(r.hidden).length) box('bad', 'Finished, but the tab was hidden during the test', `The times may be wrong, so please run it once more. Saved as ${file} in your Downloads folder.`)
  else box('ok', 'Finished', `Saved as ${file} in your Downloads folder. The results are also below.`)
  all.disabled = !canSplit
  pauseOnly.disabled = false
}

all.addEventListener('click', () => void run(['pause', 'adaptive', 'shares']))
pauseOnly.addEventListener('click', () => void run(['pause']))

const smart = checkSmart()
let canSplit = false
if (!crossOriginIsolated) box('bad', 'This page must be opened through npm run dev', 'Use the address http://localhost:5173/lab.html')
else if (!(await navigator.gpu?.requestAdapter())) box('bad', 'This browser has no WebGPU', 'Please try a newer version, or another browser.')
else {
  const failed = smart.filter((c) => !c.ok)
  canSplit = failed.length === 0
  if (canSplit) box('', 'Ready', `The new rules passed all ${smart.length} checks. Plug in the charger, close other apps and tabs, then press a button.`)
  else box('bad', 'The new rules failed a check', failed.map((c) => c.name).join(', '))
  all.disabled = !canSplit
  pauseOnly.disabled = false
}
