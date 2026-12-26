// The blur page (blur.html): checks, live demo and timing tests for the second task.
import '../style.css'
import './blur.css'
import { median } from '../steady.ts'
import { runChecks, type Check } from './checks.ts'
import { clearDemo, runDemo, showBefore } from './demo.ts'
import { battery, runStudy, type Results } from './study.ts'

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!
const ms = (x: number) => `${x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ms`
const percent = (x: number) => `${Math.round(x * 100)}%`
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`)
const demoButton = $<HTMLButtonElement>('#demo-run')
const testButton = $<HTMLButtonElement>('#blur-run')

function setBusy(busy: boolean): void { // only one thing may run at a time
  demoButton.disabled = testButton.disabled = $<HTMLFieldSetElement>('#demo-sizes').disabled = busy
}

function box(kind: '' | 'ok' | 'bad', title: string, line: string): void {
  $('#status').hidden = false
  $('#status').className = `status ${kind}`
  $('#status-title').textContent = title
  $('#status-line').textContent = line
}

// ---- Checks ----

const checks: Check[] = []
function addCheck(c: Check): void {
  checks.push(c)
  $('#checks-list').innerHTML = checks.map((x) =>
    `<li class="${x.failures ? 'bad' : 'ok'}"><b>${x.failures ? 'Failed' : 'Passed'}</b><strong>${esc(x.name)}</strong>` +
    `<span>${x.cases - x.failures} of ${x.cases} right${x.note ? `. ${esc(x.note)}` : ''}</span></li>`).join('')
}
function checksTitle(): boolean {
  const bad = checks.filter((c) => c.failures).length
  $('#checks-title').textContent = bad ? `${bad} of ${checks.length} checks failed` : `All ${checks.length} checks passed`
  return bad === 0
}

// ---- Results ----

function draw(r: Results): void {
  $('#empty').hidden = true
  const threads = [...new Set(r.cells.map((c) => c.threads))], sizes = [...new Set(r.cells.map((c) => c.size))]
  const table = (head: string[], rows: string[], cls = '') => `<div class="scroll"><table class="${cls}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`
  const word = { 'cpu-only': 'CPU only', 'gpu-only': 'GPU only', split: 'Split' }
  let html = ''
  if (r.cells.length) {
    const rows = sizes.map((n) => `<tr><th scope="row">${n} × ${n}</th>` + threads.map((t) => {
      const c = r.cells.find((x) => x.size === n && x.threads === t)
      return c ? `<td class="${c.winner.replace('-only', '')}">${word[c.winner]}${c.winner === 'split' ? `, ${percent(c.split_share)} GPU` : ''}</td>` : '<td></td>'
    }).join('') + '</tr>')
    html += `<article><h3>When to split</h3><p>The fastest option for each case. A split must win by at least 5% to count.</p>` +
      table(['Picture size', ...threads.map((t) => `${t} CPU thread${t > 1 ? 's' : ''}`)], rows, 'map') + '</article>'
  }
  if (r.adaptive.length) {
    const mid = (n: number, key: 'cpu_ms' | 'gpu_ms' | 'split_ms' | 'adaptive_ms') => median(r.adaptive.filter((a) => a.size === n).map((a) => a[key]))
    const done = [...new Set(r.adaptive.map((a) => a.size))]
    const choice = (n: number) => r.adaptive.filter((a) => a.size === n).map((a) => a.mode === 'split' ? `split ${percent(a.share)}` : word[a.mode as 'cpu-only' | 'gpu-only']).join(', ')
    html += `<article><h3>Adaptive runtime</h3><p>Median times with all CPU threads, and what the runtime chose in each repeat.</p>` +
      table(['Picture size', 'CPU only', 'GPU only', 'Best split', 'Adaptive', 'Its choices'], done.map((n) =>
        `<tr><th scope="row">${n} × ${n}</th><td>${ms(mid(n, 'cpu_ms'))}</td><td>${ms(mid(n, 'gpu_ms'))}</td><td>${ms(mid(n, 'split_ms'))}</td><td>${ms(mid(n, 'adaptive_ms'))}</td><td>${choice(n)}</td></tr>`)) + '</article>'
  }
  if (r.steps.length) {
    const groups = [...new Set(r.steps.map((s) => `${s.size} ${s.engine}`))]
    html += `<article><h3>Where the time goes</h3><p>Each step timed on its own, so the total is a little longer than a normal run.</p>` +
      table(['Picture size', 'Engine', 'Copy in', 'Blur', 'Copy out'], groups.map((g) => {
        const rows = r.steps.filter((s) => `${s.size} ${s.engine}` === g)
        const mid = (key: 'copy_in_ms' | 'compute_ms' | 'copy_out_ms') => ms(median(rows.map((s) => s[key])))
        return `<tr><th scope="row">${rows[0].size} × ${rows[0].size}</th><td>${rows[0].engine.toUpperCase()}</td><td>${mid('copy_in_ms')}</td><td>${mid('compute_ms')}</td><td>${mid('copy_out_ms')}</td></tr>`
      })) + '</article>'
  }
  $('#results').innerHTML = html
}

function save(r: Results): void {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], { type: 'application/json' }))
  a.download = 'blur-results.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
}

// ---- Buttons ----

testButton.addEventListener('click', async () => {
  if ((await battery())?.charging === false) {
    box('bad', 'Please plug in the charger', 'The laptop slows down on battery, so the times would be wrong. Plug it in and press the button again.')
    return
  }
  setBusy(true)
  checks.length = 0
  $('#checks-title').textContent = 'Checking again, with more cases...'
  const r = await runStudy({
    status: (text) => box('', 'Running the blur tests. Keep this tab in front.', text),
    check: addCheck,
    draw,
  })
  checksTitle()
  save(r)
  const hidden = r.info.tabHiddenTimes as number
  if (r.error || r.wrongPictures) box('bad', 'There was a problem', `${r.error ?? `${r.wrongPictures} pictures were wrong`}. What was measured is saved in blur-results.json in your Downloads folder.`)
  else if (hidden) box('bad', 'Finished, but the tab was hidden during the test', 'The times may be wrong. Please run the tests once more and keep this tab in front.')
  else box('ok', 'Finished: blur tests', 'Saved as blur-results.json in your Downloads folder. The results are also below.')
  setBusy(false)
})

demoButton.addEventListener('click', async () => {
  setBusy(true)
  clearDemo()
  const status = $('#demo-status')
  status.classList.remove('wrong')
  try {
    await runDemo(Number($<HTMLInputElement>('#demo-sizes input:checked').value), (text) => { status.textContent = text })
  } catch (err) {
    status.textContent = `The demo stopped: ${err}`
    status.classList.add('wrong')
  }
  setBusy(false)
})

showBefore()
try {
  if (!crossOriginIsolated) throw new Error('the page is not cross-origin isolated: open it through npm run dev')
  await runChecks(true, addCheck)
  if (checksTitle()) setBusy(false)
  else box('bad', 'Some answers were wrong', 'See the failed checks above. The demo and the tests stay off until they pass.')
} catch (err) {
  $('#checks-title').textContent = 'This browser could not run the checks'
  box('bad', 'There was a problem', String(err))
}
