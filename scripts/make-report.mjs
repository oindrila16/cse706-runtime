// Week six: builds the report from report/report.md and your week-five results.
//
//   npm run report                 report/build/report.html (+ report.pdf if Chrome is found)
//   npm run report -- --no-pdf     HTML only
//
// It reads:
//   report/report.md               the text you write
//   report/figures/                your own pictures (architecture.svg is already there)
//   results/final/charts/          the charts and summary.md that `npm run charts` made
// and fills in these markers, each on a line of its own:
//   {{figure:NAME|Caption}}   picture NAME.png or NAME.svg from report/figures or the charts folder,
//                             numbered "Figure 1", "Figure 2", ... in order
//   {{table:baseline|Caption}}    table 1 of summary.md (week two)
//   {{table:split|Caption}}       table 2 of summary.md (week three)
//   {{table:adaptive|Caption}}    table 3 of summary.md (week four)
//   {{table:conditions|Caption}}  the run-conditions table
//   {{key-numbers}}           the "Key numbers" sentences, as draft text to rewrite
//   {{machine}}               browser, CPU threads and date of the run
// Then it prints what is left to do: TODOs, a missing results folder, the word count.
import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { Marked } from 'marked'

const root = process.cwd()
const src = path.join(root, 'report', 'report.md')
const myFigures = path.join(root, 'report', 'figures')
const chartsDir = path.join(root, 'results', 'final', 'charts')
const outDir = path.join(root, 'report', 'build')
const wantPdf = !process.argv.includes('--no-pdf')

if (!fs.existsSync(src)) {
  console.error('No report/report.md. Run this from the project folder (cd ~/code/cse706-runtime).')
  process.exit(1)
}
fs.rmSync(outDir, { recursive: true, force: true })
fs.mkdirSync(path.join(outDir, 'figures'), { recursive: true })

const todo = [] // things the student still has to do

// ---------------------------------------------------------------- front matter (title, authors, ...)

let text = fs.readFileSync(src, 'utf8').replace(/\r\n/g, '\n')
const meta = {}
const fm = text.match(/^---\n([\s\S]*?)\n---\n/)
if (fm) {
  for (const line of fm[1].split('\n')) {
    const m = line.match(/^(\w+):\s*"?(.*?)"?\s*$/)
    if (m) meta[m[1]] = m[2]
  }
  text = text.slice(fm[0].length)
}

// Notes for the student (<!-- ... -->) never go into the report.
text = text.replace(/<!--[\s\S]*?-->\n?/g, '')

// ---------------------------------------------------------------- summary.md, split into its parts

const summaryPath = path.join(chartsDir, 'summary.md')
const haveResults = fs.existsSync(summaryPath)
const parts = {} // heading -> lines under it
if (haveResults) {
  let cur = null
  for (const line of fs.readFileSync(summaryPath, 'utf8').split('\n')) {
    const h = line.match(/^## (.*)/)
    if (h) { cur = h[1]; parts[cur] = []; continue }
    if (cur) parts[cur].push(line)
  }
} else {
  todo.push('No results/final/charts/summary.md yet. Do weeks five Parts 5 and 6 (real run, then `npm run charts`).')
}
const part = (start) => Object.entries(parts).find(([h]) => h.startsWith(start))?.[1] ?? null
const tableOnly = (lines) => lines.filter((l) => l.startsWith('|')).join('\n')
const machine = haveResults ? (fs.readFileSync(summaryPath, 'utf8').match(/^Machine: (.*?)\. Browser string/m)?.[1] ?? '') : ''

const TABLES = { baseline: '1.', split: '2.', adaptive: '3.', conditions: 'Run conditions' }
const NOTES = {
  baseline: 'Median total time across repeats (lowest to highest repeat in brackets), then GFLOP/s.',
  split: 'Median total time in ms for each GPU share (lowest to highest repeat in brackets).',
  adaptive: 'Adaptive ms is the median of its last 10 runs. Comma-separated values are one per repeat.',
  conditions: '',
}

// ---------------------------------------------------------------- figures and tables

let figN = 0, tabN = 0
const findPicture = (name) => {
  for (const dir of [myFigures, chartsDir]) {
    for (const ext of ['.png', '.svg', '.jpg']) {
      const p = path.join(dir, name + ext)
      if (fs.existsSync(p)) return p
    }
  }
  return null
}

text = text.replace(/^\{\{(figure|table):([\w-]+)\|(.*?)\}\}\s*$/gm, (all, kind, name, caption) => {
  if (kind === 'figure') {
    figN++
    const p = findPicture(name)
    if (!p) {
      todo.push(`Figure ${figN} (${name}): no picture called ${name}.png or .svg in report/figures or results/final/charts.`)
      return `> **Figure ${figN} missing:** ${name}\n`
    }
    fs.copyFileSync(p, path.join(outDir, 'figures', path.basename(p)))
    return `<figure>\n<img src="figures/${path.basename(p)}" alt="${caption.replace(/"/g, '&quot;')}">\n<figcaption><b>Figure ${figN}.</b> ${caption}</figcaption>\n</figure>\n`
  }
  tabN++
  const lines = TABLES[name] ? part(TABLES[name]) : null
  if (!TABLES[name]) todo.push(`Table ${tabN}: unknown table "${name}" (use baseline, split, adaptive or conditions).`)
  if (!lines) return `> **Table ${tabN} missing:** ${name} (no results yet)\n`
  const note = NOTES[name] ? `\n<p class="tablenote">${NOTES[name]}</p>\n` : ''
  return `<p class="caption"><b>Table ${tabN}.</b> ${caption}</p>\n\n${tableOnly(lines)}\n${note}`
})

text = text.replace(/^\{\{key-numbers\}\}\s*$/gm, () => {
  const lines = part('Key numbers')
  todo.push('{{key-numbers}} is still in report.md: rewrite those sentences in your own words in Results, then delete the marker.')
  if (!lines) return ''
  return `<div class="draft">\n\n**Draft sentences from your data (rewrite them in your own words, then delete the key-numbers marker in report.md):**\n\n${lines.filter((l) => l.startsWith('- ')).join('\n')}\n\n</div>\n`
})
text = text.replace(/\{\{machine\}\}/g, machine || 'TODO: machine (run `npm run charts` first)')

const leftover = text.match(/\{\{[^}]*\}\}/g)
if (leftover) todo.push(`Markers not understood: ${[...new Set(leftover)].join(', ')}. Check the spelling, and that each is on a line of its own.`)

// ---------------------------------------------------------------- what's left to do

const todoLines = text.split('\n').map((l, i) => ({ l, i })).filter(({ l }) => /\bTODO\b/.test(l))
for (const [k, v] of Object.entries(meta)) if (/\bTODO\b/.test(v)) todo.push(`Front matter "${k}" still says TODO.`)
const words = text.replace(/<[^>]+>/g, ' ').replace(/^\|.*$/gm, ' ').replace(/[#*_`>|-]/g, ' ').split(/\s+/).filter(Boolean).length

// ---------------------------------------------------------------- HTML

const marked = new Marked({ gfm: true })
const body = marked.parse(text)
const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;')
const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${esc(meta.title ?? 'Report')}</title>
<style>
  @page { size: A4; margin: 22mm 20mm; }
  body { font-family: "Times New Roman", Times, serif; font-size: 11.5pt; line-height: 1.45; color: #111;
         max-width: 170mm; margin: 0 auto; padding: 12mm 0; }
  header { text-align: center; margin-bottom: 8mm; }
  header h1 { font-size: 20pt; margin: 0 0 3mm; line-height: 1.2; }
  header p { margin: 1mm 0; font-size: 12pt; }
  h2 { font-size: 14pt; margin: 7mm 0 2mm; break-after: avoid; }
  h3 { font-size: 12pt; margin: 5mm 0 2mm; break-after: avoid; }
  p { margin: 0 0 2.5mm; text-align: justify; }
  figure { margin: 4mm 0; text-align: center; break-inside: avoid; }
  figure img { max-width: 100%; border: 1px solid #ddd; }
  figcaption, .caption { font-size: 10pt; text-align: center; margin: 1.5mm 0; }
  .tablenote { font-size: 9pt; color: #444; text-align: left; }
  table { border-collapse: collapse; margin: 2mm auto; font-size: 8.5pt; font-family: Helvetica, Arial, sans-serif; break-inside: avoid; }
  th, td { border-top: 1px solid #bbb; border-bottom: 1px solid #bbb; padding: 1.2mm 2mm; text-align: right; }
  th { border-top: 1.5px solid #111; border-bottom: 1px solid #111; }
  td:first-child, th:first-child { text-align: left; }
  code { font-size: 10pt; }
  .draft { border: 2px dashed #e07b00; padding: 1mm 4mm; margin: 3mm 0; background: #fff8ef; }
  blockquote { border-left: 4px solid #d33; margin: 3mm 0; padding: 1mm 4mm; background: #fff0f0; }
</style>
</head>
<body>
<header>
  <h1>${esc(meta.title)}</h1>
  ${meta.authors ? `<p>${esc(meta.authors)}</p>` : ''}
  ${meta.course ? `<p>${esc(meta.course)}</p>` : ''}
  ${meta.date ? `<p>${esc(meta.date)}</p>` : ''}
</header>
${body}
</body>
</html>
`
const htmlPath = path.join(outDir, 'report.html')
fs.writeFileSync(htmlPath, html)
console.log('Wrote report/build/report.html')

// ---------------------------------------------------------------- PDF, using Chrome in the background

function findChrome() {
  const candidates = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    `${process.env.HOME}/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`,
    '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ]
  return candidates.find((p) => fs.existsSync(p)) ?? null
}
if (wantPdf) {
  const chrome = findChrome()
  const pdfPath = path.join(outDir, 'report.pdf')
  if (!chrome) {
    console.log('Chrome not found, so no PDF. Open report/build/report.html in Chrome and use File > Print > Save as PDF.')
  } else {
    try {
      execFileSync(chrome, ['--headless', '--disable-gpu', '--no-pdf-header-footer', `--print-to-pdf=${pdfPath}`,
        'file://' + htmlPath], { stdio: 'ignore', timeout: 120000 })
      console.log('Wrote report/build/report.pdf')
    } catch (e) {
      console.log(`Could not make the PDF (${e.message.split('\n')[0]}). Open report/build/report.html in Chrome and use File > Print > Save as PDF.`)
    }
  }
}

// ---------------------------------------------------------------- report

console.log(`\nAbout ${words} words (tables not counted). ${figN} figures, ${tabN} tables.`)
if (todoLines.length) {
  console.log(`\n${todoLines.length} TODO line(s) left in report.md:`)
  for (const { l } of todoLines.slice(0, 30)) console.log('  - ' + l.trim().slice(0, 100))
}
if (todo.length) console.log('\nAlso to do:\n' + todo.map((s) => '  - ' + s).join('\n'))
if (!todoLines.length && !todo.length) console.log('\nNo TODOs left. Read the PDF once from start to end before you submit.')
