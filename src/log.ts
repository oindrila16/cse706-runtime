import { onLog } from './ui.ts'

// Writes a line to the page's full log and to the browser console, and lets
// ui.ts turn it into the check list and the charts.
export function log(message: string): void {
  console.log(message)
  document.querySelector('#log')?.append(message + '\n')
  try {
    onLog(message)
  } catch (err) {
    console.error('ui.ts could not draw this line:', err) // never let the display stop a benchmark
  }
}
