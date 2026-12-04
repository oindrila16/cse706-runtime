// Writes a line both to the page and to the browser console.
export function log(message: string): void {
  console.log(message)
  const el = document.querySelector<HTMLPreElement>('#log')
  if (el) el.textContent += message + '\n'
}