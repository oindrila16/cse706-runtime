import { defineConfig } from 'vite'

// These two headers turn on "cross-origin isolation".
// The browser only allows SharedArrayBuffer (and so Wasm threads)
// on pages that are cross-origin isolated.
const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

export default defineConfig({
  server: { headers: isolationHeaders },  // for `npm run dev`
  preview: { headers: isolationHeaders }, // for `npm run preview`
  // Two pages: matrix multiply (index.html) and image blur (blur.html).
  build: { target: 'esnext', rolldownOptions: { input: ['index.html', 'blur.html'] } },
})
