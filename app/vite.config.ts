import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Pulse is a static site (pulse.shabilabs.fyi): `npm run build` writes dist/. There is no server; the
// pulse is measured in each visitor's browser.
export default defineConfig({
  plugins: [react()],
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 6000 },
})
