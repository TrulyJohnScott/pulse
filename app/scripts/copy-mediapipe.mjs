// Copy MediaPipe's browser runtime (WebAssembly) next to the face model, so the page serves it itself
// and visitors' browsers never fetch anything from Google. Runs before every build.
import { cpSync, mkdirSync } from 'node:fs'
const src = 'node_modules/@mediapipe/tasks-vision/wasm', dst = 'public/assets/mediapipe/wasm'
mkdirSync(dst, { recursive: true })
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) cpSync(`${src}/${f}`, `${dst}/${f}`)
