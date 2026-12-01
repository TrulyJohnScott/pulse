import { useEffect, useRef, useState } from 'react'
import { PulseCore, APP_OPTIONS, PRE, WIN, GHOSTS } from '../pulseCore'
import { Modes } from './Modes'

// Pulse: the live measurement. A fingertip, close-up skin or a face in front of the camera (or a video
// file, played and measured here) -> the pulse with each beat, the BPM and one heartbeat's shape.
// Everything runs in this browser; recordings are handed to the person to save, never uploaded.
// (Prep for finger sets the camera so green sits near 10.)

type Channel = 'red' | 'green'

const isVideo = (f: File) => f.type.startsWith('video') || /\.(mov|mp4|mkv|m4v|avi|webm)$/i.test(f.name)
const fmtDur = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : `${s.toFixed(0)} s`)
const CH: Record<Channel, { color: string; glow: string }> = {
  red: { color: '#ff6b7a', glow: 'rgba(255,107,122,' },
  green: { color: '#59f2a6', glow: 'rgba(89,242,166,' },
}
const css = (n: string) => getComputedStyle(document.documentElement).getPropertyValue(n).trim()
function fit(c: HTMLCanvasElement): [CanvasRenderingContext2D, number, number] {
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr) }
  const g = c.getContext('2d')!
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  return [g, w, h]
}

/** The standard finger process, on the green channel. */
const MORPH = 0.1  // each detected beat pulls the shown shape a tenth of the way toward it
function averageBeat(t: number[], v: number[], beats: number[], n = 160) {
  if (beats.length < 4 || t.length < 10) return null
  const ibi = beats.slice(1).map((b, i) => b - beats[i]).filter((x) => x > 0.3 && x < 2).sort((a, b) => a - b)
  if (ibi.length < 3) return null
  const T = ibi[Math.floor(ibi.length / 2)]
  const dt = (t.at(-1)! - t[0]) / (t.length - 1)
  const at = (x: number) => { const f = (x - t[0]) / dt, i = Math.floor(f); if (i < 0 || i >= v.length - 1) return NaN; return v[i] + (v[i + 1] - v[i]) * (f - i) }
  const acc = new Array(n).fill(0)
  let k = 0
  for (const b of beats) {
    const seg = Array.from({ length: n }, (_, j) => at(b - PRE * T + (j / (n - 1)) * T))
    if (seg.some((x) => !Number.isFinite(x))) continue
    const mn = Math.min(...seg), mx = Math.max(...seg), r = mx - mn || 1
    seg.forEach((x, j) => { acc[j] += (x - mn) / r })
    k++
  }
  if (!k) return null
  const y = acc.map((x) => x / k), mn = Math.min(...y), mx = Math.max(...y)
  return { y: y.map((x) => (x - mn) / (mx - mn || 1)), T, n: k }
}

// ---------------------------------------------------------------- camera lock + auto-exposure (the browser's version of record.py's k / u / [ / ])
function useCamera(stream: MediaStream | null, level: React.MutableRefObject<{ r: number; g: number } | null>) {
  const [caps, setCaps] = useState<any>({})
  const [settings, setSettings] = useState<any>({})
  const [locked, setLocked] = useState(false)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('')
  const track = () => stream?.getVideoTracks()[0]
  const refresh = () => { const t = track(); if (t) { setSettings(t.getSettings()); setCaps((t as any).getCapabilities?.() ?? {}) } }
  useEffect(() => { refresh(); const h = setInterval(refresh, 500); return () => clearInterval(h) }, [stream]) // eslint-disable-line react-hooks/exhaustive-deps
  const can = {
    exposure: !!caps.exposureMode?.includes?.('manual'), exposureTime: !!caps.exposureTime,
    wb: !!caps.whiteBalanceMode?.includes?.('manual'), focus: !!caps.focusMode?.includes?.('manual'),
    torch: !!caps.torch,
  }
  const [light, setLight] = useState(false)
  useEffect(() => { setLocked(false); setLight(false); setMsg('') }, [stream])
  const supported = [can.exposure && 'exposure', can.wb && 'white balance', can.focus && 'focus'].filter(Boolean) as string[]
  const apply = async (adv: any) => { const t = track(); if (t) await t.applyConstraints({ advanced: [adv] }) }
  const pinOthers = async () => {
    const s: any = track()?.getSettings() ?? {}
    const adv: any = {}
    if (can.wb) { adv.whiteBalanceMode = 'manual'; if (caps.colorTemperature && s.colorTemperature) adv.colorTemperature = s.colorTemperature }
    if (can.focus) { adv.focusMode = 'manual'; if (caps.focusDistance && s.focusDistance != null) adv.focusDistance = s.focusDistance }
    if (Object.keys(adv).length) await apply(adv).catch(() => {})
  }
  const lock = async () => {
    const s: any = track()?.getSettings() ?? {}
    if (!can.exposure && !can.wb && !can.focus) { setMsg("this camera doesn't let the browser lock anything"); return }
    try {
      if (can.exposure) await apply({ exposureMode: 'manual', ...(can.exposureTime && s.exposureTime ? { exposureTime: s.exposureTime } : {}) })
      await pinOthers(); setLocked(true); setMsg(`locked: ${supported.join(', ')}`)
    } catch (e) { setMsg(`lock failed: ${(e as Error).message}`) }
    refresh()
  }
  const unlock = async () => {
    const adv: any = {}
    if (can.exposure) adv.exposureMode = 'continuous'
    if (can.wb) adv.whiteBalanceMode = 'continuous'
    if (can.focus) adv.focusMode = 'continuous'
    try { await apply(adv); setLocked(false); setMsg('back on automatic') } catch (e) { setMsg(`unlock failed: ${(e as Error).message}`) }
    refresh()
  }
  /** The phone's light: on a phone the fingertip sits over the back camera and the light shines through it. */
  const torch = async (on: boolean) => {
    if (!can.torch) return
    try { await apply({ torch: on }); setLight(on) } catch (e) { setMsg(`light failed: ${(e as Error).message}`) }
  }
  const step = async (dir: -1 | 1) => {
    if (!locked || !can.exposureTime) return
    const r = caps.exposureTime, cur = (track()?.getSettings() as any)?.exposureTime ?? r.min
    await apply({ exposureMode: 'manual', exposureTime: Math.max(r.min, Math.min(r.max, cur * (dir > 0 ? 2 : 0.5))) }).catch(() => {})
    refresh()
  }
  /** Prep for finger: pin exposure, then step it until the green level inside the centre box is near
   *  `target` (brightness is roughly proportional to exposure time), then lock white balance and focus.
   *  Low green keeps red, which is far brighter through a fingertip, well away from clipping at 255. */
  const prep = async (target: number) => {
    if (can.torch && !light) { await torch(true); await new Promise((z) => setTimeout(z, 400)) }
    if (!can.exposure || !can.exposureTime) { setMsg("this camera doesn't let the browser set its exposure (iPhones don't): the pulse still shows, the camera just keeps adjusting"); return }
    setBusy(true)
    try {
      const r = caps.exposureTime
      let exp = (track()?.getSettings() as any)?.exposureTime ?? r.max / 4
      await apply({ exposureMode: 'manual', exposureTime: exp })
      for (let i = 0; i < 24; i++) {
        await new Promise((z) => setTimeout(z, 350))  // let a few frames through at the new exposure
        const lv = level.current
        if (!lv) continue
        setMsg(`adjusting exposure: green ${lv.g.toFixed(1)} → target ${target}`)
        if (Math.abs(lv.g - target) <= Math.max(1.5, target * 0.15)) break
        const ratio = Math.max(0.35, Math.min(2.5, target / Math.max(lv.g, 0.5)))
        const next = Math.max(r.min, Math.min(r.max, exp * ratio))
        if (Math.abs(next - exp) < (r.step || 1)) break  // at the camera's limit
        exp = next
        await apply({ exposureMode: 'manual', exposureTime: exp })
      }
      await pinOthers()
      setLocked(true)
      const lv = level.current
      setMsg(lv ? `locked at green ${lv.g.toFixed(1)}, red ${lv.r.toFixed(0)}${lv.r > 245 ? ' (red is clipping: lower the target)' : ''}` : 'locked')
    } catch (e) { setMsg(`auto-exposure failed: ${(e as Error).message}`) } finally { setBusy(false); refresh() }
  }
  return { caps, settings, locked, busy, msg, supported, can, light, lock, unlock, step, prep, torch }
}

// ---------------------------------------------------------------- what is the camera looking at?
type Scene = 'finger' | 'face' | 'skin' | 'none'  // skin: the camera held close to a forehead, the frame all skin
type Box = { x: number; y: number; w: number; h: number }  // fractions of the frame
const LONG = 128  // the frame is analysed with its long side this many pixels, keeping its shape
const FINGER_BOX: Box = { x: 0.3, y: 0.3, w: 0.4, h: 0.4 }
const SKIN_BOX: Box = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 }
/** A common rule of thumb for skin colour under ordinary light. */
const isSkin = (r: number, g: number, b: number) => r > 35 && r > g && g >= 0.9 * b && r - b > 0.12 * r  // a warm hue at any brightness
/** A fingertip on the lens is a diffuse, reddish frame with no detail. Otherwise look for a face: the
 *  largest patch of skin-coloured pixels; the forehead is the middle half of it, near its top. */
function readScene(d: Uint8ClampedArray, FW: number, FH: number): { scene: Scene; box: Box | null } {
  const N = FW * FH
  const lum = new Float32Array(N)
  let R = 0, G = 0, L = 0, grad = 0
  for (let i = 0; i < N; i++) {
    const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2]
    R += r; G += g
    const l = 0.3 * r + 0.59 * g + 0.11 * b
    lum[i] = l; L += l
    if (i % FW) grad += Math.abs(l - lum[i - 1])
    if (i >= FW) grad += Math.abs(l - lum[i - FW])
  }
  R /= N; G /= N; L /= N
  const detail = grad / (2 * N) / Math.max(L, 1)  // average step between neighbouring pixels, relative
  if (R > 15 && R > 1.8 * G && detail < 0.06) return { scene: 'finger', box: FINGER_BOX }
  // face: the largest 4-connected patch of skin
  const seen = new Uint8Array(N), stack: number[] = []
  let best = { n: 0, x0: 0, y0: 0, x1: 0, y1: 0 }
  for (let i = 0; i < N; i++) {
    if (seen[i] || !isSkin(d[i * 4], d[i * 4 + 1], d[i * 4 + 2])) continue
    const c = { n: 0, x0: FW, y0: FH, x1: 0, y1: 0 }
    seen[i] = 1; stack.push(i)
    while (stack.length) {
      const j = stack.pop()!, x = j % FW, y = (j / FW) | 0
      c.n++; c.x0 = Math.min(c.x0, x); c.x1 = Math.max(c.x1, x); c.y0 = Math.min(c.y0, y); c.y1 = Math.max(c.y1, y)
      for (const k of [x > 0 ? j - 1 : -1, x < FW - 1 ? j + 1 : -1, y > 0 ? j - FW : -1, y < FH - 1 ? j + FW : -1]) {
        if (k >= 0 && !seen[k] && isSkin(d[k * 4], d[k * 4 + 1], d[k * 4 + 2])) { seen[k] = 1; stack.push(k) }
      }
    }
    if (c.n > best.n) best = c
  }
  if (best.n > N * 0.55) return { scene: 'skin', box: SKIN_BOX }  // close up: most of the frame is skin
  const bw = best.x1 - best.x0 + 1
  const bh = Math.min(best.y1 - best.y0 + 1, 1.4 * bw)  // a neck or shoulders below the face don't count
  if (best.n < N * 0.03 || bw < 12 || bh < 12) return { scene: 'none', box: null }
  // the eye line: going down the middle of the face, the first row clearly darker than the brightest row
  // above it (eyebrows, then eyes); the forehead box sits just above it, so a bald head or a high
  // hairline doesn't pull it up onto the scalp or the background
  const xa = Math.floor(best.x0 + 0.2 * bw), xb = Math.ceil(best.x0 + 0.8 * bw)
  const prof = Array.from({ length: FH }, (_, y) => { let u = 0; for (let x = xa; x < xb; x++) u += lum[y * FW + x]; return u / Math.max(1, xb - xa) })
  const sp = prof.map((_, y) => (prof[Math.max(0, y - 1)] + prof[y] + prof[Math.min(FH - 1, y + 1)]) / 3)
  // the eye line: the deepest narrow dark band between 20 % and 70 % of the face's height, darker than the
  // skin both above AND below it (a gradual fade down a lit head isn't a band). Then the eyebrows: another
  // band up to a fifth of the face's width higher; if there is one, the box goes above that.
  const dip = (y: number) => Math.min(Math.max(...sp.slice(y - 4, y)), Math.max(...sp.slice(y + 1, y + 5))) - sp[y]
  let eye = -1, bestD = 0
  for (let y = Math.max(4, Math.floor(best.y0 + 0.2 * bh)); y < Math.min(best.y0 + 0.7 * bh, FH - 5); y++) { const d = dip(y); if (d > bestD) { bestD = d; eye = y } }
  if (eye < 0 || bestD < 3) eye = Math.round(best.y0 + 0.45 * bh)
  let brow = eye, browD = 0
  for (let y = Math.max(4, Math.floor(eye - 0.2 * bw)); y <= eye - 0.06 * bw; y++) { const d = dip(y); if (d > browD && d >= 0.4 * bestD) { browD = d; brow = y } }
  const fh = 0.18 * bw, cx = best.x0 + bw / 2
  const yb = brow - 0.07 * bw, y0b = Math.max(0, yb - fh)
  const box = { x: (cx - 0.22 * bw) / FW, y: y0b / FH, w: (0.44 * bw) / FW, h: Math.max(2, yb - y0b) / FH }
  // the forehead box must itself be mostly skin (not hair, not a hat)
  let sk = 0, tot = 0
  for (let y = Math.floor(box.y * FH); y < Math.ceil((box.y + box.h) * FH); y++) for (let x = Math.floor(box.x * FW); x < Math.ceil((box.x + box.w) * FW); x++) {
    const k = (y * FW + x) * 4; tot++; if (isSkin(d[k], d[k + 1], d[k + 2])) sk++
  }
  return sk >= 0.6 * tot ? { scene: 'face', box } : { scene: 'none', box: null }
}

// ---------------------------------------------------------------- a real face detector (MediaPipe BlazeFace)
/** Finds faces by their shape, not their colour, so it works across skin tones and isn't fooled by a beige
 *  wall or hair; it also gives the eye positions. Runs on the device; its model and runtime are served by
 *  this site (public/assets/mediapipe), so nothing is fetched from elsewhere. Loaded on first use. */
type Kp = { x: number; y: number }
type FaceDet = { detectForVideo: (v: HTMLVideoElement, t: number) => { detections: { categories: { score: number }[]; keypoints: Kp[] }[] } }
let detP: Promise<FaceDet | null> | null = null
function faceDetector(): Promise<FaceDet | null> {
  detP ??= import('@mediapipe/tasks-vision').then(async ({ FilesetResolver, FaceDetector }) => {
    const fs = await FilesetResolver.forVisionTasks('/assets/mediapipe/wasm')
    const make = (delegate: 'GPU' | 'CPU') => FaceDetector.createFromOptions(fs, {
      baseOptions: { modelAssetPath: '/assets/mediapipe/blaze_face_short_range.tflite', delegate },
      runningMode: 'VIDEO', minDetectionConfidence: 0.5,
    })
    try { return (await make('GPU')) as unknown as FaceDet } catch { return (await make('CPU')) as unknown as FaceDet }
  }).catch((e) => { console.warn('face detector unavailable', e); return null })
  return detP
}
/** The forehead from the two eyes (BlazeFace keypoints 0 and 1, as fractions of the frame): centred
 *  between them, its bottom edge 0.45 eye-spacings above the eye line (above the eyebrows), 1.1 spacings
 *  wide and 0.5 tall. */
function foreheadFromEyes(e1: Kp, e2: Kp, vw: number, vh: number): Box {
  const x1 = e1.x * vw, y1 = e1.y * vh, x2 = e2.x * vw, y2 = e2.y * vh
  const d = Math.hypot(x2 - x1, y2 - y1), cx = (x1 + x2) / 2, cy = (y1 + y2) / 2
  const w = 1.1 * d, h = 0.5 * d, bottom = cy - 0.45 * d
  const top = Math.max(0, bottom - h), left = Math.max(0, cx - w / 2)
  return { x: left / vw, y: top / vh, w: Math.min(w, vw - left) / vw, h: Math.max(2, bottom - top) / vh }
}

// ---------------------------------------------------------------- live camera: the measurement as it happens
/** A phone or tablet (touch first): its cameras face front and back; a laptop's camera just "is". */
const PHONE = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches
/** What went wrong opening the camera, and what to do about it. */
function cameraError(e: { name?: string; message?: string }): string {
  switch (e?.name) {
    case 'NotAllowedError': case 'SecurityError':
      return 'Camera access is blocked. Allow it for this site (the camera or lock icon next to the address), then press Start camera again.'
    case 'NotFoundError': case 'OverconstrainedError':
      return 'No camera found. Plug one in, or try another camera from the list, then press Start camera again.'
    case 'NotReadableError': case 'AbortError':
      return 'The camera is busy: close other apps or tabs using it, then press Start camera again.'
    default:
      return `The camera didn't start${e?.message ? ` (${e.message})` : ''}.`
  }
}
type LiveBeat = { bpm: number | null; last: number | null; n: number; cycles: number[][]; seq: number; quality: number; why: string }
const noBeat = (): LiveBeat => ({ bpm: null, last: null, n: 0, cycles: [], seq: 0, quality: 0, why: 'cover the lens with a fingertip' })
/** Everything logged while recording: every camera frame's box colour means and every beat found,
 *  on one clock (seconds since recording started). */
interface RecLog {
  t0: number
  frames: { t: number; cap?: number; r: number; g: number; b: number; seg: number; scene: Scene; box: Box }[]
  beats: { t: number; confident: boolean; scene: Scene }[]
  /** moment-by-moment changes: camera settings, what the camera sees, the pulse gate */
  events: { t: number; kind: string; detail: unknown }[]
  started: string
  camera: { label: string; settings: unknown; capabilities: unknown }
  video: { width: number; height: number; mime: string }
}
type Dl = { url: string; name: string }
interface Downloads { files: Dl[]; mb: number; secs: number; nFrames: number; nBeats: number }

/** session.json: what produced the recording, so the CSVs can be understood (and redone) later. */
function sessionJson(L: RecLog): string {
  const F = L.frames
  const dur = F.length > 1 ? F[F.length - 1].t - F[0].t : 0
  return JSON.stringify({
    app: 'Pulse (pulse.shabilabs.fyi)',
    started: L.started,
    clock: {
      t_s: 'seconds since recording started, on the browser performance clock; per frame, the time the browser handed the app that frame (requestVideoFrameCallback). Beat times and event times use the same clock',
      capture_t_s: 'when the camera captured the frame, same clock and origin, if the browser reports it (empty otherwise)',
      video: 'the video file starts when recording starts, so video time 0 is t_s of about 0, within a frame or two (not measured). The video is compressed (about 8 Mbit/s); the CSV comes from the uncompressed frames, so re-measuring the video gives slightly different numbers',
    },
    camera: L.camera,
    video: L.video,
    frames: { count: F.length, seconds: +dur.toFixed(3), mean_fps: dur ? +((F.length - 1) / dur).toFixed(3) : null },
    beats: { count: L.beats.length, confident: L.beats.filter((b) => b.confident).length },
    method: {
      sampling: `each frame scaled so its long side is ${LONG} px, then red, green, blue averaged over the box (ROI); the video file keeps full resolution`,
      roi: 'box_x, box_y, box_w, box_h in frames.csv: the box each frame was averaged over, as fractions of the frame (left/top origin), snapped to the analysis grid; in the camera\'s own orientation, the same as the video file (the front camera is only mirrored on screen). Fingertip: a fixed centre box; face: placed from the eyes, updated every 10 frames and moved smoothly',
      normalised: 'red_norm, green_norm, blue_norm: each colour / its centred 1 s moving average, minus 1, restarting at lighting steps (segment)',
      lighting_step: 'overall brightness changes by more than 3 % between frames: a new segment',
      pulse_column: 'pulse in frames.csv = -green_norm for every frame (more blood absorbs more light, so beats point up). The live display uses this on a fingertip, and POS (Wang et al. 2017) on a face, which can be rebuilt from the three normalised colours',
      beats: 'peaks of the display signal (lightly smoothed, ±1 frame on a fingertip, ±2 on a face) that are local maxima over ±2 frames, in the top 45 % of the last 5 s, at least 0.33 s apart (on a face, at least 0.6 of the current beat interval), counted 0.12 s after the peak, only while a fingertip or face is in view. Each beat time is the vertex of a parabola through the peak frame and its two neighbours (between frames)',
      frame_time: 't in frames.csv: when the camera captured the frame (requestVideoFrameCallback captureTime) where the browser provides it, otherwise when the page received it; cap repeats the capture time when known',
      gate: 'confident = the app was showing a rate. Fingertip: red under 250, beats still coming, 3+ intervals in the last 6 s each within 20 % of their median, and the 5 s window repeats one beat later (autocorrelation >= 0.5), for 1 s. Face: the rate from the window\'s repeats (autocorrelation >= 0.5) holds within 8 % for 1.5 s',
      camera_events: 'camera settings are read every 15 frames (about twice a second) and logged when they change, so a change is logged up to about 0.5 s late',
    },
    events: L.events,
  }, null, 1)
}

/** frames.csv: one row per camera frame. Raw means (0-255) and each colour divided by its own
 *  centred 1 s average, minus 1 (so 0.004 = 0.4 % brighter than the local trend); pulse = -green_norm
 *  (more blood absorbs more light, so beats point up). Averages restart at lighting steps (seg). */
function framesCsv(L: RecLog): string {
  const F = L.frames, out = ['t_s,capture_t_s,red,green,blue,red_norm,green_norm,blue_norm,pulse,segment,scene,box_x,box_y,box_w,box_h']
  // the window uses the times and colours exactly as written (4 decimals), so anyone can recompute
  // the normalised columns from this file and get the same numbers: |t_j - t_i| < 0.5 s, same segment
  const T = F.map((f) => +f.t.toFixed(4)), R = F.map((f) => +f.r.toFixed(4)), G = F.map((f) => +f.g.toFixed(4)), B = F.map((f) => +f.b.toFixed(4))
  for (let i = 0; i < F.length; i++) {
    let sr = 0, sg = 0, sb = 0, k = 0
    for (let j = i; j >= 0 && T[i] - T[j] < 0.5 && F[j].seg === F[i].seg; j--) { sr += R[j]; sg += G[j]; sb += B[j]; k++ }
    for (let j = i + 1; j < F.length && T[j] - T[i] < 0.5 && F[j].seg === F[i].seg; j++) { sr += R[j]; sg += G[j]; sb += B[j]; k++ }
    const f = F[i], rn = R[i] / (sr / k) - 1, gn = G[i] / (sg / k) - 1, bn = B[i] / (sb / k) - 1
    const n = (x: number) => (Number.isFinite(x) ? x.toFixed(6) : '')
    out.push([f.t.toFixed(4), f.cap != null ? f.cap.toFixed(4) : '', f.r.toFixed(4), f.g.toFixed(4), f.b.toFixed(4), n(rn), n(gn), n(bn), n(-gn), f.seg, f.scene,
      f.box.x.toFixed(4), f.box.y.toFixed(4), f.box.w.toFixed(4), f.box.h.toFixed(4)].join(','))
  }
  return out.join('\n') + '\n'
}

/** beats.csv: one row per beat the live detector confirmed. confident = 1 while the pulse gate was
 *  open (the app was showing a rate); 0 = a candidate found while it wasn't sure. ibi_s and bpm are
 *  left empty for the first beat and after a gap of more than 2 s (no beat found for a while). */
function beatsCsv(L: RecLog): string {
  const out = ['beat,t_s,ibi_s,bpm,confident,scene']
  L.beats.forEach((b, i) => {
    const d = i ? b.t - L.beats[i - 1].t : NaN
    const ibi = d > 0 && d <= 2 ? d : NaN
    out.push([i + 1, b.t.toFixed(4), Number.isFinite(ibi) ? ibi.toFixed(4) : '', Number.isFinite(ibi) && ibi > 0 ? (60 / ibi).toFixed(2) : '', b.confident ? 1 : 0, b.scene].join(','))
  })
  return out.join('\n') + '\n'
}

export function LiveWebcam({ canRecord = true, saveLocal = false, onScene }: { canRecord?: boolean; saveLocal?: boolean; onScene?: (s: string) => void } = {}) {
  const video = useRef<HTMLVideoElement>(null), bar = useRef<HTMLCanvasElement>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [lvl, setLvl] = useState<{ r: number; g: number; b: number } | null>(null)
  const [fps, setFps] = useState<number | null>(null)
  const [liveBpm, setLiveBpm] = useState<number | null>(null)
  const [target, setTarget] = useState(10)
  // which camera: 'environment' (back), 'user' (front) or a specific device id; remembered
  const [cams, setCams] = useState<MediaDeviceInfo[]>([])
  const [camSel, setCamSel] = useState<string>(() => { try { return localStorage.getItem('pw-cam') || 'environment' } catch { return 'environment' } })
  // the window: 'pulse' = detrended, flipped, rescaled; 'raw' = the green level exactly as the camera gives it
  const [view, setView] = useState<'pulse' | 'raw'>('pulse')
  const viewRef = useRef(view)
  viewRef.current = view
  const [how, setHow] = useState(false)  // draw the algorithm's workings on the trace (off by default)
  const howRef = useRef(how)
  howRef.current = how
  const level = useRef<{ r: number; g: number; b: number } | null>(null)
  const beat = useRef<LiveBeat>(noBeat())
  const resetReq = useRef(0)
  const [qual, setQual] = useState<number | null>(null)
  // Save clip: record what the camera sees and upload it to this computer, to replay and improve the method
  const [rec, setRec] = useState<MediaRecorder | null>(null)
  const [recSecs, setRecSecs] = useState(0)
  const [saveMsg, setSaveMsg] = useState('')
  // while recording: every frame's colour means and ROI, every beat, every change (read by the frame loop)
  const recLog = useRef<RecLog | null>(null)
  const [downloads, setDownloads] = useState<Downloads | null>(null)
  const clearDownloads = () => setDownloads((d) => { d?.files.forEach((f) => URL.revokeObjectURL(f.url)); return null })
  useEffect(() => () => clearDownloads(), [])
  useEffect(() => { if (!rec) return; const t0 = performance.now(); const h = setInterval(() => setRecSecs((performance.now() - t0) / 1000), 250); return () => clearInterval(h) }, [rec])
  const startRec = () => {
    if (!stream || typeof MediaRecorder === 'undefined') { setSaveMsg("this browser can't record"); return }
    const type = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t)) ?? ''
    const r = new MediaRecorder(stream, type ? { mimeType: type, videoBitsPerSecond: 8_000_000 } : undefined)
    const parts: Blob[] = []
    const tr: any = stream.getVideoTracks()[0], v = video.current
    const started = new Date()
    const log: RecLog = {
      t0: performance.now() / 1000, frames: [], beats: [], events: [], started: started.toISOString(),
      camera: { label: tr?.label ?? '', settings: tr?.getSettings?.() ?? {}, capabilities: tr?.getCapabilities?.() ?? {} },
      video: { width: v?.videoWidth ?? 0, height: v?.videoHeight ?? 0, mime: type || 'browser default' },
    }
    r.ondataavailable = (e) => { if (e.data.size) parts.push(e.data) }
    r.onstop = () => {
      const mime = r.mimeType || type || 'video/mp4'
      const stamp = started.toISOString().slice(0, 19).replace(/[:T]/g, '-')
      const f = new File(parts, `live-${scene}-${stamp}.${mime.includes('mp4') ? 'mp4' : 'webm'}`, { type: mime })
      // everything stays on this device: hand the files to the person to save
      log.video.mime = mime
      const base = `pulse-${stamp}`
      const mk = (data: BlobPart, name: string, t: string): Dl => ({ url: URL.createObjectURL(new Blob([data], { type: t })), name })
      const files = [
        { url: URL.createObjectURL(f), name: `${base}-video.${mime.includes('mp4') ? 'mp4' : 'webm'}` },
        mk(framesCsv(log), `${base}-frames.csv`, 'text/csv'),
        mk(beatsCsv(log), `${base}-beats.csv`, 'text/csv'),
        mk(sessionJson(log), `${base}-session.json`, 'application/json'),
      ]
      const F = log.frames
      clearDownloads()
      setDownloads({ files, mb: f.size / 1e6, secs: F.length > 1 ? F[F.length - 1].t - F[0].t : 0, nFrames: F.length, nBeats: log.beats.length })
      setSaveMsg('')
    }
    r.start(1000)
    recLog.current = log
    clearDownloads()
    setRec(r); setSaveMsg('')
  }
  const stopRec = () => { recLog.current = null; rec?.stop(); setRec(null) }
  const [scene, setScene] = useState<Scene>('none')
  const [stats, setStats] = useState(false)  // the camera readouts on the video
  useEffect(() => { onScene?.(scene) }, [scene])
  const [box, setBox] = useState<Box>(FINGER_BOX)
  const recRef = useRef<HTMLDivElement>(null)  // how clearly the pulse repeats, while one is shown
  const listCams = () => navigator.mediaDevices?.enumerateDevices?.().then((d) => setCams(d.filter((x) => x.kind === 'videoinput' && x.deviceId && !/\b(dual|triple)\b/i.test(x.label)))).catch(() => {})  // iPhone's combined-lens cameras switch lenses on their own: not for a fingertip
  useEffect(() => { listCams() }, [])
  const cam = useCamera(stream, level)
  // or a video file: played here, measured exactly like the camera, never sent anywhere
  const [file, setFile] = useState<{ url: string; name: string } | null>(null)
  const [ended, setEnded] = useState(false)
  const fileIn = useRef<HTMLInputElement>(null)
  const openFile = (f: File) => {
    stream?.getTracks().forEach((t) => t.stop()); setStream(null)
    if (file) URL.revokeObjectURL(file.url)
    beat.current = noBeat(); setLvl(null); setFps(null); setLiveBpm(null); setEnded(false); setErr(null)
    setFile({ url: URL.createObjectURL(f), name: f.name })
  }
  useEffect(() => {
    const v = video.current
    if (!file || !v) return
    v.srcObject = null; v.src = file.url; v.loop = false
    v.onended = () => setEnded(true)
    v.onerror = () => setErr("this browser can't play that video (iPhone .MOV files may need Safari, or export as MP4)")
    v.play().catch(() => {})
  }, [file])
  const start = (sel = camSel) => {
    setErr(null)
    if (file) { URL.revokeObjectURL(file.url); setFile(null); if (video.current) { video.current.removeAttribute('src'); video.current.load() } }
    if (!navigator.mediaDevices?.getUserMedia) {
      setErr(window.isSecureContext ? 'this browser has no camera access' : 'the camera only works over HTTPS (a secure https:// address)')
      return
    }
    // the back camera on a phone (where the light is), whatever camera there is on a laptop
    const which = sel === 'environment' || sel === 'user' ? { facingMode: { ideal: sel } } : { deviceId: { exact: sel } }
    navigator.mediaDevices.getUserMedia({ video: { ...which, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false })
      .then((st) => { setStream(st); listCams(); if (video.current) { video.current.srcObject = st; video.current.play().catch(() => {}) } })
      .catch((e) => setErr(cameraError(e)))
  }
  const pick = (v: string) => {
    setCamSel(v)
    try { localStorage.setItem('pw-cam', v) } catch { /* private mode */ }
    if (stream) { stream.getTracks().forEach((t) => t.stop()); beat.current = noBeat(); start(v) }  // phones can't open two cameras at once
  }
  const stop = () => {
    recLog.current = null; rec?.stop(); setRec(null); stream?.getTracks().forEach((t) => t.stop()); setStream(null)
    if (file) { URL.revokeObjectURL(file.url); setFile(null) }
    setLvl(null); setFps(null); setLiveBpm(null); setEnded(false); beat.current = noBeat()
  }
  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream])
  useEffect(() => { if (stream && video.current && video.current.srcObject !== stream) { video.current.srcObject = stream; video.current.play().catch(() => {}) } }, [stream])
  // live samples: mean red / green / blue of the centre box per frame; the trace shows the last 5 s,
  // detrended (minus a 1 s moving average), flipped so beats point up, normalised to the window
  useEffect(() => {
    if (!stream && !file) return
    const isFile = !!file  // a file: time is the video's own clock, not the wall clock
    const off = document.createElement('canvas'); off.width = LONG; off.height = 96
    let FW = LONG, FH = 96
    const og = off.getContext('2d', { willReadFrequently: true })!
    const core = new PulseCore(APP_OPTIONS)  // the live algorithm (src/pulseCore.ts): samples, beats, the gate, the rate
    const frames: number[] = []
    let n = 0, dead = false, resets = resetReq.current
    let lastT = -Infinity  // the previous frame's time: time never runs backwards
    let sc: Scene = 'none', cand: Scene = 'none', candN = 0, bx: Box = FINGER_BOX  // what we're looking at
    let det: FaceDet | null = null
    faceDetector().then((d) => { det = d })
    // sample once per real camera frame (requestVideoFrameCallback), not once per screen refresh:
    // the frame rate shown is the camera's, and no frame is counted twice
    const vfc = 'requestVideoFrameCallback' in HTMLVideoElement.prototype
    const schedule = () => {
      if (dead) return
      const v = video.current as any
      if (vfc && v) v.requestVideoFrameCallback((now: number, meta: any) => tick(now, meta?.mediaTime, meta?.captureTime))
      else requestAnimationFrame((now) => tick(now))
    }
    // captureTime: when the camera captured this frame (ms, same clock as `now`), where the browser says
    const tick = (now: number, mediaTime?: number, captureTime?: number) => {
      schedule()
      if (resetReq.current !== resets) {  // Reset (or a new scene): forget the beats, the learned shape and the trace
        resets = resetReq.current
        if (!isFile && recLog.current) recLog.current.events.push({ t: now / 1000 - recLog.current.t0, kind: 'reset', detail: { pulse_was_shown: core.pulseShown } })
        core.reset()
        beat.current = noBeat(); setLiveBpm(null)
      }
      const v = video.current, c = bar.current
      if (!v || v.readyState < 2) return
      // each frame's time: when the camera captured it, where the browser says (captureTime). The callback time
      // (`now`) adds a delay before the page gets the frame that differs every frame, by several ms. Fall back to
      // `now` if there is no capture time, or it runs backwards or is implausibly old.
      const capT = !isFile && typeof captureTime === 'number' && captureTime > 0 ? captureTime / 1000 : null
      const tn = isFile ? (mediaTime ?? v.currentTime) : capT != null && capT > lastT && now / 1000 - capT < 0.5 ? capT : now / 1000
      lastT = tn
      frames.push(tn)
      while (frames.length && frames[0] < tn - 1.5) frames.shift()
      const vw = v.videoWidth || 4, vh = v.videoHeight || 3
      const fw = vw >= vh ? LONG : Math.round((LONG * vw) / vh), fh = vw >= vh ? Math.round((LONG * vh) / vw) : LONG
      if (fw !== FW || fh !== FH) { FW = fw; FH = fh; off.width = FW; off.height = FH }
      og.drawImage(v, 0, 0, FW, FH)
      if (n % 10 === 0) {
        // what is the camera looking at? change only after two readings agree; a new scene starts over
        const rs = readScene(og.getImageData(0, 0, FW, FH).data, FW, FH)
        if (rs.scene !== 'finger' && det) {
          // the face detector overrides the colour guess: a face only if it sees one, the box from the eyes
          let f: { categories: { score: number }[]; keypoints: Kp[] } | undefined
          try { f = det.detectForVideo(v, now).detections.find((q) => (q.categories[0]?.score ?? 0) >= 0.6 && q.keypoints.length >= 2) } catch { f = undefined }
          if (f) { rs.scene = 'face'; rs.box = foreheadFromEyes(f.keypoints[0], f.keypoints[1], v.videoWidth, v.videoHeight) }
          else if (rs.scene === 'face') { rs.scene = 'none'; rs.box = null }
        }
        if (rs.scene === cand) candN++; else { cand = rs.scene; candN = 1 }
        if (candN >= 2 && cand !== sc) {
          if (!isFile && recLog.current) recLog.current.events.push({ t: tn - recLog.current.t0, kind: 'scene', detail: { from: sc, to: cand } })
          sc = cand; setScene(sc); resetReq.current++; if (sc === 'finger') bx = FINGER_BOX; if (sc === 'skin') bx = SKIN_BOX }
        if (sc === 'face' && rs.box) {
          const a = bx === FINGER_BOX || bx === SKIN_BOX ? 1 : 0.3  // follow the forehead smoothly: a jumping box is noise
          bx = { x: bx.x + a * (rs.box.x - bx.x), y: bx.y + a * (rs.box.y - bx.y), w: bx.w + a * (rs.box.w - bx.w), h: bx.h + a * (rs.box.h - bx.h) }
        }
        setBox(bx)
      }
      const bxp = [Math.floor(bx.x * FW), Math.floor(bx.y * FH), Math.max(2, Math.round(bx.w * FW)), Math.max(2, Math.round(bx.h * FH))] as const
      const d = og.getImageData(...bxp).data
      let r = 0, g = 0, bl = 0
      for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; bl += d[i + 2] }
      const px = d.length / 4
      level.current = { r: r / px, g: g / px, b: bl / px }
      // the frame into the live algorithm (src/pulseCore.ts), which returns everything it computed
      const wasShown = core.pulseShown
      const snap = core.push({ t: tn, r: r / px, g: g / px, b: bl / px, scene: sc })
      const segId = snap.samples.at(-1)!.seg
      const L = isFile ? null : recLog.current
      if (L) {
        const t = tn - L.t0
        if (snap.step) L.events.push({ t, kind: 'lighting_step', detail: { segment: segId } })
        // the box exactly as sampled: snapped to the analysis grid, as fractions of the frame
        const box = { x: bxp[0] / FW, y: bxp[1] / FH, w: bxp[2] / FW, h: bxp[3] / FH }
        const cap = typeof captureTime === 'number' && captureTime > 0 ? captureTime / 1000 - L.t0 : undefined
        L.frames.push({ t, cap, r: r / px, g: g / px, b: bl / px, seg: segId, scene: sc, box })
        // camera settings, twice a second: exposure, white balance, focus, the light, auto or locked
        if (L.frames.length % 15 === 1) {
          const st: any = stream?.getVideoTracks()[0]?.getSettings?.() ?? {}
          const keep = ['exposureMode', 'exposureTime', 'exposureCompensation', 'iso', 'whiteBalanceMode', 'colorTemperature', 'focusMode', 'focusDistance', 'torch', 'width', 'height', 'frameRate']
          const cur = Object.fromEntries(keep.filter((k) => st[k] !== undefined).map((k) => [k, st[k]]))
          const last = [...L.events].reverse().find((e) => e.kind === 'camera')
          if (!last || JSON.stringify(last.detail) !== JSON.stringify(cur)) L.events.push({ t, kind: 'camera', detail: cur })
        }
      }
      if (++n % 6 === 0) {
        setLvl(level.current)
        if (frames.length > 5) setFps((frames.length - 1) / (frames.at(-1)! - frames[0]))
      }
      if (!c) return
      const [cg, w, h] = fit(c)
      cg.clearRect(0, 0, w, h)
      const t1 = tn, t0 = t1 - WIN
      cg.strokeStyle = 'rgba(255,255,255,0.05)'; cg.lineWidth = 1
      for (let s = 0; s <= WIN; s++) { const x = (s / WIN) * w; cg.beginPath(); cg.moveTo(x, 0); cg.lineTo(x, h); cg.stroke() }
      if (!snap.ready) return
      const S = snap.samples, mG = snap.trendG, win = snap.win, mn = snap.low, mx = snap.high, thr = snap.trigger
      const minD = snap.minGap, peaks = snap.peaks, below = snap.below, beats = snap.beats, medIbi = snap.medIbi, shown = snap.shown
      // draw: the pulse view (detrended, flipped so beats point up) or the raw green level, unflipped,
      // where each beat is a small dip riding on the slow drift
      const raw = viewRef.current === 'raw'
      const pts = raw ? S.filter((q) => q.t >= t0).map((q) => ({ t: q.t, v: q.g })) : win
      const lo = raw ? Math.min(...pts.map((q) => q.v)) : mn, hi = raw ? Math.max(...pts.map((q) => q.v)) : mx, span = hi - lo || 1
      const X = (t: number) => ((t - t0) / WIN) * w, Y = (v: number) => h - 8 - ((v - lo) / span) * (h - 48)  // the top 40 px stay clear for the title and the beat marks
      const col = CH.green
      const showHow = howRef.current
      // a small label on a dark backing, so it stays readable over the trace
      const tag = (text: string, x: number, y: number, color: string, align: CanvasTextAlign = 'left') => {
        cg.font = '10px ' + css('--mono'); const tw = cg.measureText(text).width, x0 = align === 'right' ? x - tw : x
        cg.fillStyle = 'rgba(10,12,16,0.8)'; cg.fillRect(x0 - 3, y - 10, tw + 6, 13)
        cg.fillStyle = color; cg.textAlign = 'left'; cg.fillText(text, x0, y)
      }
      if (showHow) {
        cg.font = '10px ' + css('--mono')
        // the last 0.12 s: a peak here may still grow, so it waits
        cg.fillStyle = 'rgba(199,146,234,0.10)'; cg.fillRect(X(tn - 0.12), 40, w - X(tn - 0.12), h - 40)
        // after each beat: no new beat for minD (0.33 s = 180 bpm)
        cg.fillStyle = 'rgba(255,107,107,0.06)'
        for (const b of beats) if (b > t0 - minD) cg.fillRect(X(b), 40, X(b + minD) - X(b), h - 40)
        if (raw) {
          // the 1 s moving average: the slow drift that is taken away to leave the pulse
          cg.strokeStyle = 'rgba(122,162,255,0.9)'; cg.lineWidth = 1.5; cg.setLineDash([]); cg.beginPath()
          let started = false, prevSeg = -1
          S.forEach((q, i) => {
            if (q.t < t0) return
            const y = Y(mG[i])
            if (!started || q.seg !== prevSeg) cg.moveTo(X(q.t), y); else cg.lineTo(X(q.t), y)
            started = true; prevSeg = q.seg
          })
          cg.stroke()
          if (sc === 'finger') {
            // the trigger in the camera's own units: the pulse is (average - green), so a dip only counts
            // if the green goes below (average - trigger)
            cg.strokeStyle = 'rgba(199,146,234,0.85)'; cg.lineWidth = 1; cg.setLineDash([5, 4]); cg.beginPath()
            let st2 = false, pseg = -1
            S.forEach((q, i) => {
              if (q.t < t0) return
              const y = Y(mG[i] - thr)
              if (!st2 || q.seg !== pseg) cg.moveTo(X(q.t), y); else cg.lineTo(X(q.t), y)
              st2 = true; pseg = q.seg
            })
            cg.stroke(); cg.setLineDash([])
          }
        } else {
          // the window's lowest and highest point: the trigger sits 55 % of the way up
          cg.strokeStyle = 'rgba(255,255,255,0.18)'; cg.lineWidth = 1; cg.setLineDash([2, 4])
          for (const yv of [mn, mx]) { cg.beginPath(); cg.moveTo(0, Y(yv)); cg.lineTo(w, Y(yv)); cg.stroke() }
          // the trigger: a peak must reach 55 % of the way from the window's lowest to highest point
          cg.strokeStyle = 'rgba(199,146,234,0.85)'; cg.setLineDash([5, 4])
          cg.beginPath(); cg.moveTo(0, Y(thr)); cg.lineTo(w, Y(thr)); cg.stroke(); cg.setLineDash([])
        }
        // lighting steps: the averages restart here
        cg.strokeStyle = 'rgba(255,107,107,0.6)'; cg.setLineDash([3, 3])
        S.forEach((q, i) => { if (i && q.t >= t0 && q.seg !== S[i - 1].seg) { cg.beginPath(); cg.moveTo(X(q.t), 40); cg.lineTo(X(q.t), h); cg.stroke() } })
        cg.setLineDash([])
      }
      cg.shadowColor = col.color; cg.shadowBlur = raw ? 4 : 8; cg.strokeStyle = col.color; cg.lineWidth = raw ? 1.5 : 2; cg.beginPath()
      pts.forEach((q, i) => { if (i) cg.lineTo(X(q.t), Y(q.v)); else cg.moveTo(X(q.t), Y(q.v)) })
      cg.stroke(); cg.shadowBlur = 0
      const last = pts.at(-1)
      if (last) { cg.fillStyle = '#fff'; cg.beginPath(); cg.arc(X(last.t), Y(last.v), 3, 0, 7); cg.fill() }
      // beats are yellow only while we're confident there's a pulse; otherwise hollow grey candidates
      for (const pk of peaks) {
        const st = pk.status
        cg.fillStyle = !showHow ? (shown ? '#ffd25e' : 'rgba(255,255,255,0.28)')
          : st === 'wait' ? 'rgba(199,146,234,0.95)' : st === 'close' ? 'rgba(255,107,107,0.95)' : shown ? '#ffd25e' : 'rgba(255,210,94,0.45)'
        let v = pk.v
        if (raw) { let bd = 1e9; for (const q of pts) { const dd = Math.abs(q.t - pk.t); if (dd < bd) { bd = dd; v = q.v } } }
        const x = X(pk.t), y = Y(v)
        if (raw) { cg.beginPath(); cg.moveTo(x, y + 5); cg.lineTo(x - 4, y + 12); cg.lineTo(x + 4, y + 12); cg.fill() }  // under the dip
        else { cg.beginPath(); cg.moveTo(x, y - 5); cg.lineTo(x - 4, y - 12); cg.lineTo(x + 4, y - 12); cg.fill() }
      }
      if (showHow) {
        if (!raw) {
          cg.fillStyle = 'rgba(160,168,190,0.7)'
          for (const q of below) { cg.beginPath(); cg.arc(X(q.t), Y(q.v), 2.5, 0, 7); cg.fill() }
        }
        // the time between beats, which the gate checks: each within 20 % of their median
        const bw = beats.filter((b) => b >= t0)
        for (let i = 1; i < bw.length; i++) {
          const T = bw[i] - bw[i - 1], ok = !medIbi || Math.abs(T - medIbi) < 0.2 * medIbi
          tag(`${Math.round(T * 1000)} ms`, (X(bw[i]) + X(bw[i - 1])) / 2 - 18, h - 5, ok ? 'rgba(255,210,94,0.9)' : 'rgba(255,107,107,1)')
        }
      }
      if (raw) {
        cg.fillStyle = 'rgba(255,255,255,0.55)'; cg.font = '10px ' + css('--mono'); cg.textAlign = 'right'
        cg.fillText(hi.toFixed(2), w - 6, 44)  // below the bpm readout
        cg.fillText(lo.toFixed(2), w - 6, h - 10)
        cg.fillText(`range ${(hi - lo).toFixed(2)} (${((100 * (hi - lo)) / Math.max(hi, 0.01)).toFixed(1)} %)`, w - 6, h / 2 + 10)
        cg.textAlign = 'start'
      }
      // log each new beat once: after a reset or a lost pulse the live list starts over and finds
      // peaks still on screen again, which are already in the log
      const RL = isFile ? null : recLog.current
      for (const bt of snap.newBeats) if (RL && bt >= RL.t0 && (!RL.beats.length || bt - RL.t0 > RL.beats[RL.beats.length - 1].t + 0.2)) RL.beats.push({ t: bt - RL.t0, confident: wasShown, scene: sc })
      if ((snap.found || snap.lost) && !isFile && recLog.current) recLog.current.events.push({ t: tn - recLog.current.t0, kind: snap.shown ? 'pulse_found' : 'pulse_lost', detail: { scene: sc } })
      beat.current = { bpm: snap.bpm, last: snap.beats.at(-1) ?? null, n: snap.beats.length, cycles: snap.cycles, seq: snap.cycleSeq, quality: snap.ac, why: snap.why }
      if (n % 6 === 0) { setLiveBpm(snap.bpm); setQual(snap.shown ? snap.ac : null) }
    }
    schedule()
    return () => { dead = true }
  }, [stream, file])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((document.activeElement as HTMLElement)?.tagName === 'INPUT') return
      const k = e.key.toLowerCase()
      if (k === 'k') cam.lock(); else if (k === 'u') cam.unlock(); else if (k === '[') cam.step(-1); else if (k === ']') cam.step(1)
      else if (k === 'p') cam.prep(target)
      else if (k === 'r') resetReq.current++
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })
  // the front camera shows mirrored, like a selfie, so it's easy to line your face up
  const tr: any = stream?.getVideoTracks()[0]
  const mirror = !file && (tr?.getSettings?.().facingMode === 'user' || camSel === 'user' || /front|facetime/i.test(tr?.label ?? ''))
  const boxStyle = (() => {
    const v = video.current, el = recRef.current
    if (!v || !el || !v.videoWidth) return undefined
    const cw = el.clientWidth, ch = el.clientHeight, k = Math.min(cw / v.videoWidth, ch / v.videoHeight)
    const dw = v.videoWidth * k, dh = v.videoHeight * k, ox = (cw - dw) / 2, oy = (ch - dh) / 2
    return { left: ox + (mirror ? 1 - box.x - box.w : box.x) * dw, top: oy + box.y * dh, width: box.w * dw, height: box.h * dh }
  })()
  // the saved recording: stays on screen after the camera stops, until saved or discarded
  const dlPanel = downloads && (
    <div className="dlbar">
              <div className="dlhead">
                <b>Recording ready</b>
                <span className="hint">{downloads.secs.toFixed(0)} s · {downloads.nFrames} frames · {downloads.nBeats} beats · on this device only</span>
                <button className="btn ghost" onClick={clearDownloads} title="discard these files">✕</button>
              </div>
              <div className="dlfiles">
                {downloads.files.map((f, i) => <a key={f.name} className="btn" href={f.url} download={f.name}
                  title={['the video, as the camera recorded it', 'every frame: time, red / green / blue in the box (raw and normalised), pulse, the box itself', 'every beat: time, interval, bpm, and whether the app was confident', 'camera, settings, method and a log of every change during the recording'][i]}>
                  ⤓ {['Video', 'Frames CSV', 'Beats CSV', 'Session JSON'][i]}{i === 0 ? <small> {downloads.mb.toFixed(1)} MB</small> : null}</a>)}
              </div>
            </div>
  )
  const s = cam.settings
  const running = !!stream || !!file
  const hint = !running ? '' : ended ? 'video finished: the last readings stay on screen' : lvl === null ? (file ? 'starting the video…' : 'starting the camera…')
    : scene === 'none' ? 'show a fingertip over the lens, or your face'
    : scene === 'face' ? (liveBpm ? 'face: keep still' : 'face: the box is on the forehead, keep still')
    : scene === 'skin' ? (liveBpm ? 'close-up: keep still' : 'close-up of skin: hold the camera steady')
    : lvl.r < 40 ? "fingertip: too dark, shine a light through it (the phone's light or a lamp)"
    : !cam.locked && cam.can.exposureTime ? 'fingertip: press Prep for finger' : liveBpm ? 'fingertip: hold still' : 'fingertip: press lightly and hold still…'
  return (
    <div className="card live">
      <div className="ch">Live<span className="hint" style={{ fontWeight: 400 }}>{hint}</span>
        <span className="spacer" /><select className="campick" value={camSel} onChange={(e) => pick(e.target.value)} title="which camera">
          <option value="environment">{PHONE ? 'Back camera' : 'Default camera'}</option>
          {PHONE && <option value="user">Front camera</option>}
          {cams.map((c, i) => <option key={c.deviceId} value={c.deviceId}>{c.label || `Camera ${i + 1}`}</option>)}
        </select>{running && <button className="btn ghost" onClick={stop}>{file ? 'Close video' : 'Stop camera'}</button>}</div>
      <input ref={fileIn} type="file" accept="video/*,.mov,.mp4,.m4v,.webm" style={{ display: 'none' }} onChange={(e) => { const f = e.target.files?.[0]; if (f) openFile(f); e.target.value = '' }} />
      {file && <div className="hint fileline">▶ {file.name}{ended ? ' · finished' : ''} · measured on this device, not uploaded <button className="btn ghost" onClick={() => { if (video.current) { setEnded(false); video.current.currentTime = 0; video.current.play().catch(() => {}) } }}>↺ Play again</button></div>}
      {!running ? (
        <div className="startcam" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && f.type.startsWith('video')) openFile(f) }}>
          <div className="startleft">
            <button className="startbtn" onClick={() => start()} aria-label="Start camera"><i /><b>Start</b></button>
            <button className="linkbtn" onClick={() => fileIn.current?.click()}>or measure a video</button>
            <span className="hint">Nothing leaves your device.</span>
          </div>
          <Modes />
          {err && <div className="notes bad">{err}</div>}
          {dlPanel}
        </div>
      ) : (
        <>
          <div className="livestack">
            <LiveCycle beat={beat} />
            <div className="recview" ref={recRef}>
              <video ref={video} muted playsInline style={mirror ? { transform: 'scaleX(-1)' } : undefined} />
              {scene !== 'none' && <span className={`cropbox ${scene}`} style={boxStyle} />}
              {/* left: what it sees, the camera state, frame rate and the colour levels in the box */}
              <div className="vidstats">
                <span className={`vs-scene ${scene}`}>{scene === 'finger' ? '☝ finger' : scene === 'face' ? '☺ face' : scene === 'skin' ? '◎ close-up' : '· nothing'}</span>
                {<button className="vs-more" onClick={() => setStats(!stats)} title="camera details: exposure, frame rate, colour levels in the box">{stats ? '× details' : 'ⓘ details'}</button>}
                {(stats || (fps != null && fps < 20)) && <>
                <span>{cam.locked ? '🔒 locked' : 'auto'}{s.exposureTime ? ` · ${Math.round(s.exposureTime)}` : ''}</span>
                <span className={fps && fps < 20 ? 'warn' : ''}>{fps ? fps.toFixed(1) : '--'} <small>fps</small></span>
                {lvl && <span className="vs-rgb" title="mean pixel value of each colour inside the box (0-255)">
                  <b className="r">{lvl.r.toFixed(0)}</b><b className="g">{lvl.g.toFixed(1)}</b><b className="b">{lvl.b.toFixed(0)}</b>
                </span>}
                </>}
              </div>
              {/* the phone's light: what a fingertip needs, so in plain view */}
              {cam.can.torch && <button className={`lightpill ${cam.light ? 'on' : ''}`} onClick={() => cam.torch(!cam.light)} title="the phone's light">💡 {cam.light ? 'Light on' : 'Light off'}</button>}
              {/* right: record */}
              {canRecord && !file && <div className="vidrec">
                <button className={`recbtn ${rec ? 'on' : ''}`} onClick={rec ? stopRec : startRec} title={rec ? 'stop and save' : saveLocal ? 'record: the video plus every frame and beat, saved on this device, never uploaded' : 'record what the camera sees and save it on this computer'}><i /></button>
                <span>{rec ? `${recSecs.toFixed(0)} s` : 'rec'}</span>
              </div>}
            </div>
            {saveMsg && <div className="hint savemsg">{saveMsg}</div>}
            {dlPanel}
            <div className="bbtrace">
              <canvas ref={bar} />
              <div className="bbtitle">
                <span className="seg small">
                  <button className={view === 'pulse' ? 'on' : ''} onClick={() => setView('pulse')} title="detrended (minus a 1 s average), flipped so beats point up, min-max scaled to the window">pulse</button>
                  <button className={view === 'raw' ? 'on' : ''} onClick={() => setView('raw')} title="the mean green level in the centre box, exactly as the camera gives it">raw green</button>
                  <button className={how ? 'on' : ''} onClick={() => setHow(!how)} title="draw how beats are found: the trigger (55 % of the last 5 s, and as a curve on the raw green), the 1 s average, the window's low and high, bumps under the trigger, peaks still settling (last 0.12 s), too close to the last beat (red), beats with the ms between them (red if irregular), lighting steps (dashed red)">workings</button>
                </span>
                <span>{view === 'raw' || scene === 'finger' ? 'green' : 'POS'} · last {WIN} s · min-max</span>
                <span className="livebpm" title="how clearly the pulse repeats from one beat to the next (autocorrelation at one beat: 1 = identical)">{qual != null ? <>steady <b>{qual.toFixed(2)}</b></> : <small>no steady pulse yet</small>}</span>
              </div>
            </div>
            {how && <div className="hint workings-key" style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', padding: '4px 10px 8px', fontSize: 12 }}>
              {view === 'raw' ? <>
                <span><b style={{ color: 'rgb(122,162,255)' }}>━</b> 1 s average: the slow drift that is taken away</span>
                {scene === 'finger' && <span><b style={{ color: 'rgb(199,146,234)' }}>╍</b> trigger: a beat is a dip below this line</span>}
              </> : <>
                <span><b style={{ color: 'rgb(199,146,234)' }}>╍</b> trigger: 55 % of the way from the low to the high of the last 5 s (dotted)</span>
                <span><b style={{ color: 'rgb(160,168,190)' }}>•</b> bump under the trigger: ignored</span>
              </>}
              <span><b style={{ color: '#ffd25e' }}>▼</b> beat, with the ms to the last one (red: off by more than 20 %)</span>
              <span><b style={{ color: 'rgb(199,146,234)' }}>▼</b> settling: under 0.12 s old, may still grow</span>
              <span><b style={{ color: 'rgb(255,107,107)' }}>▼</b> too close: under 0.33 s after a beat (shaded)</span>
              <span><b style={{ color: 'rgb(255,107,107)' }}>┆</b> lighting step: the averages restart</span>
            </div>}
          </div>
          {err && <div className="notes bad" style={{ margin: 8 }}>{err}</div>}
          {/* camera controls: only for a fingertip, and only on a camera the browser can actually set */}
          {scene === 'finger' && (cam.can.exposure || cam.can.exposureTime) && <div className="bottombar ctlonly">
            <div className="bbctl">
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <span className="hint">green target</span>
                <input type="number" min={2} max={60} step={1} value={target} onChange={(e) => setTarget(+e.target.value)} style={{ width: 56 }} />
                <button className="btn primary" disabled={cam.busy} onClick={() => cam.prep(target)} title="step the exposure until green ≈ target, then lock exposure, white balance and focus (p)">{cam.busy ? 'adjusting…' : '☝ Prep for finger'}</button>
              </div>
              <div className="row" style={{ flexWrap: 'wrap' }}>
                <button className="btn" onClick={() => resetReq.current++} title="start over: forget the beats so far, the pulse shape goes back to the textbook one (r)">↺ Reset <kbd>r</kbd></button>
                <button className="btn" onClick={cam.lock}>Lock <kbd>k</kbd></button>
                <button className="btn" onClick={cam.unlock} disabled={!cam.locked}>Auto <kbd>u</kbd></button>
                <button className="btn" onClick={() => cam.step(-1)} disabled={!cam.locked || !cam.can.exposureTime}><kbd>[</kbd></button>
                <button className="btn" onClick={() => cam.step(1)} disabled={!cam.locked || !cam.can.exposureTime}><kbd>]</kbd></button>
              </div>
              {cam.msg && <div className="hint">{cam.msg}</div>}
            </div>
          </div>}
        </>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- one heartbeat, animated
/** A textbook fingertip pulse, not a measured one: a steep rise to the systolic peak (at PRE of the
 *  cycle), a slower fall, the dicrotic notch and a small diastolic wave. Only its pace comes from the
 *  signal. */
function idealBeat(n = 160): number[] {
  const g = (p: number, c: number, w: number) => Math.exp(-(((p - c) / w) ** 2))
  const y = Array.from({ length: n }, (_, j) => {
    const p = j / (n - 1)
    return (p < PRE ? g(p, PRE, 0.075) : g(p, PRE, 0.15)) + 0.38 * g(p, PRE + 0.3, 0.075)
  })
  const mn = Math.min(...y), mx = Math.max(...y)
  return y.map((v) => (v - mn) / (mx - mn))
}
const IDEAL = idealBeat()

/** Where the animation is: the phase of the cycle (0..1), this moment's bpm (null: no pulse yet) and
 *  the long-run average for the dial's tick. */
type Clock = (dt: number, now: number) => { phase: number; bpm: number | null; avg: number | null; shape?: number[]; ghosts?: number[][]; note?: string }

function Cycle({ clock, caption, label }: { clock: React.MutableRefObject<Clock>; caption: React.ReactNode; label: string }) {
  const cv = useRef<HTMLCanvasElement>(null)
  const heart = useRef<HTMLDivElement>(null), meter = useRef<HTMLCanvasElement>(null), bpmText = useRef<HTMLDivElement>(null), msText = useRef<HTMLSpanElement>(null)
  const col = CH.green
  useEffect(() => {
    let raf = 0, last = 0, needle = 40
    const N = IDEAL.length
    const draw = (now: number) => {
      raf = requestAnimationFrame(draw)
      const c = cv.current
      if (!c) return
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0
      last = now
      const { phase, bpm, avg, shape, ghosts, note } = clock.current(dt, now / 1000)
      const tpl = shape ?? IDEAL
      needle += ((bpm ?? 40) - needle) * Math.min(1, dt * 3)  // the needle eases to the rolling average
      drawMeter(meter.current, needle, avg ?? 0, col)
      if (bpmText.current) bpmText.current.textContent = bpm ? String(Math.round(bpm)) : '--'
      if (msText.current) msText.current.textContent = bpm ? `one beat = ${Math.round(60000 / bpm)} ms` : ''
      const [g, w, h] = fit(c)
      g.clearRect(0, 0, w, h)
      const pad = 18, X = (p: number) => pad + p * (w - 2 * pad), Y = (y: number) => h - 22 - y * (h - 48)
      // backdrop: soft vignette and a faint ECG-paper grid
      const bg = g.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w / 1.2)
      bg.addColorStop(0, 'rgba(255,255,255,0.035)'); bg.addColorStop(1, 'rgba(0,0,0,0)')
      g.fillStyle = bg; g.fillRect(0, 0, w, h)
      g.strokeStyle = 'rgba(255,255,255,0.045)'; g.lineWidth = 1
      for (let i = 0; i <= 20; i++) { const x = pad + (i / 20) * (w - 2 * pad); g.beginPath(); g.moveTo(x, 8); g.lineTo(x, h - 16); g.stroke() }
      for (let i = 0; i <= 6; i++) { const y = 8 + (i / 6) * (h - 24); g.beginPath(); g.moveTo(pad, y); g.lineTo(w - pad, y); g.stroke() }
      // phosphor: the last few real beats, fading with age; the newest one brightest
      const gs = ghosts ?? []
      gs.forEach((gy, gi) => {
        const age = gs.length - 1 - gi
        g.strokeStyle = (age === 0 ? 'rgba(255,255,255,' : col.glow) + (age === 0 ? 0.35 : 0.22 * Math.pow(0.72, age)).toFixed(3) + ')'
        g.lineWidth = age === 0 ? 1.4 : 1; g.shadowColor = col.color; g.shadowBlur = age === 0 ? 6 : 0
        g.beginPath(); gy.forEach((y, j) => { const x = X(j / (gy.length - 1)); if (j) g.lineTo(x, Y(y)); else g.moveTo(x, Y(y)) }); g.stroke()
      })
      g.shadowBlur = 0
      // the whole cycle, dim
      g.strokeStyle = col.glow + (bpm ? '0.18)' : '0.1)'); g.lineWidth = 2; g.beginPath()
      tpl.forEach((y, j) => { const x = X(j / (N - 1)); if (j) g.lineTo(x, Y(y)); else g.moveTo(x, Y(y)) })
      g.stroke()
      if (!bpm) {  // no pulse we trust: say so, and don't animate anything over the shape
        if (heart.current) heart.current.style.transform = 'scale(1)'
        if (note) { g.fillStyle = 'rgba(255,255,255,0.6)'; g.font = '13px sans-serif'; g.textAlign = 'center'; g.fillText(note, w / 2, h / 2 + 4); g.textAlign = 'start' }
        return
      }
      // the comet: the last 40 % of the cycle drawn bright, fading towards its tail
      const head = Math.min(N - 1, Math.floor(phase * (N - 1))), len = Math.floor(N * 0.4)
      for (let s = len; s > 0; s--) {
        const j0 = head - s, j1 = j0 + 1
        if (j0 < 0) continue
        const a = 1 - s / len
        g.strokeStyle = col.glow + (0.15 + 0.85 * a).toFixed(3) + ')'
        g.lineWidth = 1.5 + 3 * a; g.shadowColor = col.color; g.shadowBlur = 18 * a
        g.beginPath(); g.moveTo(X(j0 / (N - 1)), Y(tpl[j0])); g.lineTo(X(j1 / (N - 1)), Y(tpl[j1])); g.stroke()
      }
      g.shadowBlur = 0
      const hx = X(head / (N - 1)), hy = Y(tpl[head])
      const glow = g.createRadialGradient(hx, hy, 0, hx, hy, 16)
      glow.addColorStop(0, 'rgba(255,255,255,0.95)'); glow.addColorStop(0.3, col.glow + '0.8)'); glow.addColorStop(1, col.glow + '0)')
      g.fillStyle = glow; g.beginPath(); g.arc(hx, hy, 16, 0, 7); g.fill()
      // at the systolic peak: an expanding ring, and the heart thumps
      const since = (phase - PRE + 1) % 1
      if (since < 0.3) {
        const a = 1 - since / 0.3, px = X(PRE), py = Y(tpl[Math.round(PRE * (N - 1))])
        g.strokeStyle = col.glow + (a * 0.9).toFixed(3) + ')'; g.lineWidth = 2
        g.beginPath(); g.arc(px, py, 8 + 46 * (1 - a), 0, 7); g.stroke()
      }
      if (heart.current) heart.current.style.transform = `scale(${1 + 0.28 * Math.max(0, 1 - since / 0.18)})`
      g.fillStyle = 'rgba(255,255,255,0.45)'; g.font = '10px ' + css('--mono')
      g.fillText('systolic peak', X(PRE) - 32, 14)
      if (!gs.length) g.fillText('dicrotic notch', X(PRE + 0.19) - 10, Y(tpl[Math.round((PRE + 0.19) * (N - 1))]) + 18)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="cycle">
      <div className="cyclecanvas"><canvas ref={cv} /><span ref={msText} className="cyclems" /></div>
      <div className="cycleside">
        <div className="meterwrap">
          <canvas ref={meter} className="bpmmeter" />
          <div className="meterread"><div ref={heart} className="cycleheart" style={{ color: col.color }}>♥</div><div ref={bpmText} className="meternum" style={{ color: col.color }}>--</div><span>{label}</span></div>
        </div>
        <div className="hint" style={{ textAlign: 'center' }}>{caption}</div>
      </div>
    </div>
  )
}

/** Live: the cycle runs at the live rolling bpm, and each detected beat nudges it so its peak lines up. */
function LiveCycle({ beat }: { beat: React.MutableRefObject<LiveBeat> }) {
  const st = useRef({ phase: 0, shape: IDEAL.slice(), seq: 0 })
  const clock = useRef<Clock>((dt, now) => {
    const b = beat.current, z = st.current
    if (b.seq < z.seq) { z.seq = b.seq; z.shape = IDEAL.slice() }   // a new camera: start from the textbook again
    if (b.seq > z.seq && b.cycles.length) { const c = b.cycles.at(-1)!; z.shape = z.shape.map((v, i) => v + MORPH * (c[i] - v)); z.seq = b.seq }
    if (!b.bpm) return { phase: st.current.phase, bpm: null, avg: null, shape: z.shape, ghosts: [], note: b.why || 'looking for a steady pulse…' }
    const T = 60 / b.bpm
    let ph = st.current.phase + dt / T
    if (b.last != null && now - b.last < 3) {
      const want = PRE + (now - b.last) / T
      const d = ((((want - ph) % 1) + 1.5) % 1) - 0.5   // shortest way round the cycle
      ph += d * Math.min(1, dt * 4)
    }
    st.current.phase = ((ph % 1) + 1) % 1
    return { phase: st.current.phase, bpm: b.bpm, avg: b.bpm, shape: z.shape, ghosts: b.cycles }
  })
  return <Cycle clock={clock} label="bpm · last 5 s" caption={<>starts as a textbook pulse; each beat<br />pulls it 1/10 toward your real shape<br />(faint traces: your last beats)</>} />
}

/** A measured video: the cycle replays each real beat-to-beat interval in order. */

function drawMeter(c: HTMLCanvasElement | null, bpm: number, avg: number, col: { color: string; glow: string }) {
  if (!c) return
  const [g, w, h] = fit(c)
  g.clearRect(0, 0, w, h)
  const cx = w / 2, cy = h - 10, R = Math.min(w / 2 - 8, h - 18)
  if (R < 10) return  // hidden (phones) or too small to draw
  const A = (b: number) => Math.PI + (Math.max(40, Math.min(180, b)) - 40) / 140 * Math.PI
  const zones: [number, number, string][] = [[40, 60, 'rgba(124,140,248,0.55)'], [60, 100, col.glow + '0.55)'], [100, 140, 'rgba(232,176,79,0.55)'], [140, 180, 'rgba(239,107,115,0.55)']]
  g.lineWidth = 8; g.lineCap = 'butt'
  for (const [a, b, cc] of zones) { g.strokeStyle = cc; g.beginPath(); g.arc(cx, cy, R, A(a) + 0.01, A(b) - 0.01); g.stroke() }
  g.fillStyle = 'rgba(255,255,255,0.45)'; g.font = '9px sans-serif'; g.textAlign = 'center'
  for (const b of [40, 60, 100, 140, 180]) { const a = A(b); g.fillText(String(b), cx + Math.cos(a) * (R - 16), cy + Math.sin(a) * (R - 16) + 3) }
  const aa = A(avg); g.strokeStyle = 'rgba(255,255,255,0.7)'; g.lineWidth = 2
  g.beginPath(); g.moveTo(cx + Math.cos(aa) * (R - 6), cy + Math.sin(aa) * (R - 6)); g.lineTo(cx + Math.cos(aa) * (R + 6), cy + Math.sin(aa) * (R + 6)); g.stroke()
  const an = A(bpm)
  g.shadowColor = col.color; g.shadowBlur = 12; g.strokeStyle = '#fff'; g.lineWidth = 2.5; g.lineCap = 'round'
  g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(an) * (R - 4), cy + Math.sin(an) * (R - 4)); g.stroke()
  g.shadowBlur = 0; g.fillStyle = col.color; g.beginPath(); g.arc(cx, cy, 4, 0, 7); g.fill()
  g.textAlign = 'start'
}
