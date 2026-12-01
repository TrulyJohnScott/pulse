// pulseCore: the Pulse live algorithm, one camera frame at a time, with no UI.
//
// The app (components/LiveWebcam.tsx) and the PPG Playground both run this file, so what the
// playground shows is exactly what the app does. Feed it one frame at a time (time in seconds, the mean
// red, green and blue of the analysis box, and what the camera is looking at); each call returns a
// snapshot of everything the algorithm computed for that frame.
//
//   1  lighting steps: overall brightness jumps by more than 3 % from one frame to the next -> a new segment;
//      the averages below never cross a segment boundary
//   2  trend: centred 1 s moving average of each colour (the slow drift: lighting, auto-exposure, pressure)
//   3  pulse: fingertip = trend(green) - green (flipped so more blood = up); face = POS (Wang et al. 2017)
//   4  smoothing: +-1 frame (fingertip) or +-2 (face)
//   5  the last 5 s: trigger = low + 55 % of (high - low)
//   6  peaks: highest within +-2 frames, above the trigger, at least minD apart (0.33 s; on a face also
//      0.6 of the beat interval); each timed between frames with a parabola
//   7  a peak becomes a beat once it is 0.12 s old and minD after the last beat
//   8  the gate: show a rate only while every check holds (for 1 s); hide it after 1.5 s of failing
//   9  rate: fingertip = beats in the last 5 s; face = median of the window's autocorrelation rate
// Source of truth: copy this file, don't fork it (ppg-playground syncs it with `npm run sync-core`).

export type Scene = 'finger' | 'face' | 'skin' | 'none'
export interface Frame { t: number; r: number; g: number; b: number; scene: Scene }
export interface Sample { t: number; r: number; g: number; b: number; seg: number }
export type PeakStatus = 'beat' | 'wait' | 'close' | 'off'
export interface Peak { t: number; v: number; status: PeakStatus }
export interface Checks { on: boolean; notClipping: boolean; fresh: boolean; enough: boolean; regular: boolean; repeats: boolean }
export interface Snapshot {
  t: number
  ready: boolean                 // at least 30 samples: the rest is only meaningful when true
  samples: Sample[]              // the last 9 s
  trendG: number[]               // 1 s moving average of green, per sample
  pulse: number[]                // the smoothed pulse signal, per sample
  win: { t: number; v: number }[] // the last 5 s of it
  low: number; high: number; trigger: number
  minGap: number                 // minD, s
  peaks: Peak[]                  // peaks in the window, after this frame's assignment
  below: { t: number; v: number }[] // local bumps under the trigger
  beats: number[]                // assigned beats (last 20 s)
  newBeats: number[]             // assigned on this frame
  medIbi: number; ac: number
  checks: Checks
  good: boolean; shown: boolean
  found: boolean; lost: boolean  // the rate just appeared / disappeared on this frame
  bpm: number | null
  provisionalBpm: number | null  // earlyAcf: a rate offered before the gate opens (null otherwise)
  why: string
  cycles: number[][]; cycleSeq: number
  step: boolean                  // a lighting step happened on this frame
}

export const WIN = 5           // seconds of signal in the live window
export const PRE = 0.35        // a cycle runs from PRE*T before its beat to (1-PRE)*T after
export const GHOSTS = 8        // past cycles kept

/** One cycle around the beat at `tb` (interval T), resampled to n points and scaled 0..1. */
export function cycleAt(t: ArrayLike<number>, v: ArrayLike<number>, tb: number, T: number, n = 160): number[] | null {
  const a = tb - PRE * T, b = tb + (1 - PRE) * T
  if (t.length < 4 || a < t[0] || b > t[t.length - 1]) return null
  const out: number[] = new Array(n)
  let j = 0
  for (let i = 0; i < n; i++) {
    const x = a + (i / (n - 1)) * (b - a)
    while (j < t.length - 2 && t[j + 1] < x) j++
    const f = (x - t[j]) / (t[j + 1] - t[j] || 1)
    out[i] = v[j] + f * (v[j + 1] - v[j])
  }
  const mn = Math.min(...out), mx = Math.max(...out)
  return mx > mn ? out.map((y) => (y - mn) / (mx - mn)) : null
}
/** Pearson correlation of two equal-length series. */
export function corr(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length)
  if (n < 3) return 0
  let ma = 0, mb = 0
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i] }
  ma /= n; mb /= n
  let ab = 0, aa = 0, bb = 0
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0
}
export const meanOf = (rows: number[][]) => rows[0].map((_, i) => rows.reduce((s, r) => s + r[i], 0) / rows.length)
/** How well a signal matches itself shifted by about one beat (best of lag +-2 samples). */
export function lagCorr(x: number[], lag: number): number {
  let best = 0
  for (let L = Math.max(1, lag - 2); L <= lag + 2; L++) if (L < x.length - 8) best = Math.max(best, corr(x.slice(0, -L), x.slice(L)))
  return best
}
/** Heart rate from how a window repeats itself: autocorrelation over lags of 0.33-1.5 s, the first
 *  strong repeat, refined with a parabola. */
export function acfRate(x: number[], fps: number): { bpm: number; ac: number } | null {
  const lo = Math.max(2, Math.round(0.33 * fps)), hi = Math.round(1.5 * fps)
  if (x.length < hi + 10) return null
  const ac: number[] = []
  for (let L = lo; L <= hi; L++) ac.push(corr(x.slice(0, -L), x.slice(L)))
  let j = 0
  for (let i = 1; i < ac.length; i++) if (ac[i] > ac[j]) j = i
  let k = j
  for (let i = 1; i < ac.length - 1; i++) if (ac[i] >= ac[i - 1] && ac[i] >= ac[i + 1] && ac[i] >= 0.6 * ac[j] && ac[i] > 0.2) { k = i; break }
  if (k === 0 || k === ac.length - 1) return null   // the best match at the edge is drift or flicker, not a repeat
  let d = 0
  if (k > 0 && k < ac.length - 1) { const den = ac[k - 1] - 2 * ac[k] + ac[k + 1]; if (den) d = (0.5 * (ac[k - 1] - ac[k + 1])) / den }
  return { bpm: 60 / ((lo + k + d) / fps), ac: ac[k] }
}
export const median = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : 0 }

export interface CoreOptions {
  /** fingertip: also keep beats at least 0.6 of the beat interval apart, the interval taken from how the 5 s
   *  window repeats (autocorrelation), as face mode does. Off = the fixed 0.33 s minimum only. */
  adaptiveFingerGap?: boolean
  /** how long every check must hold before a rate is shown (s); default 1 */
  holdS?: number
  /** fingertip: beat intervals needed in the last 6 s; default 3 */
  minIntervals?: number
  /** fingertip: before the beats have proven themselves, offer a provisional rate from how the window repeats
   *  (autocorrelation >= earlyAcfMin over at least earlyAcfS of signal); off by default */
  earlyAcf?: boolean
  earlyAcfMin?: number
  earlyAcfS?: number
}

/** What the app runs (2026-11-30): trust a fingertip pulse after 2 regular intervals held for 0.5 s (about 2.2 s
 *  from a still finger instead of 3.4), and keep fingertip beats 0.6 of a beat apart so slow hearts aren't
 *  double-counted. Measured in notebooks/early_trust.py and notebooks/slow_hr_stress.py. */
export const APP_OPTIONS: CoreOptions = { holdS: 0.5, minIntervals: 2, adaptiveFingerGap: true }

export class PulseCore {
  constructor(private opts: CoreOptions = {}) {}
  private S: Sample[] = []
  private segId = 0
  private rates: { t: number; bpm: number; ac: number }[] = []
  private beats: number[] = []
  private cycles: number[][] = []
  private cseq = 0
  private n = 0                                     // frames seen (not reset: as in the app)
  private shown = false
  private goodT: number | null = null
  private badT: number | null = null
  private medIbi = 0

  /** Forget the beats, the learned shape and the trace (a reset, or a new scene). */
  reset(): void {
    this.S.length = 0; this.beats.length = 0; this.cycles.length = 0; this.cseq = 0; this.rates.length = 0
    this.shown = false; this.goodT = null; this.badT = null; this.medIbi = 0
  }

  get pulseShown(): boolean { return this.shown }

  push(f: Frame): Snapshot {
    const { S, beats, cycles } = this
    const tn = f.t, sc = f.scene
    // 1 lighting step: overall brightness changes by more than 3 % from one frame to the next
    const prev = S.at(-1)
    const step = !!prev && Math.abs(f.r + f.g + f.b - (prev.r + prev.g + prev.b)) > 0.03 * (prev.r + prev.g + prev.b)
    if (step) this.segId++
    S.push({ t: tn, r: f.r, g: f.g, b: f.b, seg: this.segId })
    while (S.length && S[0].t < tn - 9) S.shift()
    this.n++
    const empty: Snapshot = {
      t: tn, ready: false, samples: S, trendG: [], pulse: [], win: [], low: 0, high: 0, trigger: 0, minGap: 0.33,
      peaks: [], below: [], beats: beats.slice(), newBeats: [], medIbi: this.medIbi, ac: 0,
      checks: { on: sc !== 'none', notClipping: f.r < 250, fresh: false, enough: false, regular: false, repeats: false },
      good: false, shown: this.shown, found: false, lost: false, bpm: null, provisionalBpm: null, why: '', cycles: cycles.slice(), cycleSeq: this.cseq, step,
    }
    if (S.length < 30) return empty

    const t0 = tn - WIN
    // 2 centred 1 s moving averages of each colour, never across a lighting step
    const mR: number[] = [], mG: number[] = [], mB: number[] = []
    for (let i = 0; i < S.length; i++) {
      let a = 0, b2 = 0, c2 = 0, k = 0
      for (let j = i; j >= 0 && S[i].t - S[j].t < 0.5 && S[j].seg === S[i].seg; j--) { a += S[j].r; b2 += S[j].g; c2 += S[j].b; k++ }
      for (let j = i + 1; j < S.length && S[j].t - S[i].t < 0.5 && S[j].seg === S[i].seg; j++) { a += S[j].r; b2 += S[j].g; c2 += S[j].b; k++ }
      mR.push(a / k); mG.push(b2 / k); mB.push(c2 / k)
    }
    // 3 the pulse
    let val: number[]
    if (sc === 'finger') val = S.map((q, i) => mG[i] - q.g)
    else {
      const rn = S.map((q, i) => q.r / mR[i]), gn = S.map((q, i) => q.g / mG[i]), bn = S.map((q, i) => q.b / mB[i])
      const s1 = gn.map((x, i) => x - bn[i]), s2 = gn.map((x, i) => x + bn[i] - 2 * rn[i])
      const sd = (a: number[]) => { const m = a.reduce((u, x) => u + x, 0) / a.length; return Math.sqrt(a.reduce((u, x) => u + (x - m) ** 2, 0) / a.length) }
      const al = sd(s1) / (sd(s2) || 1)
      val = s1.map((x, i) => -(x + al * s2[i]) * 1000)
    }
    // 4 light smoothing
    const hw = sc === 'finger' ? 1 : 2
    const sv = val.map((_, i) => { let a = 0, k = 0; for (let j = Math.max(0, i - hw); j <= Math.min(val.length - 1, i + hw); j++) { a += val[j]; k++ } return a / k })
    // 5 the last 5 s
    const win = S.map((s, i) => ({ t: s.t, v: sv[i] })).filter((p) => p.t >= t0)
    const mn = Math.min(...win.map((p) => p.v)), mx = Math.max(...win.map((p) => p.v)), rg = mx - mn || 1
    const wfps = (win.length - 1) / Math.max(0.5, win.at(-1)!.t - win[0].t)
    if (sc !== 'finger' && this.n % 3 === 0) {
      // face: the rate from how the window repeats, leaving out frames right around a lighting step
      const segs = S.filter((q) => q.t >= t0).map((q) => q.seg)
      const nearStep = segs.map((sg, i) => segs.slice(Math.max(0, i - 4), i + 5).some((x) => x !== sg))
      const clean = win.filter((_, i) => !nearStep[i]).map((q) => q.v)
      const est = acfRate(clean.length > 0.6 * win.length ? clean : win.map((q) => q.v), wfps)
      if (est) this.rates.push({ t: tn, ...est })
      while (this.rates.length && this.rates[0].t < tn - 6) this.rates.shift()
    }
    // 6 peaks
    let minD = sc === 'finger' || !this.medIbi ? 0.33 : Math.max(0.33, 0.6 * this.medIbi)
    if (sc === 'finger' && this.opts.adaptiveFingerGap) {
      const est = acfRate(win.map((q) => q.v), wfps)
      if (est && est.ac >= 0.3) minD = Math.max(0.33, 0.6 * (60 / est.bpm))
    }
    const peaks: { t: number; v: number }[] = []
    const below: { t: number; v: number }[] = []
    const thr = mn + 0.55 * rg
    for (let i = 2; i < win.length - 2; i++) {
      const p = win[i]
      if (p.v < win[i - 1].v || p.v < win[i + 1].v || p.v < win[i - 2].v || p.v < win[i + 2].v) continue
      if (p.v < thr) { below.push(p); continue }
      const y0 = win[i - 1].v, y2 = win[i + 1].v, den = y0 - 2 * p.v + y2
      const d = den < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / den)) : 0
      const q = { t: p.t + d * (d >= 0 ? win[i + 1].t - p.t : p.t - win[i - 1].t), v: p.v }
      if (peaks.length && q.t - peaks.at(-1)!.t < minD) { if (q.v > peaks.at(-1)!.v) peaks[peaks.length - 1] = q; continue }
      peaks.push(q)
    }
    // 7 a peak counts once it is 0.12 s old, minD after the last beat, and only with something in view
    const on = sc !== 'none'
    const newBeats: number[] = []
    for (const p of peaks) {
      if (!on || p.t > tn - 0.12 || (beats.length && p.t - beats.at(-1)! < minD)) continue
      const prevB = beats.at(-1), T = prevB != null ? p.t - prevB : 0
      beats.push(p.t); newBeats.push(p.t)
      // only a clear, normal-length beat that looks like the ones before may teach the shape
      if (prevB != null && this.shown && T > 0.33 && T < 1.6 && (!this.medIbi || Math.abs(T - this.medIbi) < 0.2 * this.medIbi)) {
        const cyc = cycleAt(S.map((q) => q.t), sv, prevB, T)
        if (cyc && (cycles.length < 3 || corr(cyc, meanOf(cycles)) > 0.6)) { cycles.push(cyc); if (cycles.length > GHOSTS) cycles.shift(); this.cseq++ }
      }
    }
    while (beats.length && beats[0] < tn - 20) beats.shift()
    // 8 the gate
    let good: boolean, ac: number, faceBpm: number | null = null
    const checks: Checks = { on, notClipping: f.r < 250, fresh: false, enough: false, regular: false, repeats: false }
    if (sc === 'finger') {
      const recent = beats.filter((b) => b >= tn - 6)
      const ibs = recent.slice(1).map((b, i) => b - recent[i])
      this.medIbi = median(ibs)
      const need = this.opts.minIntervals ?? 3
      checks.enough = ibs.length >= need
      checks.regular = ibs.length >= need && ibs.every((x) => Math.abs(x - this.medIbi) < 0.2 * this.medIbi)
      checks.fresh = beats.length > 0 && tn - beats.at(-1)! < 2 * Math.max(this.medIbi, 0.5)
      ac = this.medIbi ? lagCorr(win.map((q) => q.v), Math.round(this.medIbi * wfps)) : 0
      checks.repeats = ac >= 0.5
      good = on && f.r < 250 && checks.fresh && checks.regular && checks.repeats
    } else {
      const h15 = this.rates.filter((q) => q.t >= tn - 1.5), m15 = median(h15.map((q) => q.bpm))
      ac = this.rates.at(-1)?.ac ?? 0
      checks.enough = h15.length >= 4
      checks.regular = h15.length > 0 && h15.every((q) => Math.abs(q.bpm - m15) < 0.08 * m15)
      checks.repeats = ac >= 0.5
      checks.fresh = checks.enough
      good = on && h15.length >= 4 && ac >= 0.5 && h15.every((q) => Math.abs(q.bpm - m15) < 0.08 * m15)
      this.medIbi = m15 ? 60 / m15 : 0
      const r5 = this.rates.filter((q) => q.t >= tn - 5 && q.ac >= 0.5)
      faceBpm = r5.length ? median(r5.map((q) => q.bpm)) : null
    }
    if (good) { this.badT = null; this.goodT ??= tn } else { this.goodT = null; this.badT ??= tn }
    const was = this.shown
    if (!this.shown && this.goodT != null && tn - this.goodT >= (this.opts.holdS ?? 1)) this.shown = true
    if (this.shown && this.badT != null && tn - this.badT >= 1.5) { this.shown = false; beats.length = 0 }  // lost it: count again
    // 9 the rate
    const r5 = beats.filter((b) => b >= tn - 5)
    const bpm = !this.shown ? null : sc === 'finger' ? (r5.length >= 3 ? (60 * (r5.length - 1)) / (r5.at(-1)! - r5[0]) : null) : faceBpm
    let provisionalBpm: number | null = null
    if (this.opts.earlyAcf && sc === 'finger' && !this.shown && on && f.r < 250) {
      const span = win.at(-1)!.t - win[0].t
      if (span >= (this.opts.earlyAcfS ?? 2.5)) {
        const est = acfRate(win.map((q) => q.v), wfps)
        if (est && est.ac >= (this.opts.earlyAcfMin ?? 0.7)) provisionalBpm = est.bpm
      }
    }
    const why = !on ? 'no fingertip or face in view' : f.r >= 250 ? 'too bright: red is clipping' : this.shown ? '' : sc !== 'finger' ? 'looking for a pulse: hold the camera and head still…' : 'looking for a steady pulse…'
    // what happened to each peak this frame
    const near = (t: number) => beats.some((b) => Math.abs(b - t) < 0.08)
    const status = (p: { t: number }): PeakStatus => !on ? 'off' : near(p.t) ? 'beat' : p.t > tn - 0.12 ? 'wait' : 'close'
    return {
      t: tn, ready: true, samples: S, trendG: mG, pulse: sv, win, low: mn, high: mx, trigger: thr, minGap: minD,
      peaks: peaks.map((p) => ({ ...p, status: status(p) })), below, beats: beats.slice(), newBeats,
      medIbi: this.medIbi, ac, checks, good, shown: this.shown, found: !was && this.shown, lost: was && !this.shown,
      bpm, provisionalBpm, why, cycles: cycles.slice(), cycleSeq: this.cseq, step,
    }
  }
}
