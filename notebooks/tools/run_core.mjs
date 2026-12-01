// Runs the Pulse live algorithm (app/src/pulseCore.ts, bundled to pulseCore.mjs) over a list of frames.
// stdin: {"frames": [{"t","r","g","b","scene"}, ...]}   stdout: one compact snapshot per frame (JSON)
import { PulseCore, APP_OPTIONS } from './pulseCore.mjs'
let input = ''
process.stdin.on('data', (d) => (input += d))
process.stdin.on('end', () => {
  const { frames, options, lean } = JSON.parse(input)
  const core = new PulseCore(options ?? APP_OPTIONS)  // null = what the app runs; {} = the original defaults
  const out = frames.map((f) => {
    const s = core.push(f)
    if (lean) return { t: s.t, ready: s.ready, newBeats: s.newBeats, checks: s.checks, shown: s.shown, bpm: s.bpm, provisionalBpm: s.provisionalBpm, step: s.step }
    const last = s.ready ? s.samples.length - 1 : -1
    return {
      t: s.t, ready: s.ready, step: s.step,
      trend: last >= 0 ? s.trendG[last] : null, pulse: last >= 0 ? s.pulse[last] : null,
      low: s.low, high: s.high, trigger: s.trigger, minGap: s.minGap,
      peaks: s.peaks.map((p) => [p.t, p.v, p.status]), below: s.below.map((p) => [p.t, p.v]),
      newBeats: s.newBeats, beats: s.beats, medIbi: s.medIbi, ac: s.ac, checks: s.checks,
      good: s.good, shown: s.shown, found: s.found, lost: s.lost, bpm: s.bpm, provisionalBpm: s.provisionalBpm, why: s.why,
      // the 5 s window exactly as the app sees it on this frame (for the replay view)
      win: s.win.map((p) => [p.t, p.v]),
    }
  })
  process.stdout.write(JSON.stringify(out))
})
