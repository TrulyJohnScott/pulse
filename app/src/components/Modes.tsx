// The three ways to measure, shown next to Start camera: what the camera sees, with the box (ROI) the app
// reads drawn to the app's real geometry. A picture at /modes/<id>.webp replaces a diagram when one is added.
import { useState, type JSX } from 'react'

export type ModeId = 'face' | 'skin' | 'finger'

const ROI = 'var(--pulse)'

/** Face: the box sits on the forehead, placed from the eyes (1.1 × the eye distance wide,
 *  0.5 × tall, its bottom 0.45 × above the eyes). */
function FaceSvg() {
  const ex1 = 64, ex2 = 96, ey = 66, d = ex2 - ex1, cx = (ex1 + ex2) / 2
  const w = 1.1 * d, h = 0.5 * d, bottom = ey - 0.45 * d
  return (
    <svg viewBox="0 0 160 120" role="img" aria-label="A face with the measured box on the forehead, just above the eyes">
      <rect width="160" height="120" rx="8" fill="#0b1114" />
      <path d="M48 118 C50 98 60 92 80 92 C100 92 110 98 112 118" fill="#3a2a24" />
      <ellipse cx="80" cy="62" rx="31" ry="38" fill="#c8977b" />
      <path d="M49 52 C50 26 66 20 80 20 C96 20 111 28 111 52 C104 38 92 33 80 33 C66 33 56 38 49 52 Z" fill="#2a1d18" />
      <ellipse cx={ex1} cy={ey} rx="5" ry="3" fill="#2a1d18" /><ellipse cx={ex2} cy={ey} rx="5" ry="3" fill="#2a1d18" />
      <path d="M77 74 Q80 82 83 74" fill="none" stroke="#9c6f58" strokeWidth="1.5" />
      <path d="M72 88 Q80 92 88 88" fill="none" stroke="#8a5446" strokeWidth="2" strokeLinecap="round" />
      <rect x={cx - w / 2} y={bottom - h} width={w} height={h} rx="2" fill="rgba(89,242,166,.14)" stroke={ROI} strokeWidth="1.6" strokeDasharray="4 3" />
    </svg>
  )
}

/** Close-up: the camera a few cm from the forehead, the frame all skin; the box is the middle half. */
function SkinSvg() {
  const dots = Array.from({ length: 70 }, (_, i) => ({ x: (i * 37) % 156 + 2, y: (i * 53) % 116 + 2, r: 0.6 + ((i * 7) % 5) / 6 }))
  return (
    <svg viewBox="0 0 160 120" role="img" aria-label="A camera frame filled with skin, the measured box in its middle half">
      <defs><radialGradient id="skin-g" cx="45%" cy="40%" r="75%"><stop offset="0" stopColor="#d9a78a" /><stop offset="1" stopColor="#a8735a" /></radialGradient></defs>
      <rect width="160" height="120" rx="8" fill="url(#skin-g)" />
      {dots.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={p.r} fill="rgba(110,62,45,.35)" />)}
      <rect x="40" y="30" width="80" height="60" rx="2" fill="rgba(89,242,166,.14)" stroke={ROI} strokeWidth="1.6" strokeDasharray="4 3" />
    </svg>
  )
}

/** Fingertip: the lens covered, the light shining through: a glowing red frame with no detail;
 *  the box is the centre 40 %. */
function FingerSvg() {
  return (
    <svg viewBox="0 0 160 120" role="img" aria-label="A glowing red camera frame from a fingertip over the lens, the measured box in the centre">
      <defs><radialGradient id="finger-g" cx="50%" cy="48%" r="70%"><stop offset="0" stopColor="#ff6a4d" /><stop offset=".55" stopColor="#c62a1c" /><stop offset="1" stopColor="#4a0906" /></radialGradient></defs>
      <rect width="160" height="120" rx="8" fill="url(#finger-g)" />
      <rect x="48" y="36" width="64" height="48" rx="2" fill="rgba(89,242,166,.14)" stroke={ROI} strokeWidth="1.6" strokeDasharray="4 3" />
    </svg>
  )
}

const MODES: { id: ModeId; title: string; how: string; Svg: () => JSX.Element }[] = [
  { id: 'finger', title: 'Fingertip', Svg: FingerSvg, how: 'On the back camera, light on.' },
  { id: 'face', title: 'Face', Svg: FaceSvg, how: 'Face the camera, keep still.' },
  { id: 'skin', title: 'Close-up skin', Svg: SkinSvg, how: 'A few cm from your forehead.' },
]

/** Pictures that exist in public/modes/ (add an id here when its image is added); the diagram otherwise. */
const PICTURES: Partial<Record<ModeId, string>> = {}

function Picture({ id, Svg }: { id: ModeId; Svg: () => JSX.Element }) {
  const [img, setImg] = useState(!!PICTURES[id])
  return img
    ? <img src={PICTURES[id]} alt="" onError={() => setImg(false)} />
    : <Svg />
}

/** The three ways to measure, small: a picture, a name and one line each, and one key for the green box. */
export function Modes({ active = '' }: { active?: string }) {
  return (
    <div className="examples" id="modes">
      {MODES.map((m) => (
        <div key={m.id} className={`ex ${active === m.id ? 'on' : ''}`}>
          <div className="modepic"><Picture id={m.id} Svg={m.Svg} /></div>
          <div><b>{m.title}</b><p>{m.how}</p></div>
        </div>
      ))}
      <div className="exkey"><span className="exbox" /> what it reads</div>
    </div>
  )
}
