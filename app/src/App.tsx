// Pulse (pulse.shabilabs.fyi): the live measurement. Everything happens in the visitor's
// browser; there is no server behind it. Recordings stay on the device until the visitor saves them.
import { LiveWebcam } from './components/LiveWebcam'

export default function App() {
  return (
    <div className="single">
      <div className="stop">
        <div className="brand">
          <svg viewBox="0 0 32 32"><path d="M2 17h7l3-8 5 15 4-11 2 4h7" fill="none" stroke="var(--pulse)" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" /></svg>
          Pulse
        </div>
        <span className="hint">your pulse, from a camera</span>
      </div>
      <div className="singlegrid">
        <div className="sbody single-body">
          <LiveWebcam canRecord saveLocal />
        </div>
      </div>
    </div>
  )
}
