import React, { useEffect, useState } from 'react'
export default function App() {
  const [h, setH] = useState(null)
  useEffect(() => { fetch('http://localhost:8000/api/health').then(r => r.json()).then(setH).catch(() => setH({ status: 'backend offline' })) }, [])
  return <div style={{ color: '#e6f1ff', fontFamily: 'sans-serif', padding: 32 }}>
    <h1 style={{ color: '#22d3ee' }}>GridMind AI</h1><p>Backend: {h ? h.status : 'connecting...'}</p>
    <p>Phase 1 scaffold. 3D digital twin + dashboards arrive in Phases 7-8.</p></div>
}
