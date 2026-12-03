import React, { useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Text, Float } from '@react-three/drei';

// Wind Turbine with rotating blades
function WindTurbine({ position = [0, 0, 0], windSpeed = 5 }) {
  const bladeRef = useRef();

  useFrame((state, delta) => {
    if (bladeRef.current) {
      bladeRef.current.rotation.z += delta * (0.8 + windSpeed * 0.15);
    }
  });

  return (
    <group position={position}>
      {/* Tower */}
      <mesh position={[0, 2, 0]}>
        <cylinderGeometry args={[0.08, 0.15, 4, 16]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.2} />
      </mesh>
      {/* Nacelle */}
      <mesh position={[0, 4, 0.2]}>
        <boxGeometry args={[0.3, 0.3, 0.6]} />
        <meshStandardMaterial color="#cbd5e1" metalness={0.5} roughness={0.3} />
      </mesh>
      {/* Rotor hub & blades */}
      <group position={[0, 4, 0.55]} ref={bladeRef}>
        <mesh>
          <sphereGeometry args={[0.15, 16, 16]} />
          <meshStandardMaterial color="#f8fafc" />
        </mesh>
        {/* Blade 1 */}
        <mesh position={[0, 1, 0]}>
          <boxGeometry args={[0.08, 2, 0.02]} />
          <meshStandardMaterial color="#f1f5f9" />
        </mesh>
        {/* Blade 2 */}
        <mesh position={[0.866, -0.5, 0]} rotation={[0, 0, (2 * Math.PI) / 3]}>
          <boxGeometry args={[0.08, 2, 0.02]} />
          <meshStandardMaterial color="#f1f5f9" />
        </mesh>
        {/* Blade 3 */}
        <mesh position={[-0.866, -0.5, 0]} rotation={[0, 0, -(2 * Math.PI) / 3]}>
          <boxGeometry args={[0.08, 2, 0.02]} />
          <meshStandardMaterial color="#f1f5f9" />
        </mesh>
      </group>
      <Text position={[0, 0.2, 0.6]} fontSize={0.25} color="#38bdf8" anchorX="center" anchorY="middle">
        WIND TURBINE
      </Text>
    </group>
  );
}

// Solar PV Array
function SolarArray({ position = [0, 0, 0], solarKw = 0 }) {
  return (
    <group position={position}>
      {/* Stand */}
      <mesh position={[0, 0.4, 0]}>
        <boxGeometry args={[2.8, 0.1, 1.8]} />
        <meshStandardMaterial color="#334155" metalness={0.6} roughness={0.4} />
      </mesh>
      {/* PV Panels */}
      {[-0.9, 0, 0.9].map((xOffset, i) => (
        <mesh key={i} position={[xOffset, 0.55, 0]} rotation={[-0.3, 0, 0]}>
          <boxGeometry args={[0.8, 0.05, 1.5]} />
          <meshStandardMaterial
            color={solarKw > 0 ? '#1e3a8a' : '#0f172a'}
            roughness={0.1}
            metalness={0.9}
            emissive={solarKw > 0 ? '#0284c7' : '#000000'}
            emissiveIntensity={solarKw > 0 ? 0.3 : 0}
          />
        </mesh>
      ))}
      <Text position={[0, 0.2, 1.3]} fontSize={0.25} color="#f59e0b" anchorX="center" anchorY="middle">
        SOLAR ARRAY
      </Text>
    </group>
  );
}

// Battery Energy Storage System (BESS)
function BatteryEnclosure({ position = [0, 0, 0], soc = 0.5, power = 0 }) {
  const socColor = soc > 0.6 ? '#10b981' : soc > 0.3 ? '#f59e0b' : '#ef4444';
  const isCharging = power < -0.1;
  const isDischarging = power > 0.1;

  return (
    <group position={position}>
      {/* Enclosure Container */}
      <mesh position={[0, 0.9, 0]}>
        <boxGeometry args={[2.2, 1.8, 1.6]} />
        <meshStandardMaterial color="#1e293b" roughness={0.4} metalness={0.7} />
      </mesh>
      {/* Door Seams / Vents */}
      <mesh position={[0, 0.9, 0.81]}>
        <boxGeometry args={[1.8, 1.4, 0.02]} />
        <meshStandardMaterial color="#0f172a" />
      </mesh>
      {/* SOC Level Indicator Bar */}
      <mesh position={[0, 0.9, 0.83]}>
        <boxGeometry args={[0.3, 1.2 * soc, 0.02]} />
        <meshStandardMaterial color={socColor} emissive={socColor} emissiveIntensity={0.6} />
      </mesh>
      {/* Status Light */}
      <mesh position={[0, 1.6, 0.82]}>
        <sphereGeometry args={[0.08, 16, 16]} />
        <meshStandardMaterial
          color={isCharging ? '#38bdf8' : isDischarging ? '#f59e0b' : '#10b981'}
          emissive={isCharging ? '#38bdf8' : isDischarging ? '#f59e0b' : '#10b981'}
          emissiveIntensity={0.8}
        />
      </mesh>
      <Text position={[0, 0.2, 1.2]} fontSize={0.25} color="#10b981" anchorX="center" anchorY="middle">
        BESS (500 kWh)
      </Text>
    </group>
  );
}

// Substation & Grid Interconnection
function GridSubstation({ position = [0, 0, 0], importKw = 0, exportKw = 0 }) {
  const flowColor = importKw > 0 ? '#ef4444' : exportKw > 0 ? '#10b981' : '#64748b';

  return (
    <group position={position}>
      {/* Transformer Base */}
      <mesh position={[0, 0.6, 0]}>
        <boxGeometry args={[1.5, 1.2, 1.2]} />
        <meshStandardMaterial color="#475569" roughness={0.6} metalness={0.5} />
      </mesh>
      {/* Insulator Bushings */}
      {[-0.4, 0, 0.4].map((x, i) => (
        <mesh key={i} position={[x, 1.4, 0]}>
          <cylinderGeometry args={[0.06, 0.08, 0.5, 12]} />
          <meshStandardMaterial color="#94a3b8" metalness={0.8} />
        </mesh>
      ))}
      {/* Indicator Beacon */}
      <mesh position={[0, 1.8, 0]}>
        <sphereGeometry args={[0.1, 16, 16]} />
        <meshStandardMaterial color={flowColor} emissive={flowColor} emissiveIntensity={0.7} />
      </mesh>
      <Text position={[0, 0.2, 1.0]} fontSize={0.25} color="#94a3b8" anchorX="center" anchorY="middle">
        GRID INTERCONNECT
      </Text>
    </group>
  );
}

// Power Flow Animated Beams
function PowerFlowPulse({ start, end, active, color = '#06b6d4' }) {
  const pulseRef = useRef();

  useFrame((state) => {
    if (pulseRef.current && active) {
      const t = (state.clock.elapsedTime * 1.5) % 1;
      pulseRef.current.position.x = start[0] + (end[0] - start[0]) * t;
      pulseRef.current.position.y = start[1] + (end[1] - start[1]) * t + 0.1;
      pulseRef.current.position.z = start[2] + (end[2] - start[2]) * t;
    }
  });

  if (!active) return null;

  return (
    <mesh ref={pulseRef}>
      <sphereGeometry args={[0.12, 12, 12]} />
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1} />
    </mesh>
  );
}

export default function Microgrid3D({ telemetry }) {
  const soc = telemetry ? telemetry.soc : 0.5;
  const solarKw = telemetry ? telemetry.solar_kw : 0;
  const windKw = telemetry ? telemetry.wind_kw : 0;
  const executedKw = telemetry ? telemetry.executed_kw : 0;
  const importKw = telemetry ? telemetry.import_kw : 0;
  const exportKw = telemetry ? telemetry.export_kw : 0;

  return (
    <div style={{ height: 'calc(100vh - 140px)', width: '100%', position: 'relative', borderRadius: '8px', overflow: 'hidden' }}>
      {/* Floating telemetry HUD overlay */}
      <div style={{
        position: 'absolute',
        top: '16px',
        left: '16px',
        zIndex: 10,
        backgroundColor: 'rgba(15, 23, 42, 0.85)',
        backdropFilter: 'blur(8px)',
        border: '1px solid var(--border-color)',
        borderRadius: '6px',
        padding: '14px 18px',
        pointerEvents: 'none'
      }}>
        <div style={{ fontSize: '0.75rem', fontWeight: '700', color: '#06b6d4', letterSpacing: '0.05em' }}>
          LIVE 3D ASSET MONITOR
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '8px 16px', marginTop: '8px', fontSize: '0.8rem', fontFamily: 'monospace' }}>
          <div>BESS SOC: <span style={{ color: '#10b981', fontWeight: 'bold' }}>{(soc * 100).toFixed(1)}%</span></div>
          <div>BESS Power: <span style={{ color: '#38bdf8' }}>{executedKw.toFixed(1)} kW</span></div>
          <div>Solar: <span style={{ color: '#f59e0b' }}>{solarKw.toFixed(1)} kW</span></div>
          <div>Wind: <span style={{ color: '#38bdf8' }}>{windKw.toFixed(1)} kW</span></div>
          <div>Grid Net: <span style={{ color: importKw > 0 ? '#ef4444' : '#10b981' }}>{importKw > 0 ? `+${importKw.toFixed(1)} kW` : `-${exportKw.toFixed(1)} kW`}</span></div>
        </div>
      </div>

      <div style={{
        position: 'absolute',
        bottom: '16px',
        right: '16px',
        zIndex: 10,
        backgroundColor: 'rgba(15, 23, 42, 0.8)',
        border: '1px solid var(--border-color)',
        borderRadius: '6px',
        padding: '8px 12px',
        fontSize: '0.75rem',
        color: '#94a3b8'
      }}>
        Left Click + Drag: Rotate | Right Click + Drag: Pan | Scroll: Zoom
      </div>

      <Canvas camera={{ position: [0, 8, 12], fov: 42 }}>
        <color attach="background" args={['#080d1a']} />
        <ambientLight intensity={0.4} />
        <directionalLight position={[10, 15, 8]} intensity={0.8} />
        <pointLight position={[-6, 8, -6]} intensity={0.5} />

        {/* Ground grid plane */}
        <gridHelper args={[24, 24, '#1e293b', '#0f172a']} position={[0, -0.01, 0]} />

        {/* 3D Assets placed logically on the microgrid canvas */}
        <WindTurbine position={[-4.5, 0, -2]} windSpeed={windKw > 0 ? Math.max(3, windKw / 10) : 0} />
        <SolarArray position={[-4.5, 0, 2.5]} solarKw={solarKw} />
        <BatteryEnclosure position={[0, 0, 0]} soc={soc} power={executedKw} />
        <GridSubstation position={[4.5, 0, 0]} importKw={importKw} exportKw={exportKw} />

        {/* Busbar power flow visualizers */}
        <PowerFlowPulse start={[-4.5, 0.5, 2.5]} end={[0, 0.5, 0]} active={solarKw > 1} color="#f59e0b" />
        <PowerFlowPulse start={[-4.5, 2, -2]} end={[0, 0.5, 0]} active={windKw > 1} color="#38bdf8" />
        <PowerFlowPulse start={[0, 0.5, 0]} end={[4.5, 0.5, 0]} active={exportKw > 1} color="#10b981" />
        <PowerFlowPulse start={[4.5, 0.5, 0]} end={[0, 0.5, 0]} active={importKw > 1} color="#ef4444" />

        <OrbitControls makeDefault minDistance={5} maxDistance={25} maxPolarAngle={Math.PI / 2.05} />
      </Canvas>
    </div>
  );
}
