import React from 'react';
import { ShieldCheck, ShieldAlert, Thermometer, Zap, BatteryCharging, CheckCircle, AlertOctagon } from 'lucide-react';

export default function SafetyMonitor({ telemetry, summary, useSafety }) {
  const soc = telemetry ? telemetry.soc : 0.5;
  const temp = telemetry ? telemetry.batt_temp : 25.0;
  const proposedKw = telemetry ? telemetry.proposed_kw : 0.0;
  const executedKw = telemetry ? telemetry.executed_kw : 0.0;
  const reasons = telemetry && telemetry.reasons ? telemetry.reasons : [];
  const violationRate = summary ? (summary.violation_rate * 100).toFixed(2) : '0.00';
  const interventionRate = summary ? (summary.intervention_rate * 100).toFixed(1) : '0.0';

  const socPercent = (soc * 100).toFixed(1);
  const isSocSafe = soc >= 0.10 && soc <= 0.90;
  const isTempSafe = temp <= 45.0;
  const isPowerClamped = Math.abs(proposedKw - executedKw) > 0.01;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Safety Status Banner */}
      <div style={{
        padding: '16px 20px',
        borderRadius: '8px',
        backgroundColor: useSafety ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)',
        border: `1px solid ${useSafety ? '#10b981' : '#ef4444'}`,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          {useSafety ? (
            <ShieldCheck size={28} color="#10b981" />
          ) : (
            <ShieldAlert size={28} color="#ef4444" />
          )}
          <div>
            <div style={{ fontSize: '1rem', fontWeight: '700', color: useSafety ? '#34d399' : '#f87171' }}>
              {useSafety ? 'DETERMINISTIC SAFETY SHIELD ENGAGED' : 'SAFETY SHIELD BYPASSED'}
            </div>
            <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '2px' }}>
              {useSafety 
                ? 'All proposed battery actions are subject to strict physics-based boundary clamping before execution.'
                : 'Warning: Actions pass unconstrained directly to hardware registers. Operating without physical protection layer.'}
            </div>
          </div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>LIFETIME EPISODE VIOLATIONS</div>
          <div style={{ fontSize: '1.4rem', fontWeight: '800', fontFamily: 'monospace', color: Number(violationRate) === 0 ? '#10b981' : '#ef4444' }}>
            {violationRate}%
          </div>
        </div>
      </div>

      {/* Safety Boundary Cards */}
      <div className="grid-3">
        {/* SOC Hard Bounds */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">
              <BatteryCharging size={18} color="#10b981" />
              SOC Envelope [10% – 90%]
            </span>
            {isSocSafe ? (
              <span className="badge badge-online">NORMAL</span>
            ) : (
              <span className="badge badge-offline">VIOLATION</span>
            )}
          </div>
          <div style={{ marginTop: '10px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '8px' }}>
              <span style={{ color: '#94a3b8' }}>Current Level:</span>
              <span style={{ fontWeight: '700', fontFamily: 'monospace', color: isSocSafe ? '#34d399' : '#f87171' }}>
                {socPercent}%
              </span>
            </div>
            {/* Range bar */}
            <div style={{ height: '10px', backgroundColor: '#0f172a', borderRadius: '5px', overflow: 'hidden', position: 'relative' }}>
              {/* Allowed band (10% to 90%) */}
              <div style={{ position: 'absolute', left: '10%', right: '10%', top: 0, bottom: 0, backgroundColor: 'rgba(16, 185, 129, 0.25)' }} />
              {/* Marker */}
              <div style={{
                position: 'absolute',
                left: `${Math.min(100, Math.max(0, soc * 100))}%`,
                top: 0,
                bottom: 0,
                width: '4px',
                backgroundColor: isSocSafe ? '#10b981' : '#ef4444',
                boxShadow: '0 0 6px rgba(16, 185, 129, 0.8)'
              }} />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: '#64748b', marginTop: '6px' }}>
              <span>0% Empty</span>
              <span>Min 10%</span>
              <span>Max 90%</span>
              <span>100% Full</span>
            </div>
          </div>
        </div>

        {/* Thermal Hard Limit */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">
              <Thermometer size={18} color="#ef4444" />
              Thermal Threshold (&lt; 45°C)
            </span>
            {isTempSafe ? (
              <span className="badge badge-online">NORMAL</span>
            ) : (
              <span className="badge badge-offline">OVERHEAT</span>
            )}
          </div>
          <div style={{ marginTop: '10px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '8px' }}>
              <span style={{ color: '#94a3b8' }}>Cell Temp:</span>
              <span style={{ fontWeight: '700', fontFamily: 'monospace', color: isTempSafe ? '#34d399' : '#f87171' }}>
                {temp.toFixed(1)} °C
              </span>
            </div>
            {/* Thermal Bar */}
            <div style={{ height: '10px', backgroundColor: '#0f172a', borderRadius: '5px', overflow: 'hidden', position: 'relative' }}>
              <div style={{
                height: '100%',
                width: `${Math.min(100, (temp / 60) * 100)}%`,
                backgroundColor: temp > 40 ? '#ef4444' : temp > 32 ? '#f59e0b' : '#3b82f6',
                borderRadius: '5px'
              }} />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: '#64748b', marginTop: '6px' }}>
              <span>Ambient 20°C</span>
              <span>Warning 40°C</span>
              <span>Trip 45°C</span>
            </div>
          </div>
        </div>

        {/* Inverter Capacity Limit */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">
              <Zap size={18} color="#38bdf8" />
              Inverter Envelope (±300 kW)
            </span>
            <span className="badge badge-online">CLIPPED</span>
          </div>
          <div style={{ marginTop: '10px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '8px' }}>
              <span style={{ color: '#94a3b8' }}>Actual Dispatch:</span>
              <span style={{ fontWeight: '700', fontFamily: 'monospace', color: '#38bdf8' }}>
                {executedKw.toFixed(1)} kW
              </span>
            </div>
            <div style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'flex', justifyContent: 'space-between' }}>
              <span>Proposed by Agent:</span>
              <span style={{ fontFamily: 'monospace' }}>{proposedKw.toFixed(1)} kW</span>
            </div>
            <div style={{ fontSize: '0.75rem', color: isPowerClamped ? '#f59e0b' : '#64748b', marginTop: '4px' }}>
              {isPowerClamped ? '⚡ Action clamped by inverter / SOC constraint' : '✓ Unclamped action accepted'}
            </div>
          </div>
        </div>
      </div>

      {/* Intervention Reasons Log */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">
            <AlertOctagon size={18} color="#f59e0b" />
            Active Step Shield Interventions
          </span>
          <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
            Historical Episode Interventions: {interventionRate}% of steps
          </span>
        </div>

        {reasons.length > 0 ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {reasons.map((r, i) => (
              <div
                key={i}
                style={{
                  padding: '10px 14px',
                  backgroundColor: '#0f172a',
                  borderLeft: '4px solid #f59e0b',
                  borderRadius: '4px',
                  fontSize: '0.85rem',
                  fontFamily: 'monospace',
                  color: '#fbbf24'
                }}
              >
                INTERVENTION [{i + 1}]: {r}
              </div>
            ))}
          </div>
        ) : (
          <div style={{
            padding: '16px',
            backgroundColor: '#0f172a',
            borderRadius: '6px',
            color: '#10b981',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            fontSize: '0.85rem'
          }}>
            <CheckCircle size={18} color="#10b981" />
            No safety interventions triggered in the current timestep. Proposed action is within physical envelopes.
          </div>
        )}
      </div>
    </div>
  );
}
