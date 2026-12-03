import React from 'react';
import { Activity, ShieldCheck, ShieldAlert, Clock, Sparkles } from 'lucide-react';

export default function TopBar({ 
  backendOnline, 
  status, 
  currentStep, 
  maxSteps = 168, 
  seed = 0, 
  useSafety = true 
}) {
  const getStatusBadge = () => {
    switch (status) {
      case 'running':
        return <span className="badge badge-running">● RUNNING</span>;
      case 'paused':
        return <span className="badge badge-paused">❚❚ PAUSED</span>;
      case 'finished':
        return <span className="badge badge-finished">✔ FINISHED (168h)</span>;
      case 'stopped':
        return <span className="badge badge-offline">■ STOPPED</span>;
      case 'idle':
      default:
        return <span className="badge badge-idle">○ IDLE</span>;
    }
  };

  const progressPercent = Math.min(100, Math.round((currentStep / maxSteps) * 100));

  return (
    <header style={{
      height: '64px',
      backgroundColor: 'var(--bg-secondary)',
      borderBottom: '1px solid var(--border-color)',
      padding: '0 24px',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      userSelect: 'none'
    }}>
      {/* Left: Backend status & Sim state */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {backendOnline ? (
            <span className="badge badge-online">
              <span style={{ fontSize: '8px' }}>●</span> API ONLINE
            </span>
          ) : (
            <span className="badge badge-offline">
              <span style={{ fontSize: '8px' }}>●</span> BACKEND DISCONNECTED
            </span>
          )}
        </div>

        <div style={{ height: '18px', width: '1px', backgroundColor: 'var(--border-color)' }} />

        <div>
          {getStatusBadge()}
        </div>
      </div>

      {/* Center: Simulation Step Timeline */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#94a3b8', fontSize: '0.85rem' }}>
          <Clock size={16} />
          <span>Simulation Step:</span>
          <span style={{ color: '#f8fafc', fontWeight: '700', fontFamily: 'monospace' }}>
            {currentStep} / {maxSteps} hrs
          </span>
        </div>

        {/* Mini progress bar */}
        <div style={{
          width: '120px',
          height: '6px',
          backgroundColor: '#1e293b',
          borderRadius: '3px',
          overflow: 'hidden'
        }}>
          <div style={{
            height: '100%',
            width: `${progressPercent}%`,
            backgroundColor: '#06b6d4',
            transition: 'width 0.3s ease'
          }} />
        </div>
      </div>

      {/* Right: Controller & Safety Status */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '6px',
          padding: '4px 10px',
          borderRadius: '4px',
          backgroundColor: '#0f172a',
          border: '1px solid var(--border-color)',
          fontSize: '0.8rem',
          color: '#cbd5e1'
        }}>
          <Sparkles size={14} color="#38bdf8" />
          <span>Active Controller:</span>
          <strong style={{ color: '#38bdf8', fontFamily: 'monospace' }}>RuleBasedController</strong>
        </div>

        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '6px',
          padding: '4px 10px',
          borderRadius: '4px',
          backgroundColor: '#0f172a',
          border: '1px solid var(--border-color)',
          fontSize: '0.8rem'
        }}>
          {useSafety ? (
            <>
              <ShieldCheck size={14} color="#10b981" />
              <span style={{ color: '#34d399', fontWeight: '600' }}>Shield Active</span>
            </>
          ) : (
            <>
              <ShieldAlert size={14} color="#ef4444" />
              <span style={{ color: '#f87171', fontWeight: '600' }}>Shield Bypassed</span>
            </>
          )}
        </div>

        <div style={{
          padding: '4px 8px',
          borderRadius: '4px',
          backgroundColor: '#0f172a',
          border: '1px solid var(--border-color)',
          fontSize: '0.75rem',
          fontFamily: 'monospace',
          color: '#94a3b8'
        }}>
          Seed: {seed}
        </div>
      </div>
    </header>
  );
}
