import React, { useState } from 'react';
import { 
  Play, 
  Pause, 
  RotateCcw, 
  Square, 
  StepForward, 
  Sliders, 
  CloudLightning, 
  Shield 
} from 'lucide-react';

export default function SimulationControl({
  status,
  seed,
  setSeed,
  useSafety,
  setUseSafety,
  onStart,
  onPause,
  onResume,
  onStop,
  onReset,
  onStep,
  scenarios = [],
  onApplyScenario
}) {
  const [selectedScenario, setSelectedScenario] = useState('');
  const [scenarioDuration, setScenarioDuration] = useState(12);
  const [isApplying, setIsApplying] = useState(false);
  const [scenarioSuccess, setScenarioSuccess] = useState(null);

  const isRunning = status === 'running';
  const isPaused = status === 'paused';
  const isIdle = status === 'idle' || status === 'stopped' || status === 'finished';

  const handleApply = async () => {
    if (!selectedScenario) return;
    setIsApplying(true);
    setScenarioSuccess(null);
    try {
      await onApplyScenario(selectedScenario, scenarioDuration);
      setScenarioSuccess(`Injected "${selectedScenario}" for ${scenarioDuration}h`);
      setTimeout(() => setScenarioSuccess(null), 4000);
    } catch (err) {
      setScenarioSuccess(`Error: ${err.message}`);
    } finally {
      setIsApplying(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Primary Lifecycle Controls */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">
            <Sliders size={18} color="#06b6d4" />
            Execution Controls
          </span>
          <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
            500 ms Step Rate Poller
          </span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'center' }}>
          {isIdle && (
            <button className="btn btn-primary" onClick={onStart}>
              <Play size={16} /> Start Simulation
            </button>
          )}

          {isRunning && (
            <button className="btn btn-warning" onClick={onPause}>
              <Pause size={16} /> Pause
            </button>
          )}

          {isPaused && (
            <button className="btn btn-success" onClick={onResume}>
              <Play size={16} /> Resume
            </button>
          )}

          {(isRunning || isPaused) && (
            <button className="btn btn-danger" onClick={onStop}>
              <Square size={16} /> Stop
            </button>
          )}

          <button className="btn btn-secondary" onClick={onReset}>
            <RotateCcw size={16} /> Reset
          </button>

          <button className="btn btn-secondary" onClick={onStep} disabled={isRunning}>
            <StepForward size={16} /> Step (1h)
          </button>
        </div>

        {/* Configuration Parameters */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px', marginTop: '24px', paddingTop: '20px', borderTop: '1px solid var(--border-subtle)' }}>
          {/* Seed Input */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '0.75rem', fontWeight: '600', color: '#94a3b8', textTransform: 'uppercase' }}>
              Simulation Seed
            </label>
            <input
              type="number"
              className="input-field"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              disabled={isRunning || isPaused}
              min="0"
              placeholder="e.g. 0, 42, 100"
            />
            <span style={{ fontSize: '0.7rem', color: '#64748b' }}>
              Determines profile generation and weather draw
            </span>
          </div>

          {/* Safety Shield Switch */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '0.75rem', fontWeight: '600', color: '#94a3b8', textTransform: 'uppercase' }}>
              Safety Shield Filter
            </label>
            <div style={{ display: 'flex', alignItems: 'center', height: '36px' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: '10px', cursor: (isRunning || isPaused) ? 'not-allowed' : 'pointer' }}>
                <input
                  type="checkbox"
                  checked={useSafety}
                  onChange={(e) => setUseSafety(e.target.checked)}
                  disabled={isRunning || isPaused}
                  style={{ width: '18px', height: '18px', cursor: 'pointer', accentColor: '#10b981' }}
                />
                <span style={{ fontSize: '0.85rem', color: useSafety ? '#34d399' : '#f87171', fontWeight: '600' }}>
                  {useSafety ? 'Safety Shield Enabled' : 'Safety Shield Disabled'}
                </span>
              </label>
            </div>
            <span style={{ fontSize: '0.7rem', color: '#64748b' }}>
              Enforces SOC bounds [0.10, 0.90] and thermal limits
            </span>
          </div>
        </div>
      </div>

      {/* Stress & Weather Scenarios Injection */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">
            <CloudLightning size={18} color="#f59e0b" />
            Dynamic Scenario Injection
          </span>
          <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
            Available Scenarios: {scenarios.length}
          </span>
        </div>

        <p style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '16px' }}>
          Inject pre-configured microgrid stress events into the live environment. The simulation modifies the active profile multipliers for the specified duration.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px', alignItems: 'flex-end' }}>
          {/* Scenario Select */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '0.75rem', fontWeight: '600', color: '#94a3b8', textTransform: 'uppercase' }}>
              Select Scenario
            </label>
            <select
              className="input-field"
              value={selectedScenario}
              onChange={(e) => setSelectedScenario(e.target.value)}
              style={{ cursor: 'pointer' }}
            >
              <option value="">-- Choose Scenario --</option>
              {scenarios.map((sc) => (
                <option key={sc} value={sc}>
                  {sc.replace(/_/g, ' ').toUpperCase()}
                </option>
              ))}
            </select>
          </div>

          {/* Duration Steps */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '0.75rem', fontWeight: '600', color: '#94a3b8', textTransform: 'uppercase' }}>
              Duration (Steps / Hours)
            </label>
            <input
              type="number"
              className="input-field"
              value={scenarioDuration}
              onChange={(e) => setScenarioDuration(Math.max(1, Math.min(72, Number(e.target.value))))}
              min="1"
              max="72"
            />
          </div>

          {/* Inject Button */}
          <div>
            <button
              className="btn btn-warning"
              onClick={handleApply}
              disabled={!selectedScenario || isApplying}
              style={{ width: '100%', height: '36px' }}
            >
              {isApplying ? 'Injecting...' : 'Inject Event'}
            </button>
          </div>
        </div>

        {scenarioSuccess && (
          <div style={{
            marginTop: '16px',
            padding: '10px 14px',
            backgroundColor: 'rgba(16, 185, 129, 0.1)',
            border: '1px solid rgba(16, 185, 129, 0.3)',
            borderRadius: '6px',
            color: '#34d399',
            fontSize: '0.8rem',
            fontFamily: 'monospace'
          }}>
            ✓ {scenarioSuccess}
          </div>
        )}
      </div>
    </div>
  );
}
