import React from 'react';
import { Cpu, CheckCircle2, FileCode, Layers, Info } from 'lucide-react';

export default function AIModelsView() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* System Integrity & Transparency Notice */}
      <div style={{
        padding: '16px 20px',
        backgroundColor: '#0f172a',
        border: '1px solid #1e3a8a',
        borderRadius: '8px',
        display: 'flex',
        alignItems: 'flex-start',
        gap: '14px'
      }}>
        <Info size={24} color="#38bdf8" style={{ marginTop: '2px', flexShrink: 0 }} />
        <div>
          <div style={{ fontSize: '0.95rem', fontWeight: '700', color: '#f8fafc' }}>
            System Architecture Transparency & Dual-Mode Status
          </div>
          <div style={{ fontSize: '0.85rem', color: '#94a3b8', marginTop: '4px', lineHeight: '1.5' }}>
            The active live web service running at <code style={{ color: '#38bdf8' }}>backend/app/main.py</code> operates with the deterministic <strong>RuleBasedController</strong> and <strong>Safety Shield</strong>. Deep Reinforcement Learning models (PPO) and Gradient Boosted forecasters (XGBoost) were trained and evaluated offline across Phases 5b & 6 (producing 200 nominal and 210 stress episodes). Below are the verified models and architectures.
          </div>
        </div>
      </div>

      {/* Model Spec Cards */}
      <div className="grid-2">
        {/* Active Live Controller */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">
              <Cpu size={18} color="#06b6d4" />
              Active Controller: RuleBasedController
            </span>
            <span className="badge badge-running">LIVE EXECUTION</span>
          </div>

          <table className="data-table">
            <tbody>
              <tr>
                <td style={{ color: '#94a3b8' }}>Implementation</td>
                <td style={{ color: '#f8fafc' }}>backend/rl/baseline.py</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Policy Strategy</td>
                <td style={{ color: '#34d399' }}>Heuristic Peak Shaving & Excess PV Absorption</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Safety Layer</td>
                <td style={{ color: '#34d399' }}>Enabled (Enforces SOC [0.10, 0.90], 45°C limit)</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Decision Latency</td>
                <td style={{ color: '#f8fafc' }}>&lt; 0.5 ms per timestep</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Invocation Signature</td>
                <td style={{ color: '#cbd5e1' }}><code>act(env)</code> with state inspection</td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Offline Trained PPO Architecture */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">
              <Layers size={18} color="#8b5cf6" />
              Offline Trained RL Agent: PPO
            </span>
            <span className="badge badge-finished">PHASE 6 STAGE 4 VERIFIED</span>
          </div>

          <table className="data-table">
            <tbody>
              <tr>
                <td style={{ color: '#94a3b8' }}>Algorithm</td>
                <td style={{ color: '#f8fafc' }}>Proximal Policy Optimization (SB3)</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Trained Checkpoints</td>
                <td style={{ color: '#c084fc' }}>Seeds 41, 42, 43 (1,000,000 steps each)</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Feature Ingestion</td>
                <td style={{ color: '#cbd5e1' }}>Observation vector + 24-hr XGBoost forecast</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Evaluation Rigor</td>
                <td style={{ color: '#f8fafc' }}>20 test seeds (100–119) with paired t-test</td>
              </tr>
              <tr>
                <td style={{ color: '#94a3b8' }}>Zero-Violation Record</td>
                <td style={{ color: '#10b981' }}>0.00% safety violations across all 200 runs</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* XGBoost Multi-Target Forecaster Specifications */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">
            <FileCode size={18} color="#f59e0b" />
            Offline Forecaster: XGBoost Multi-Horizon
          </span>
          <span className="badge badge-online">MODEL ARTIFACTS VERIFIED</span>
        </div>

        <div className="grid-3" style={{ marginTop: '10px' }}>
          <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
            <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>SOLAR FORECASTING</div>
            <div style={{ fontSize: '1.1rem', fontWeight: '700', color: '#f59e0b', fontFamily: 'monospace', marginTop: '4px' }}>
              XGBRegressor
            </div>
            <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
              Inputs: Irradiance, hour, cloud cover
            </div>
          </div>

          <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
            <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>WIND FORECASTING</div>
            <div style={{ fontSize: '1.1rem', fontWeight: '700', color: '#06b6d4', fontFamily: 'monospace', marginTop: '4px' }}>
              XGBRegressor
            </div>
            <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
              Inputs: Wind speed, gust, pressure
            </div>
          </div>

          <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
            <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>LOAD DEMAND FORECASTING</div>
            <div style={{ fontSize: '1.1rem', fontWeight: '700', color: '#3b82f6', fontFamily: 'monospace', marginTop: '4px' }}>
              XGBRegressor
            </div>
            <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
              Inputs: Day of week, temperature, historical lag
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
