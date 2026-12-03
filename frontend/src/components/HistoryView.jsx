import React from 'react';
import { History, CheckCircle, Database } from 'lucide-react';

export default function HistoryView({ runSessions = [] }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Informational header */}
      <div style={{
        padding: '16px 20px',
        backgroundColor: '#0f172a',
        border: '1px solid #1e293b',
        borderRadius: '8px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <Database size={22} color="#06b6d4" />
          <div>
            <div style={{ fontSize: '0.95rem', fontWeight: '700', color: '#f8fafc' }}>
              Client Session Run History
            </div>
            <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '2px' }}>
              Note: The active FastAPI backend (<code>backend/app/main.py</code>) manages simulations in-memory; completed runs during this browser session are cataloged below.
            </div>
          </div>
        </div>
        <div className="badge badge-online">
          {runSessions.length} RUNS RECORDED
        </div>
      </div>

      {/* Runs Table */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">
            <History size={18} color="#06b6d4" />
            Session Simulation History
          </span>
        </div>

        {runSessions.length > 0 ? (
          <table className="data-table">
            <thead>
              <tr>
                <th>Run #</th>
                <th>Timestamp</th>
                <th>Seed</th>
                <th>Steps Completed</th>
                <th>Total Cost</th>
                <th>Renewable Gen</th>
                <th>Self Consumption</th>
                <th>Violations</th>
              </tr>
            </thead>
            <tbody>
              {runSessions.map((run, i) => (
                <tr key={i}>
                  <td style={{ color: '#38bdf8' }}>#{i + 1}</td>
                  <td style={{ color: '#94a3b8' }}>{run.timestamp}</td>
                  <td style={{ color: '#f8fafc' }}>Seed {run.seed}</td>
                  <td style={{ color: '#f8fafc' }}>{run.steps} / 168</td>
                  <td style={{ color: '#f8fafc' }}>${run.cost.toFixed(2)}</td>
                  <td style={{ color: '#10b981' }}>{run.renewableGen.toFixed(1)} kWh</td>
                  <td style={{ color: '#10b981' }}>{run.selfConsumption.toFixed(1)} kWh</td>
                  <td style={{ color: run.violations > 0 ? '#ef4444' : '#10b981' }}>
                    {run.violations.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div style={{ textAlign: 'center', padding: '40px 20px', color: '#64748b' }}>
            <History size={36} style={{ margin: '0 auto 12px auto', opacity: 0.4 }} />
            <p style={{ fontSize: '0.9rem' }}>No simulation runs recorded yet in this session.</p>
            <p style={{ fontSize: '0.75rem', marginTop: '4px' }}>
              Start a simulation run from the Simulation Control tab and let it execute or complete to populate session history.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
