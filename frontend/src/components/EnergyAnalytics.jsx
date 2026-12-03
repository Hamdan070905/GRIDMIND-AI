import React, { useState } from 'react';
import { 
  ResponsiveContainer, 
  LineChart, 
  Line, 
  AreaChart, 
  Area, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  Tooltip, 
  Legend, 
  CartesianGrid 
} from 'recharts';

export default function EnergyAnalytics({ history = [] }) {
  const [windowSize, setWindowSize] = useState('all');

  const filteredData = windowSize === 'all' 
    ? history 
    : history.slice(-Number(windowSize));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Chart Window Filter Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2 style={{ fontSize: '1.1rem', fontWeight: '700', color: '#f8fafc' }}>
          TIME-SERIES TELEMETRY & DISPATCH ANALYTICS
        </h2>
        <div style={{ display: 'flex', gap: '8px' }}>
          {[
            { label: 'Last 24h', val: '24' },
            { label: 'Last 48h', val: '48' },
            { label: 'Full Run (168h)', val: 'all' }
          ].map((item) => (
            <button
              key={item.val}
              className={`btn ${windowSize === item.val ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setWindowSize(item.val)}
              style={{ padding: '6px 12px', fontSize: '0.75rem' }}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Chart 1: Power Balance & Net Load */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">Power Balance: Demand vs Renewable Generation</span>
          <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>Unit: Kilowatts (kW)</span>
        </div>
        <div style={{ height: '300px', width: '100%' }}>
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={filteredData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
              <defs>
                <linearGradient id="anaDemand" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3}/>
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="anaSolar" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.4}/>
                  <stop offset="95%" stopColor="#f59e0b" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="anaWind" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.3}/>
                  <stop offset="95%" stopColor="#06b6d4" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="t" stroke="#64748b" fontSize={11} tickFormatter={(t) => `t=${t}`} />
              <YAxis stroke="#64748b" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
              <Legend wrapperStyle={{ paddingTop: '10px', fontSize: '0.8rem' }} />
              <Area type="monotone" dataKey="demand_kw" name="Demand (kW)" stroke="#3b82f6" fillOpacity={1} fill="url(#anaDemand)" />
              <Area type="monotone" dataKey="solar_kw" name="Solar (kW)" stroke="#f59e0b" fillOpacity={1} fill="url(#anaSolar)" />
              <Area type="monotone" dataKey="wind_kw" name="Wind (kW)" stroke="#06b6d4" fillOpacity={1} fill="url(#anaWind)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 2: Battery SOC & Cell Temperature */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">Battery Storage Dynamics: State of Charge & Cell Temperature</span>
          <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>SOC (%) & Temp (°C)</span>
        </div>
        <div style={{ height: '280px', width: '100%' }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={filteredData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="t" stroke="#64748b" fontSize={11} tickFormatter={(t) => `t=${t}`} />
              <YAxis yAxisId="left" stroke="#10b981" fontSize={11} domain={[0, 100]} />
              <YAxis yAxisId="right" orientation="right" stroke="#f43f5e" fontSize={11} domain={[15, 55]} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
              <Legend wrapperStyle={{ paddingTop: '10px', fontSize: '0.8rem' }} />
              <Line yAxisId="left" type="monotone" dataKey={(d) => +(d.soc * 100).toFixed(1)} name="SOC (%)" stroke="#10b981" strokeWidth={2} dot={false} />
              <Line yAxisId="right" type="monotone" dataKey="batt_temp" name="Battery Temp (°C)" stroke="#f43f5e" strokeWidth={1.8} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 3: Grid Import / Export Flow */}
      <div className="card-panel">
        <div className="card-panel-header">
          <span className="card-title">Interconnection Grid Exchange</span>
          <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>Import (+kW) / Export (-kW)</span>
        </div>
        <div style={{ height: '280px', width: '100%' }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={filteredData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="t" stroke="#64748b" fontSize={11} tickFormatter={(t) => `t=${t}`} />
              <YAxis stroke="#64748b" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
              <Legend wrapperStyle={{ paddingTop: '10px', fontSize: '0.8rem' }} />
              <Bar dataKey="import_kw" name="Grid Import (kW)" fill="#ef4444" radius={[3, 3, 0, 0]} />
              <Bar dataKey="export_kw" name="Grid Export (kW)" fill="#10b981" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
