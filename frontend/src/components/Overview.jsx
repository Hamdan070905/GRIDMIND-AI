import React from 'react';
import { 
  Battery, 
  Sun, 
  Wind, 
  Zap, 
  ArrowDownLeft, 
  ArrowUpRight, 
  DollarSign, 
  ShieldCheck, 
  AlertTriangle 
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip
} from 'recharts';

export default function Overview({ telemetry, summary, history }) {
  const soc = telemetry ? (telemetry.soc * 100).toFixed(1) : '50.0';
  const solarKw = telemetry ? telemetry.solar_kw.toFixed(1) : '0.0';
  const windKw = telemetry ? telemetry.wind_kw.toFixed(1) : '0.0';
  const demandKw = telemetry ? telemetry.demand_kw.toFixed(1) : '0.0';
  const executedKw = telemetry ? telemetry.executed_kw.toFixed(1) : '0.0';
  const importKw = telemetry ? telemetry.import_kw.toFixed(1) : '0.0';
  const exportKw = telemetry ? telemetry.export_kw.toFixed(1) : '0.0';
  const price = telemetry ? (telemetry.price * 100).toFixed(2) : '0.00';
  const temp = telemetry ? telemetry.batt_temp.toFixed(1) : '25.0';

  const totalCost = summary ? summary.cost_usd.toFixed(2) : '0.00';
  const importCost = summary ? summary.import_cost_usd.toFixed(2) : '0.00';
  const degradationCost = summary ? summary.battery_degradation_usd.toFixed(2) : '0.00';
  const renewableGen = summary ? summary.renewable_gen_kwh.toFixed(1) : '0.0';
  const selfConsumption = summary ? summary.self_consumption_kwh.toFixed(1) : '0.0';
  const violationRate = summary ? (summary.violation_rate * 100).toFixed(2) : '0.00';
  const interventionRate = summary ? (summary.intervention_rate * 100).toFixed(1) : '0.0';

  // Battery status label
  const batteryMode = Number(executedKw) > 0.1 
    ? `Discharging (${executedKw} kW)` 
    : Number(executedKw) < -0.1 
      ? `Charging (${Math.abs(Number(executedKw)).toFixed(1)} kW)` 
      : 'Standby';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* KPI Cards Row */}
      <div className="grid-4">
        {/* Battery SOC */}
        <div className="metric-card emerald">
          <div className="metric-label">
            <span>Battery State of Charge</span>
            <Battery size={18} color="#10b981" />
          </div>
          <div className="metric-value" style={{ color: '#34d399' }}>
            {soc}%
          </div>
          <div className="metric-sub">
            {batteryMode} • {temp}°C
          </div>
        </div>

        {/* Renewable Generation */}
        <div className="metric-card amber">
          <div className="metric-label">
            <span>Renewable Output</span>
            <div style={{ display: 'flex', gap: '4px' }}>
              <Sun size={16} color="#f59e0b" />
              <Wind size={16} color="#38bdf8" />
            </div>
          </div>
          <div className="metric-value" style={{ color: '#fbbf24' }}>
            {(Number(solarKw) + Number(windKw)).toFixed(1)} <span style={{ fontSize: '1rem', color: '#94a3b8' }}>kW</span>
          </div>
          <div className="metric-sub">
            Solar: {solarKw} kW | Wind: {windKw} kW
          </div>
        </div>

        {/* Facility Net Load */}
        <div className="metric-card blue">
          <div className="metric-label">
            <span>Facility Demand</span>
            <Zap size={18} color="#3b82f6" />
          </div>
          <div className="metric-value" style={{ color: '#60a5fa' }}>
            {demandKw} <span style={{ fontSize: '1rem', color: '#94a3b8' }}>kW</span>
          </div>
          <div className="metric-sub">
            Electricity Tariff: {price} ¢/kWh
          </div>
        </div>

        {/* Grid Exchange */}
        <div className="metric-card purple">
          <div className="metric-label">
            <span>Grid Power Flow</span>
            {Number(importKw) > 0 ? <ArrowDownLeft size={18} color="#ef4444" /> : <ArrowUpRight size={18} color="#10b981" />}
          </div>
          <div className="metric-value" style={{ color: Number(importKw) > 0 ? '#f87171' : '#34d399' }}>
            {Number(importKw) > 0 ? `+${importKw}` : `-${exportKw}`} <span style={{ fontSize: '1rem', color: '#94a3b8' }}>kW</span>
          </div>
          <div className="metric-sub">
            {Number(importKw) > 0 ? 'Importing from Grid' : Number(exportKw) > 0 ? 'Exporting to Grid' : 'Zero Net Exchange'}
          </div>
        </div>
      </div>

      {/* Second Row: Live Telemetry Sparkline & Cost Breakdown */}
      <div className="grid-2">
        {/* Real-time Power Balance Sparkline */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">Live Power Trajectory (Last 24 Hours)</span>
            <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>kW vs. Time Step</span>
          </div>
          <div style={{ height: '240px', width: '100%' }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={history.slice(-24)} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorDemand" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4}/>
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                  </linearGradient>
                  <linearGradient id="colorRenewable" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.4}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <XAxis dataKey="t" stroke="#475569" fontSize={11} tickFormatter={(val) => `t=${val}`} />
                <YAxis stroke="#475569" fontSize={11} />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '6px' }}
                  labelStyle={{ color: '#cbd5e1' }}
                />
                <Area type="monotone" dataKey="demand_kw" name="Demand (kW)" stroke="#3b82f6" fillOpacity={1} fill="url(#colorDemand)" />
                <Area type="monotone" dataKey="renewable_kw" name="Renewables (kW)" stroke="#10b981" fillOpacity={1} fill="url(#colorRenewable)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <div style={{ display: 'flex', justifyContent: 'center', gap: '20px', marginTop: '10px', fontSize: '0.75rem' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span style={{ width: '10px', height: '10px', backgroundColor: '#3b82f6', borderRadius: '2px' }} />
              Facility Demand
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span style={{ width: '10px', height: '10px', backgroundColor: '#10b981', borderRadius: '2px' }} />
              Solar + Wind Generation
            </span>
          </div>
        </div>

        {/* Cumulative Microgrid Performance Summary */}
        <div className="card-panel">
          <div className="card-panel-header">
            <span className="card-title">Cumulative Performance Metrics</span>
            <span className="badge badge-online">EPISODE TOTALS</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '16px' }}>
            <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
              <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>NET OPERATING COST</div>
              <div style={{ fontSize: '1.4rem', fontWeight: '700', color: '#f8fafc', fontFamily: 'monospace', marginTop: '4px' }}>
                ${totalCost}
              </div>
              <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
                Grid Import: ${importCost}
              </div>
            </div>

            <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
              <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>RENEWABLE SELF-CONSUMED</div>
              <div style={{ fontSize: '1.4rem', fontWeight: '700', color: '#10b981', fontFamily: 'monospace', marginTop: '4px' }}>
                {selfConsumption} <span style={{ fontSize: '0.8rem' }}>kWh</span>
              </div>
              <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
                Total Generated: {renewableGen} kWh
              </div>
            </div>

            <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
              <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>SAFETY VIOLATION RATE</div>
              <div style={{ fontSize: '1.4rem', fontWeight: '700', color: Number(violationRate) > 0 ? '#ef4444' : '#10b981', fontFamily: 'monospace', marginTop: '4px' }}>
                {violationRate}%
              </div>
              <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
                Hard safety boundary breaches
              </div>
            </div>

            <div style={{ padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
              <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>BATTERY DEGRADATION</div>
              <div style={{ fontSize: '1.4rem', fontWeight: '700', color: '#f59e0b', fontFamily: 'monospace', marginTop: '4px' }}>
                ${degradationCost}
              </div>
              <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
                Intervention Rate: {interventionRate}%
              </div>
            </div>
          </div>

          <div style={{ marginTop: '16px', padding: '10px 14px', background: '#111827', borderRadius: '6px', border: '1px solid #1e293b', fontSize: '0.8rem', color: '#94a3b8', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span>Active Environmental Seed:</span>
            <span style={{ color: '#38bdf8', fontFamily: 'monospace', fontWeight: '600' }}>Seed {telemetry ? telemetry.t !== undefined ? '(Locked)' : 'Default' : 0}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
