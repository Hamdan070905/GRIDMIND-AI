import React from 'react';
import { 
  LayoutDashboard, 
  Box, 
  PlayCircle, 
  LineChart, 
  ShieldAlert, 
  Cpu, 
  History 
} from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab }) {
  const navItems = [
    { id: 'overview', label: 'System Overview', icon: LayoutDashboard },
    { id: 'twin', label: '3D Digital Twin', icon: Box },
    { id: 'control', label: 'Simulation Control', icon: PlayCircle },
    { id: 'analytics', label: 'Energy Analytics', icon: LineChart },
    { id: 'safety', label: 'Safety Monitor', icon: ShieldAlert },
    { id: 'ai', label: 'AI Architecture', icon: Cpu },
    { id: 'history', label: 'Session Runs', icon: History }
  ];

  return (
    <aside style={{
      width: '260px',
      backgroundColor: 'var(--bg-secondary)',
      borderRight: '1px solid var(--border-color)',
      display: 'flex',
      flexDirection: 'column',
      userSelect: 'none'
    }}>
      {/* Brand Header */}
      <div style={{
        padding: '24px 20px',
        borderBottom: '1px solid var(--border-color)',
        display: 'flex',
        alignItems: 'center',
        gap: '12px'
      }}>
        <div style={{
          width: '36px',
          height: '36px',
          borderRadius: '8px',
          background: 'linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#ffffff',
          fontWeight: '900',
          fontSize: '1.2rem',
          boxShadow: '0 0 15px rgba(6, 182, 212, 0.4)'
        }}>
          G
        </div>
        <div>
          <div style={{ fontWeight: '800', fontSize: '1.05rem', letterSpacing: '0.05em', color: '#f8fafc' }}>
            GRIDMIND <span style={{ color: '#06b6d4' }}>AI</span>
          </div>
          <div style={{ fontSize: '0.7rem', color: '#94a3b8', letterSpacing: '0.04em' }}>
            MICROGRID EMS V2.0
          </div>
        </div>
      </div>

      {/* Navigation Links */}
      <nav style={{ flex: 1, padding: '16px 12px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '12px',
                width: '100%',
                padding: '10px 14px',
                borderRadius: '6px',
                border: 'none',
                background: isActive ? 'rgba(6, 182, 212, 0.12)' : 'transparent',
                color: isActive ? '#38bdf8' : '#94a3b8',
                fontWeight: isActive ? '600' : '500',
                fontSize: '0.85rem',
                cursor: 'pointer',
                textAlign: 'left',
                transition: 'all 0.15s ease',
                outline: 'none',
                borderLeft: isActive ? '3px solid #06b6d4' : '3px solid transparent'
              }}
              onMouseEnter={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = 'rgba(255, 255, 255, 0.04)';
                  e.currentTarget.style.color = '#f1f5f9';
                }
              }}
              onMouseLeave={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = 'transparent';
                  e.currentTarget.style.color = '#94a3b8';
                }
              }}
            >
              <Icon size={18} strokeWidth={isActive ? 2.2 : 1.8} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Substation System Specs Tag */}
      <div style={{
        padding: '16px',
        margin: '12px',
        backgroundColor: '#0f172a',
        borderRadius: '6px',
        border: '1px solid var(--border-color)',
        fontSize: '0.75rem',
        color: '#64748b'
      }}>
        <div style={{ fontWeight: '600', color: '#cbd5e1', marginBottom: '6px' }}>MICROGRID SPEC</div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
          <span>Storage:</span> <span style={{ color: '#94a3b8', fontFamily: 'monospace' }}>500 kWh LFP</span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
          <span>Inverter:</span> <span style={{ color: '#94a3b8', fontFamily: 'monospace' }}>300 kW</span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span>Horizon:</span> <span style={{ color: '#94a3b8', fontFamily: 'monospace' }}>168 h (1 Wk)</span>
        </div>
      </div>
    </aside>
  );
}
