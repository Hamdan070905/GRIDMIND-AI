import React, { useState, useEffect, useRef } from 'react';
import { api } from './api';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import Overview from './components/Overview';
import Microgrid3D from './components/Microgrid3D';
import SimulationControl from './components/SimulationControl';
import EnergyAnalytics from './components/EnergyAnalytics';
import SafetyMonitor from './components/SafetyMonitor';
import AIModelsView from './components/AIModelsView';
import HistoryView from './components/HistoryView';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [backendOnline, setBackendOnline] = useState(false);
  const [simStatus, setSimStatus] = useState('idle'); // idle, running, paused, finished, stopped
  const [currentStep, setCurrentStep] = useState(0);
  const [telemetry, setTelemetry] = useState(null);
  const [summary, setSummary] = useState(null);
  const [seed, setSeed] = useState(0);
  const [useSafety, setUseSafety] = useState(true);
  const [scenarios, setScenarios] = useState([]);
  
  // History buffer for time-series charts
  const [telemetryHistory, setTelemetryHistory] = useState([]);
  // Session run history
  const [runSessions, setRunSessions] = useState([]);

  const isRunningRef = useRef(false);
  isRunningRef.current = simStatus === 'running';

  // 1. Initial Health & Status Check & Scenarios
  useEffect(() => {
    let isMounted = true;

    async function checkBackend() {
      try {
        await api.getHealth();
        if (!isMounted) return;
        setBackendOnline(true);

        const statusRes = await api.getStatus();
        if (statusRes) {
          setSimStatus(statusRes.status || 'idle');
          setCurrentStep(statusRes.t || 0);
          if (statusRes.last) {
            setTelemetry(statusRes.last);
            setTelemetryHistory((prev) => {
              if (prev.length === 0 || prev[prev.length - 1].t !== statusRes.last.t) {
                return [...prev, {
                  t: statusRes.last.t,
                  demand_kw: statusRes.last.demand_kw,
                  solar_kw: statusRes.last.solar_kw,
                  wind_kw: statusRes.last.wind_kw,
                  renewable_kw: statusRes.last.solar_kw + statusRes.last.wind_kw,
                  soc: statusRes.last.soc,
                  batt_temp: statusRes.last.batt_temp,
                  import_kw: statusRes.last.import_kw,
                  export_kw: statusRes.last.export_kw,
                  price: statusRes.last.price
                }];
              }
              return prev;
            });
          }
          if (statusRes.summary) {
            setSummary(statusRes.summary);
          }
        }

        const scenRes = await api.getScenarios();
        if (scenRes && scenRes.scenarios) {
          setScenarios(scenRes.scenarios);
        }
      } catch (err) {
        if (!isMounted) return;
        setBackendOnline(false);
      }
    }

    checkBackend();
    const healthInterval = setInterval(checkBackend, 5000);
    return () => {
      isMounted = false;
      clearInterval(healthInterval);
    };
  }, []);

  // 2. High-frequency Polling Loop when simulation is 'running'
  useEffect(() => {
    if (simStatus !== 'running') return;

    let timerId = null;
    let isActive = true;

    async function doStep() {
      if (!isActive || !isRunningRef.current) return;
      try {
        const stepRes = await api.stepSimulation();
        if (!isActive) return;

        if (stepRes.done || stepRes.telemetry?.t >= 168) {
          setSimStatus('finished');
          if (stepRes.telemetry) {
            setTelemetry(stepRes.telemetry);
            setCurrentStep(stepRes.telemetry.t);
          }
          if (stepRes.summary) {
            setSummary(stepRes.summary);
            // Record run session
            setRunSessions((prev) => [
              {
                timestamp: new Date().toLocaleTimeString(),
                seed,
                steps: stepRes.telemetry ? stepRes.telemetry.t : 168,
                cost: stepRes.summary.cost_usd || 0,
                renewableGen: stepRes.summary.renewable_gen_kwh || 0,
                selfConsumption: stepRes.summary.self_consumption_kwh || 0,
                violations: (stepRes.summary.violation_rate || 0) * 100
              },
              ...prev
            ]);
          }
          return;
        }

        if (stepRes.telemetry) {
          const tel = stepRes.telemetry;
          setTelemetry(tel);
          setCurrentStep(tel.t);
          setTelemetryHistory((prev) => [
            ...prev,
            {
              t: tel.t,
              demand_kw: tel.demand_kw,
              solar_kw: tel.solar_kw,
              wind_kw: tel.wind_kw,
              renewable_kw: tel.solar_kw + tel.wind_kw,
              soc: tel.soc,
              batt_temp: tel.batt_temp,
              import_kw: tel.import_kw,
              export_kw: tel.export_kw,
              price: tel.price
            }
          ]);
        }

        if (stepRes.summary) {
          setSummary(stepRes.summary);
        }

        // Schedule next step in 500ms
        timerId = setTimeout(doStep, 500);
      } catch (err) {
        console.error('Simulation step error:', err);
        setSimStatus('stopped');
      }
    }

    timerId = setTimeout(doStep, 500);

    return () => {
      isActive = false;
      if (timerId) clearTimeout(timerId);
    };
  }, [simStatus, seed]);

  // Lifecycle Action Handlers
  const handleStart = async () => {
    try {
      setTelemetryHistory([]);
      const res = await api.startSimulation(seed, useSafety);
      setSimStatus('running');
      setCurrentStep(0);
      if (res.initial_obs && res.initial_obs.t !== undefined) {
        setCurrentStep(res.initial_obs.t);
      }
    } catch (err) {
      alert(`Start failed: ${err.message}`);
    }
  };

  const handlePause = async () => {
    try {
      await api.pauseSimulation();
      setSimStatus('paused');
    } catch (err) {
      console.error(err);
    }
  };

  const handleResume = async () => {
    try {
      await api.resumeSimulation();
      setSimStatus('running');
    } catch (err) {
      console.error(err);
    }
  };

  const handleStop = async () => {
    try {
      const res = await api.stopSimulation();
      setSimStatus('stopped');
      if (res.summary) {
        setSummary(res.summary);
        setRunSessions((prev) => [
          {
            timestamp: new Date().toLocaleTimeString(),
            seed,
            steps: currentStep,
            cost: res.summary.cost_usd || 0,
            renewableGen: res.summary.renewable_gen_kwh || 0,
            selfConsumption: res.summary.self_consumption_kwh || 0,
            violations: (res.summary.violation_rate || 0) * 100
          },
          ...prev
        ]);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleReset = async () => {
    try {
      setTelemetryHistory([]);
      const res = await api.resetSimulation(seed);
      setSimStatus('idle');
      setCurrentStep(0);
      if (res.status) {
        setSimStatus(res.status);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleSingleStep = async () => {
    try {
      const stepRes = await api.stepSimulation();
      if (stepRes.telemetry) {
        const tel = stepRes.telemetry;
        setTelemetry(tel);
        setCurrentStep(tel.t);
        setTelemetryHistory((prev) => [
          ...prev,
          {
            t: tel.t,
            demand_kw: tel.demand_kw,
            solar_kw: tel.solar_kw,
            wind_kw: tel.wind_kw,
            renewable_kw: tel.solar_kw + tel.wind_kw,
            soc: tel.soc,
            batt_temp: tel.batt_temp,
            import_kw: tel.import_kw,
            export_kw: tel.export_kw,
            price: tel.price
          }
        ]);
      }
      if (stepRes.summary) {
        setSummary(stepRes.summary);
      }
    } catch (err) {
      alert(`Step failed: ${err.message}`);
    }
  };

  return (
    <div className="app-container">
      {/* Navigation Sidebar */}
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />

      {/* Main Container */}
      <div className="main-content">
        <TopBar
          backendOnline={backendOnline}
          status={simStatus}
          currentStep={currentStep}
          maxSteps={168}
          seed={seed}
          useSafety={useSafety}
        />

        <main className="scrollable-body">
          {activeTab === 'overview' && (
            <Overview
              telemetry={telemetry}
              summary={summary}
              history={telemetryHistory}
            />
          )}

          {activeTab === 'twin' && (
            <Microgrid3D telemetry={telemetry} />
          )}

          {activeTab === 'control' && (
            <SimulationControl
              status={simStatus}
              seed={seed}
              setSeed={setSeed}
              useSafety={useSafety}
              setUseSafety={setUseSafety}
              onStart={handleStart}
              onPause={handlePause}
              onResume={handleResume}
              onStop={handleStop}
              onReset={handleReset}
              onStep={handleSingleStep}
              scenarios={scenarios}
              onApplyScenario={api.applyScenario}
            />
          )}

          {activeTab === 'analytics' && (
            <EnergyAnalytics history={telemetryHistory} />
          )}

          {activeTab === 'safety' && (
            <SafetyMonitor
              telemetry={telemetry}
              summary={summary}
              useSafety={useSafety}
            />
          )}

          {activeTab === 'ai' && (
            <AIModelsView />
          )}

          {activeTab === 'history' && (
            <HistoryView runSessions={runSessions} />
          )}
        </main>
      </div>
    </div>
  );
}
