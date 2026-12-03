/**
 * GridMind AI — API Client
 * Interfaces directly with active FastAPI backend at backend/app/main.py
 */

const BASE_URL = 'http://localhost:8000';

async function fetchJson(endpoint, options = {}) {
  try {
    const res = await fetch(`${BASE_URL}${endpoint}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {})
      }
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(errBody.detail || `HTTP ${res.status}: ${res.statusText}`);
    }
    return await res.json();
  } catch (err) {
    throw err;
  }
}

export const api = {
  // System Health
  async getHealth() {
    return fetchJson('/api/health');
  },

  // Simulation Status
  async getStatus() {
    return fetchJson('/api/simulation/status');
  },

  // Start Simulation
  async startSimulation(seed = 0, useSafety = true) {
    return fetchJson('/api/simulation/start', {
      method: 'POST',
      body: JSON.stringify({ seed: Number(seed), use_safety: Boolean(useSafety) })
    });
  },

  // Step Simulation (advance 1 hour)
  async stepSimulation() {
    return fetchJson('/api/simulation/step', {
      method: 'POST'
    });
  },

  // Pause Simulation
  async pauseSimulation() {
    return fetchJson('/api/simulation/pause', {
      method: 'POST'
    });
  },

  // Resume Simulation
  async resumeSimulation() {
    return fetchJson('/api/simulation/resume', {
      method: 'POST'
    });
  },

  // Stop Simulation
  async stopSimulation() {
    return fetchJson('/api/simulation/stop', {
      method: 'POST'
    });
  },

  // Reset Simulation
  async resetSimulation(seed = 0) {
    return fetchJson(`/api/simulation/reset?seed=${Number(seed)}`, {
      method: 'POST'
    });
  },

  // Get available stress / weather scenarios
  async getScenarios() {
    return fetchJson('/api/scenarios');
  },

  // Apply scenario
  async applyScenario(name, durationSteps = 12) {
    return fetchJson('/api/scenarios/apply', {
      method: 'POST',
      body: JSON.stringify({ name, duration_steps: Number(durationSteps) })
    });
  }
};
