import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  Activity, AlertTriangle, BarChart3, Bell, Box, Cpu, Database, FileText, HeartPulse,
  LayoutDashboard, LogOut, Menu, Play, RotateCcw, Settings, Square, Timer, TrendingDown, Wrench,
} from 'lucide-react';
import { useLive } from '../hooks/useLive';
import { api, errorText, logout } from '../services/api';
import { State } from '../components/ui';

export const NAV = [
  ['/', 'Overview Dashboard', LayoutDashboard],
  ['/twin', 'Digital Twin', Box],
  ['/live', 'Live Monitoring', Activity],
  ['/datasets', 'Dataset Management', Database],
  ['/training', 'Model Training', Cpu],
  ['/failure', 'Failure Prediction', AlertTriangle],
  ['/anomaly', 'Anomaly Detection', TrendingDown],
  ['/rul', 'RUL Prediction', Timer],
  ['/health', 'Machine Health', HeartPulse],
  ['/maintenance', 'Maintenance', Wrench],
  ['/alerts', 'Alerts', Bell],
  ['/analytics', 'Historical Analytics', BarChart3],
  ['/reports', 'Reports', FileText],
  ['/settings', 'Settings', Settings],
];

export default function Layout() {
  const [open, setOpen] = useState(false);
  const { snapshot, setSnapshot, connected, loading, error, refreshMachines } = useLive();

  const control = async (action) => {
    if (action === 'reset' && !window.confirm('Delete all simulated readings, alerts and maintenance history?')) return;
    try {
      const { data } = await api.post(`/simulation/${action}`);
      setSnapshot((s) => ({ ...s, running: data.running }));
      refreshMachines();
    } catch (e) { window.alert(errorText(e)); }
  };

  return (
    <div className="min-h-screen lg:pl-60">
      <aside className={`fixed inset-y-0 left-0 z-30 w-60 overflow-y-auto border-r border-white/10 bg-panel p-3 transition-transform lg:translate-x-0 ${open ? '' : '-translate-x-full'}`}>
        <div className="mb-4 px-2">
          <div className="font-semibold text-cyan-300">Digital Twin</div>
          <div className="text-xs text-slate-400">Predictive Intelligence</div>
        </div>
        <nav className="space-y-1">
          {NAV.map(([to, label, Icon]) => (
            <NavLink key={to} to={to} end onClick={() => setOpen(false)}
              className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${isActive ? 'bg-cyan-500/15 text-cyan-300' : 'text-slate-400 hover:bg-white/5'}`}>
              <Icon size={17} />{label}
            </NavLink>
          ))}
        </nav>
      </aside>
      {open && <div className="fixed inset-0 z-20 bg-black/60 lg:hidden" onClick={() => setOpen(false)} />}

      <header className="sticky top-0 z-10 flex flex-wrap items-center gap-2 border-b border-white/10 bg-base/90 px-4 py-3 backdrop-blur">
        <button className="btn lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={16} /></button>
        <span className="rounded border border-amber-400/40 px-2 py-0.5 text-xs text-amber-300">SIMULATED TELEMETRY</span>
        <span className={`text-xs ${connected ? 'text-emerald-400' : 'text-red-400'}`}>● {connected ? 'Connected' : 'Reconnecting'}</span>
        <div className="ml-auto flex gap-2">
          {snapshot.running
            ? <button className="btn" onClick={() => control('stop')}><Square size={14} />Stop</button>
            : <button className="btn btn-primary" onClick={() => control('start')}><Play size={14} />Start</button>}
          <button className="btn" onClick={() => control('reset')}><RotateCcw size={14} />Reset</button>
          <button className="btn" onClick={logout} aria-label="Sign out"><LogOut size={14} /></button>
        </div>
      </header>

      <main className="space-y-4 p-4">
        <State loading={loading} error={error}><Outlet /></State>
      </main>
    </div>
  );
}
