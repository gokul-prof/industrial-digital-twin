import { useEffect, useState } from 'react';
import { Trash2 } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { useLive } from '../hooks/useLive';
import { Card, State } from '../components/ui';
import { api, errorText } from '../services/api';

function Num({ label, value, onChange, step = 0.05 }) {
  return (
    <label className="flex items-center justify-between gap-2 py-1 text-sm">
      <span className="capitalize">{label}</span>
      <input type="number" step={step} className="input w-28" value={value} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export default function Settings() {
  const { machines, refreshMachines } = useLive();
  const saved = useApi('/settings');
  const [form, setForm] = useState(null);
  const [message, setMessage] = useState('');
  const [machine, setMachine] = useState({ code: '', name: '', profile: 'pump', location: 'Plant A', life_hours: 800 });
  useEffect(() => { if (saved.data) setForm(saved.data); }, [saved.data]);

  const run = async (request, done) => {
    try { await request(); setMessage(done); refreshMachines(); } catch (e) { setMessage(errorText(e)); }
  };
  if (!form) return <State loading={saved.loading} error={saved.error} />;

  const group = (name) => Object.entries(form.health[name]).map(([k, v]) => (
    <Num key={k} label={k} value={v} step={name === 'categories' ? 1 : 0.05}
      onChange={(x) => setForm({ ...form, health: { ...form.health, [name]: { ...form.health[name], [k]: x } } })} />
  ));

  return (
    <>
      <h1 className="text-xl font-semibold">Settings</h1>
      {message && <p role="status" className="text-sm text-cyan-300">{message}</p>}
      <form className="grid gap-3 md:grid-cols-2 xl:grid-cols-4"
        onSubmit={(e) => { e.preventDefault(); run(() => api.put('/settings', form), 'Settings saved.'); }}>
        <Card title="Simulation">
          <Num label="Interval (seconds)" value={form.interval} step={0.5} onChange={(v) => setForm({ ...form, interval: v })} />
          <Num label="Simulated hours per reading" value={form.hours_per_tick} step={0.1} onChange={(v) => setForm({ ...form, hours_per_tick: v })} />
        </Card>
        <Card title="Health weights">{group('weights')}</Card>
        <Card title="Health categories (min score)">{group('categories')}</Card>
        <Card title="Failure risk thresholds">{group('risk')}
          <button className="btn btn-primary mt-3 w-full">Save settings</button>
        </Card>
      </form>

      <Card title="Virtual machines">
        {machines.map((m) => (
          <div key={m.id} className="flex items-center justify-between border-t border-white/5 py-2 text-sm">
            <span>{m.code} · {m.name} <span className="text-slate-500">({m.profile}, {m.location})</span></span>
            <button className="btn" aria-label={`Delete ${m.code}`}
              onClick={() => window.confirm(`Delete ${m.code} and all its data?`) && run(() => api.delete(`/machines/${m.id}`), 'Machine deleted.')}>
              <Trash2 size={14} /></button>
          </div>))}
        <form className="mt-3 flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); run(() => api.post('/machines', machine), 'Machine added.'); }}>
          {['code', 'name', 'location'].map((k) => (
            <input key={k} required className="input" placeholder={k} aria-label={k} value={machine[k]} onChange={(e) => setMachine({ ...machine, [k]: e.target.value })} />))}
          <select className="input" aria-label="profile" value={machine.profile} onChange={(e) => setMachine({ ...machine, profile: e.target.value })}>
            {['pump', 'compressor', 'motor', 'spindle', 'fan'].map((p) => <option key={p}>{p}</option>)}
          </select>
          <button className="btn btn-primary">Add machine</button>
        </form>
      </Card>
    </>
  );
}
