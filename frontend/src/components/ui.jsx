import { useMemo, useState } from 'react';
import { useLive } from '../hooks/useLive';

export const COLORS = {
  Excellent: '#34d399', Good: '#22d3ee', Healthy: '#34d399', Normal: '#34d399',
  Warning: '#fbbf24', Critical: '#f87171',
};

export const fmt = (v, d = 1) => (v === null || v === undefined ? '–' : Number(v).toFixed(d));
export const time = (iso) => (iso ? new Date(iso).toLocaleTimeString() : '–');
export const dateTime = (iso) => (iso ? new Date(iso).toLocaleString() : '–');

export const Badge = ({ value }) => (
  <span className="inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs"
    style={{ color: COLORS[value] || '#94a3b8', borderColor: `${COLORS[value] || '#94a3b8'}55` }}>
    <span className="h-1.5 w-1.5 rounded-full bg-current" />{value}
  </span>
);

export const Card = ({ title, action, className = '', children }) => (
  <section className={`card min-w-0 ${className}`}>
    {(title || action) && (
      <header className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-100">{title}</h2>{action}
      </header>
    )}
    {children}
  </section>
);

export const Stat = ({ label, value, unit, color, icon: Icon }) => (
  <div className="card">
    <div className="flex items-center justify-between gap-2">
      <span className="label">{label}</span>{Icon && <Icon size={16} className="shrink-0 text-cyan-400" />}
    </div>
    <div className="mt-1 text-2xl font-semibold tabular-nums" style={{ color }}>
      {value}<span className="ml-1 text-sm text-slate-400">{unit}</span>
    </div>
  </div>
);

export const State = ({ loading, error, empty, children }) => {
  if (error) return <p role="alert" className="py-6 text-center text-sm text-red-300">{error}</p>;
  if (loading) return <p className="animate-pulse py-6 text-center text-sm text-slate-400">Loading…</p>;
  if (empty) return <p className="py-6 text-center text-sm text-slate-500">{empty}</p>;
  return children;
};

export function MachineSelect() {
  const { machines, machine, select } = useLive();
  return (
    <select aria-label="Machine" className="input" value={machine?.id || ''}
      onChange={(e) => select(Number(e.target.value))}>
      {machines.map((m) => <option key={m.id} value={m.id}>{m.code} · {m.name}</option>)}
    </select>
  );
}

/** Searchable, sortable, paged table. columns: [{key, label, render?}] */
export function Table({ rows = [], columns, pageSize = 12 }) {
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState(null);
  const [page, setPage] = useState(0);

  const filtered = useMemo(() => {
    const q = search.toLowerCase();
    const out = rows.filter((r) => !q || columns.some((c) => String(r[c.key]).toLowerCase().includes(q)));
    if (sort) out.sort((a, b) => (a[sort.key] > b[sort.key] ? 1 : a[sort.key] < b[sort.key] ? -1 : 0) * sort.dir);
    return out;
  }, [rows, columns, search, sort]);

  const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const current = Math.min(page, pages - 1);

  return (
    <div>
      <input className="input mb-2 w-full sm:w-64" placeholder="Search…" aria-label="Search table"
        value={search} onChange={(e) => { setSearch(e.target.value); setPage(0); }} />
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead><tr>{columns.map((c) => (
            <th key={c.key} onClick={() => setSort({ key: c.key, dir: sort?.key === c.key ? -sort.dir : 1 })}>
              {c.label}{sort?.key === c.key ? (sort.dir > 0 ? ' ↑' : ' ↓') : ''}
            </th>))}</tr></thead>
          <tbody>{filtered.slice(current * pageSize, (current + 1) * pageSize).map((r, i) => (
            <tr key={r.id ?? i} className="hover:bg-white/5">
              {columns.map((c) => <td key={c.key}>{c.render ? c.render(r[c.key], r) : String(r[c.key] ?? '–')}</td>)}
            </tr>))}</tbody>
        </table>
      </div>
      {!filtered.length && <p className="py-4 text-center text-sm text-slate-500">No records.</p>}
      <div className="mt-2 flex items-center justify-end gap-2 text-xs text-slate-400">
        <span>{filtered.length} rows · page {current + 1}/{pages}</span>
        <button className="btn" disabled={current === 0} onClick={() => setPage(current - 1)}>Prev</button>
        <button className="btn" disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>Next</button>
      </div>
    </div>
  );
}
