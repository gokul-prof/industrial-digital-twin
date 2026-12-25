import { useState } from 'react';
import { Download, Wrench } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { useLive } from '../hooks/useLive';
import { Trend } from '../charts/Charts';
import { Badge, Card, MachineSelect, State, Table, dateTime, fmt } from '../components/ui';
import { api, download, errorText } from '../services/api';

const iso = (local) => (local ? new Date(local).toISOString() : undefined);

function DateRange({ range, setRange }) {
  return ['start', 'end'].map((k) => (
    <label key={k} className="flex items-center gap-2 text-sm">
      <span className="label">{k === 'start' ? 'From' : 'To'}</span>
      <input type="datetime-local" className="input" value={range[k]} onChange={(e) => setRange({ ...range, [k]: e.target.value })} />
    </label>
  ));
}

export function Maintenance() {
  const { tick, name, machines, refreshMachines } = useLive();
  const recs = useApi('/maintenance/recommendations', undefined, tick);
  const history = useApi('/history/maintenance', { limit: 100 }, tick);
  const [busy, setBusy] = useState(false);

  const complete = async (id) => {
    if (!window.confirm(`Mark maintenance complete on ${name(id)}? The virtual machine will be restored.`)) return;
    setBusy(true);
    try {
      await api.post(`/maintenance/${id}/complete`);
      recs.reload(); history.reload(); refreshMachines();
    } catch (e) { window.alert(errorText(e)); }
    setBusy(false);
  };

  return (
    <>
      <h1 className="text-xl font-semibold">Maintenance Recommendations</h1>
      <State loading={recs.loading} error={recs.error} empty={recs.data && !recs.data.length && 'No open recommendations.'}>
        <div className="grid gap-3 lg:grid-cols-2">
          {machines.filter((m) => recs.data?.some((r) => r.machine_id === m.id)).map((m) => (
            <Card key={m.id} title={`${m.code} · ${m.name}`}
              action={<button className="btn btn-primary" disabled={busy} onClick={() => complete(m.id)}><Wrench size={14} />Mark maintained</button>}>
              {recs.data.filter((r) => r.machine_id === m.id).map((r) => (
                <div key={r.id} className="border-t border-white/5 py-2 text-sm">
                  <div className="flex justify-between gap-2"><span className="font-medium">{r.priority} · {r.issue}</span><Badge value={r.risk} /></div>
                  <p>{r.action}</p>
                  <p className="text-xs text-slate-500">{r.timeframe} · raised {dateTime(r.created_at)}</p>
                </div>))}
            </Card>))}
        </div>
      </State>
      <Card title="Maintenance activity history">
        <Table rows={history.data || []} columns={[{ key: 'created_at', label: 'Time', render: dateTime },
          { key: 'machine_id', label: 'Machine', render: name }, { key: 'description', label: 'Work done' },
          { key: 'performed_by', label: 'By' }]} />
      </Card>
    </>
  );
}

const SETS = {
  sensors: ['Sensor readings (Simulated)', ['temperature', 'vibration', 'pressure', 'rpm', 'load'], ['mode']],
  failure: ['Failure predictions (AI4I)', ['probability'], ['risk', 'model_name', 'dataset_source']],
  anomaly: ['Anomalies (NASA IMS)', ['score'], ['parameter', 'is_anomaly', 'dataset_source']],
  rul: ['RUL predictions (C-MAPSS)', ['rul_value'], ['rul_unit', 'trend', 'dataset_source']],
  health: ['Machine health (Rule-based)', ['score'], ['category']],
  alerts: ['Alerts', [], ['category', 'severity', 'issue']],
  maintenance: ['Maintenance activity', [], ['description', 'performed_by']],
};

export function Analytics() {
  const { machine, name } = useLive();
  const [dataset, setDataset] = useState('sensors');
  const [metric, setMetric] = useState('temperature');
  const [range, setRange] = useState({ start: '', end: '' });
  const [, numeric, extra] = SETS[dataset];
  const params = machine && { machine_id: machine.id, start: iso(range.start), end: iso(range.end), limit: 2000 };
  const rows = useApi(machine && `/history/${dataset}`, params);
  const key = numeric.includes(metric) ? metric : numeric[0];
  const columns = [{ key: 'created_at', label: 'Time', render: dateTime }, { key: 'machine_id', label: 'Machine', render: name },
    ...numeric.map((k) => ({ key: k, label: k, render: (v) => fmt(v, 3) })),
    ...extra.map((k) => ({ key: k, label: k, ...(k.endsWith('date') && { render: dateTime }) }))];

  return (
    <>
      <h1 className="text-xl font-semibold">Historical Analytics</h1>
      <div className="flex flex-wrap items-center gap-3">
        <MachineSelect />
        <select aria-label="Dataset" className="input" value={dataset} onChange={(e) => setDataset(e.target.value)}>
          {Object.entries(SETS).map(([k, [label]]) => <option key={k} value={k}>{label}</option>)}
        </select>
        {numeric.length > 1 && (
          <select aria-label="Metric" className="input" value={key} onChange={(e) => setMetric(e.target.value)}>
            {numeric.map((k) => <option key={k}>{k}</option>)}
          </select>)}
        <DateRange range={range} setRange={setRange} />
        <button className="btn" onClick={rows.reload}>Refresh</button>
        <button className="btn btn-primary" onClick={() => download(`/history/${dataset}`, { ...params, limit: 5000, format: 'csv' }, `${dataset}.csv`)}>
          <Download size={14} />CSV</button>
      </div>
      <State loading={rows.loading} error={rows.error}>
        {key && <Trend title={key} dataKey={key} rows={rows.data} />}
        <Card title={`${SETS[dataset][0]} (latest ${rows.data?.length ?? 0})`}>
          <Table rows={rows.data || []} columns={columns} pageSize={20} />
        </Card>
      </State>
    </>
  );
}

export function Reports() {
  const { machine } = useLive();
  const [range, setRange] = useState({ start: '', end: '' });
  const params = machine && { machine_id: machine.id, start: iso(range.start), end: iso(range.end) };
  const report = useApi(machine && '/reports', params);
  const r = report.data;
  const save = (format) => download('/reports', { ...params, format }, `report-${machine.code}.${format}`)
    .catch((e) => window.alert(errorText(e)));

  return (
    <>
      <h1 className="text-xl font-semibold">Reports</h1>
      <div className="flex flex-wrap items-center gap-3">
        <MachineSelect /><DateRange range={range} setRange={setRange} />
        <button className="btn" onClick={report.reload}>Refresh</button>
        <button className="btn btn-primary" onClick={() => save('pdf')}><Download size={14} />PDF</button>
        <button className="btn btn-primary" onClick={() => save('csv')}><Download size={14} />CSV</button>
      </div>
      <State loading={report.loading} error={report.error}>
        {r && (
          <div className="grid gap-3 lg:grid-cols-2">
            <Card title="Machine and period">
              <p className="text-sm">{r.machine.code} · {r.machine.name} ({r.machine.profile}), {r.machine.location}</p>
              <p className="text-sm text-slate-400">{dateTime(r.period.from)} to {dateTime(r.period.to)} · {r.period.readings} readings</p>
            </Card>
            <Card title="Condition summary">
              <p className="text-sm">Health (rule-based) {fmt(r.health?.score)} ({r.health?.category ?? '–'})</p>
              <p className="text-sm">Failure probability (AI4I) {r.failure ? `${fmt(r.failure.probability * 100)}%` : '–'}</p>
              <p className="text-sm">Estimated RUL (C-MAPSS) {r.rul ? `${fmt(r.rul.rul_value, 1)} ${r.rul.rul_unit}` : '–'}</p>
              <p className="text-sm">Anomalies (NASA IMS) {r.anomalies.total}</p>
              <p className="mt-2 text-xs text-slate-400">{r.disclaimer}</p>
            </Card>
            <Card title="Sensor performance">
              <Table rows={r.sensors} columns={['sensor', 'unit', 'min', 'avg', 'max'].map((k) => (
                { key: k, label: k, render: ['min', 'avg', 'max'].includes(k) ? (v) => fmt(v, 2) : undefined }))} />
            </Card>
            <Card title="Maintenance recommendations">
              <State empty={!r.recommendations.length && 'No open recommendations.'}>
                {r.recommendations.map((x) => <p key={x.id} className="border-t border-white/5 py-2 text-sm">{x.priority} · {x.issue}: {x.action} ({x.timeframe})</p>)}
              </State>
            </Card>
          </div>)}
      </State>
    </>
  );
}
