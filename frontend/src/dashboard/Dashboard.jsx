import { Activity, AlertTriangle, Bell, CheckCircle2, Cpu, Database, HeartPulse, OctagonAlert } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { useLive } from '../hooks/useLive';
import { Trend } from '../charts/Charts';
import { Badge, Card, MachineSelect, State, Stat, fmt, time } from '../components/ui';

export default function Dashboard() {
  const { machine, snapshot, tick, name, select } = useLive();
  const summary = useApi('/dashboard/summary', undefined, tick);
  const params = machine && { machine_id: machine.id, limit: 60 };
  const sensors = useApi(machine && '/sensors/history', params, tick);
  const health = useApi(machine && '/history/health', params, tick);
  const s = summary.data;
  if (!s) return <State loading={summary.loading} error={summary.error} />;

  const readyCount = Object.values(s.models_status || {}).filter((x) => x.ready).length;
  const dsValid = (s.datasets || []).filter((d) => d.validation_status === 'valid').length;

  return (
    <>
      <h1 className="text-xl font-semibold">Overview Dashboard</h1>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 2xl:grid-cols-7">
        <Stat label="Virtual machines" value={s.total} icon={Cpu} />
        <Stat label="Healthy" value={s.healthy} color="#34d399" icon={CheckCircle2} />
        <Stat label="Warning" value={s.warning} color="#fbbf24" icon={AlertTriangle} />
        <Stat label="Critical" value={s.critical} color="#f87171" icon={OctagonAlert} />
        <Stat label="Avg health" value={fmt(s.avg_health)} unit="/100" icon={HeartPulse} />
        <Stat label="Active alerts" value={s.active_alerts} icon={Bell} />
        <Stat label="Datasets / Models" value={`${dsValid}/3 · ${readyCount}/3`} icon={Database} />
      </div>

      <Card title="Virtual machine fleet (SIMULATED real-time telemetry)">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead><tr>{['Machine', 'Temp °C', 'Vib mm/s', 'Press bar', 'RPM', 'Load %', 'State', 'Health', 'Condition'].map((h) => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>{snapshot.machines.map((m) => (
              <tr key={m.machine_id} onClick={() => select(m.machine_id)}
                className={`cursor-pointer hover:bg-white/5 ${m.machine_id === machine?.id ? 'bg-cyan-500/10' : ''}`}>
                <td className="font-medium">{name(m.machine_id)}</td>
                <td>{fmt(m.reading.temperature)}</td><td>{fmt(m.reading.vibration, 2)}</td>
                <td>{fmt(m.reading.pressure, 2)}</td><td>{fmt(m.reading.rpm, 0)}</td><td>{fmt(m.reading.load, 0)}</td>
                <td>{m.reading.status}</td><td>{fmt(m.health.score)}</td><td><Badge value={m.health.status} /></td>
              </tr>))}</tbody>
          </table>
        </div>
      </Card>

      <div className="flex items-center gap-3"><span className="label">Simulated trends for</span><MachineSelect /></div>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        <Trend title="Temperature" unit="°C" dataKey="temperature" rows={sensors.data} />
        <Trend title="Vibration" unit="mm/s" dataKey="vibration" color="#60a5fa" rows={sensors.data} />
        <Trend title="Pressure" unit="bar" dataKey="pressure" color="#34d399" rows={sensors.data} />
        <Trend title="Rotational speed" unit="RPM" dataKey="rpm" color="#a78bfa" rows={sensors.data} />
        <Trend title="Machine health (rule-based)" dataKey="score" color="#34d399" domain={[0, 100]} rows={health.data} />
        <Card title="Real-Dataset ML Readiness">
          <div className="space-y-2 text-sm">
            {[
              ['AI4I Failure (RF/XGB)', s.models_status?.failure],
              ['NASA IMS Anomaly (IF)', s.models_status?.anomaly],
              ['NASA C-MAPSS RUL (LSTM)', s.models_status?.rul],
            ].map(([label, info]) => (
              <div key={label} className="flex items-center justify-between border-t border-white/5 pt-2">
                <span>{label}</span>
                <Badge value={info?.ready ? 'Healthy' : 'Warning'} />
              </div>
            ))}
            <div className="pt-2 text-xs text-slate-400">
              <Activity size={12} className="mr-1 inline" />
              Latest AI4I failure prob: {s.latest_failure_prediction ? `${(s.latest_failure_prediction.probability * 100).toFixed(1)}%` : '–'} ·
              Latest RUL: {s.latest_rul_prediction ? `${fmt(s.latest_rul_prediction.rul_value, 1)} ${s.latest_rul_prediction.rul_unit}` : '–'}
            </div>
          </div>
        </Card>
      </div>

      <div className="grid gap-3 lg:grid-cols-3">
        <Card title="Active alerts">
          <State empty={!s.alerts.length && 'No active alerts.'}>
            {s.alerts.map((a) => (
              <div key={a.id} className="border-t border-white/5 py-2 text-sm">
                <div className="flex justify-between gap-2"><span className="text-amber-300">{a.machine_label}</span><Badge value={a.severity} /></div>
                <div className="text-xs text-slate-400">{a.category} · {a.issue}</div>
              </div>))}
          </State>
        </Card>
        <Card title="Maintenance recommendations">
          <State empty={!s.notifications.length && 'Nothing needs attention.'}>
            {s.notifications.map((r) => (
              <div key={r.id} className="border-t border-white/5 py-2 text-sm">
                <div className="flex justify-between gap-2"><span>{name(r.machine_id)}: {r.issue}</span><Badge value={r.risk} /></div>
                <div className="text-xs text-slate-500">{r.priority} · {r.action}</div>
              </div>))}
          </State>
        </Card>
        <Card title="Recent maintenance activity">
          <State empty={!s.activity.length && 'No maintenance recorded yet.'}>
            {s.activity.map((a) => (
              <div key={a.id} className="border-t border-white/5 py-2 text-sm">
                {name(a.machine_id)} serviced by {a.performed_by}
                <div className="text-xs text-slate-500">{time(a.created_at)} · {a.description}</div>
              </div>))}
          </State>
        </Card>
      </div>
    </>
  );
}
