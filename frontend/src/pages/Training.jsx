import { useState } from 'react';
import { Cpu, Play, RefreshCw } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { Badge, Card, State, Table, dateTime, fmt } from '../components/ui';
import { api, errorText } from '../services/api';

export default function Training() {
  const [refresh, setRefresh] = useState(0);
  const status = useApi('/models/status', undefined, refresh);
  const metrics = useApi('/models/metrics', undefined, refresh);
  const history = useApi('/models/history', { limit: 30 }, refresh);
  const [busy, setBusy] = useState('');
  const [message, setMessage] = useState('');
  const [rulParams, setRulParams] = useState({ subset: 'FD001', sequence_length: 30, rul_cap: 125, epochs: 20, batch_size: 64 });
  const [anomParams, setAnomParams] = useState({ contamination: 0.03, healthy_fraction: 0.5, max_files: '' });

  const train = async (task, endpoint, payload) => {
    setBusy(task);
    setMessage('');
    try {
      await api.post(endpoint, payload);
      setMessage(`${task.toUpperCase()} model training completed with real dataset evaluation metrics.`);
      setRefresh((r) => r + 1);
    } catch (e) {
      setMessage(`Error: ${errorText(e)}`);
      setRefresh((r) => r + 1);
    } finally {
      setBusy('');
    }
  };

  const st = status.data;
  const mt = metrics.data;

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold">Model Training</h1>
          <p className="text-xs text-slate-400">
            Train each ML pipeline independently on its corresponding user-provided dataset. No fake metrics are generated.
          </p>
        </div>
        <button className="btn" onClick={() => setRefresh((r) => r + 1)}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {message && (
        <div className={`rounded-lg border px-3 py-2 text-sm ${message.startsWith('Error:') ? 'border-red-500/40 bg-red-500/10 text-red-200' : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'}`}>
          {message}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="1. Failure Prediction (AI4I 2020)">
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-slate-400">Status</span>
              <Badge value={st?.failure?.ready ? 'Healthy' : 'Warning'} />
            </div>
            <div className="flex justify-between"><span className="text-slate-400">Models</span><span>Random Forest + XGBoost</span></div>
            <div className="flex justify-between"><span className="text-slate-400">Selected</span><span>{st?.failure?.model_name || 'Not trained'}</span></div>
            <button
              className="btn btn-primary mt-3 w-full justify-center"
              disabled={!!busy}
              onClick={() => train('failure', '/models/train/failure', { test_size: 0.2, random_state: 42 })}
            >
              <Play size={14} /> {busy === 'failure' ? 'Training…' : 'Train Failure Models'}
            </button>
          </div>
        </Card>

        <Card title="2. Anomaly Detection (NASA IMS)">
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-slate-400">Status</span>
              <Badge value={st?.anomaly?.ready ? 'Healthy' : 'Warning'} />
            </div>
            <div className="flex justify-between"><span className="text-slate-400">Model</span><span>Isolation Forest</span></div>
            <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
              <label className="space-y-1">
                <span className="text-slate-400">Contamination</span>
                <input type="number" step="0.01" className="input w-full" value={anomParams.contamination}
                  onChange={(e) => setAnomParams({ ...anomParams, contamination: Number(e.target.value) })} />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Healthy frac.</span>
                <input type="number" step="0.05" className="input w-full" value={anomParams.healthy_fraction}
                  onChange={(e) => setAnomParams({ ...anomParams, healthy_fraction: Number(e.target.value) })} />
              </label>
            </div>
            <button
              className="btn btn-primary mt-2 w-full justify-center"
              disabled={!!busy}
              onClick={() => train('anomaly', '/models/train/anomaly', {
                contamination: anomParams.contamination,
                healthy_fraction: anomParams.healthy_fraction,
                max_files: anomParams.max_files ? Number(anomParams.max_files) : null,
              })}
            >
              <Play size={14} /> {busy === 'anomaly' ? 'Training…' : 'Train Anomaly Model'}
            </button>
          </div>
        </Card>

        <Card title="3. RUL Estimation (NASA C-MAPSS)">
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-slate-400">Status</span>
              <Badge value={st?.rul?.ready ? 'Healthy' : 'Warning'} />
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">TensorFlow</span>
              <span className={st?.rul?.tensorflow_installed ? 'text-emerald-300' : 'text-amber-300'}>
                {st?.rul?.tensorflow_installed ? 'Installed' : 'Not installed'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 pt-1 text-xs">
              <label className="space-y-1">
                <span className="text-slate-400">Subset</span>
                <select className="input w-full" value={rulParams.subset}
                  onChange={(e) => setRulParams({ ...rulParams, subset: e.target.value })}>
                  {['FD001', 'FD002', 'FD003', 'FD004'].map((s) => <option key={s}>{s}</option>)}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Seq len</span>
                <input type="number" className="input w-full" value={rulParams.sequence_length}
                  onChange={(e) => setRulParams({ ...rulParams, sequence_length: Number(e.target.value) })} />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Epochs</span>
                <input type="number" className="input w-full" value={rulParams.epochs}
                  onChange={(e) => setRulParams({ ...rulParams, epochs: Number(e.target.value) })} />
              </label>
            </div>
            <button
              className="btn btn-primary mt-2 w-full justify-center"
              disabled={!!busy}
              onClick={() => train('rul', '/models/train/rul', rulParams)}
            >
              <Play size={14} /> {busy === 'rul' ? 'Training…' : 'Train LSTM RUL Model'}
            </button>
          </div>
        </Card>
      </div>

      {mt?.failure && (
        <Card title={`AI4I Evaluation Metrics (Selected: ${mt.failure.selected_model})`}>
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead><tr>{['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'].map((h) => <th key={h}>{h}</th>)}</tr></thead>
              <tbody>
                {Object.entries(mt.failure.models || {}).map(([name, m]) => (
                  <tr key={name}>
                    <td className="font-medium">{name}{name === mt.failure.selected_model && <span className="ml-2 text-xs text-cyan-300">selected</span>}</td>
                    <td>{fmt(m.accuracy, 4)}</td><td>{fmt(m.precision, 4)}</td>
                    <td>{fmt(m.recall, 4)}</td><td>{fmt(m.f1, 4)}</td>
                    <td>{m.roc_auc != null ? fmt(m.roc_auc, 4) : '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {mt?.rul && (
        <Card title={`NASA C-MAPSS LSTM Evaluation (${mt.rul.dataset_source})`}>
          <div className="grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
            <div className="rounded bg-white/5 p-3"><div className="label">MAE</div><div className="text-xl font-semibold">{fmt(mt.rul.mae_cycles, 2)} cycles</div></div>
            <div className="rounded bg-white/5 p-3"><div className="label">RMSE</div><div className="text-xl font-semibold">{fmt(mt.rul.rmse_cycles, 2)} cycles</div></div>
            <div className="rounded bg-white/5 p-3"><div className="label">Test Engines</div><div className="text-xl font-semibold">{mt.rul.test_engines}</div></div>
            <div className="rounded bg-white/5 p-3"><div className="label">Target Cap</div><div className="text-xl font-semibold">{mt.rul.rul_cap_cycles} cycles</div></div>
          </div>
        </Card>
      )}

      <Card title="Training History">
        <State loading={history.loading} error={history.error}>
          <Table
            rows={history.data || []}
            columns={[
              { key: 'started_at', label: 'Started', render: dateTime },
              { key: 'task_key', label: 'Task' },
              { key: 'dataset_key', label: 'Dataset' },
              { key: 'model_name', label: 'Model' },
              { key: 'status', label: 'Status', render: (v) => <Badge value={v === 'completed' ? 'Healthy' : v === 'failed' ? 'Critical' : 'Warning'} /> },
              { key: 'error_message', label: 'Details', render: (v) => v || 'OK' },
            ]}
          />
        </State>
      </Card>
    </>
  );
}
