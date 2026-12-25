import { useState } from 'react';
import { CheckCircle2, Database, Eye, FileUp, Play, RefreshCw, ShieldAlert } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { Badge, Card, State, Table } from '../components/ui';
import { api, errorText } from '../services/api';

const STATUS_BADGE = {
  valid: 'Healthy',
  ready: 'Healthy',
  trained: 'Healthy',
  missing: 'Warning',
  pending: 'Warning',
  not_trained: 'Warning',
  running: 'Good',
  invalid: 'Critical',
  failed: 'Critical',
};

export default function Datasets() {
  const [refresh, setRefresh] = useState(0);
  const { data: datasets, loading, error } = useApi('/datasets', undefined, refresh);
  const [busy, setBusy] = useState('');
  const [message, setMessage] = useState('');
  const [preview, setPreview] = useState(null);
  const [subfolder, setSubfolder] = useState('');

  const run = async (key, label, fn) => {
    setBusy(`${key}:${label}`);
    setMessage('');
    try {
      const msg = await fn();
      setMessage(msg);
      setRefresh((r) => r + 1);
    } catch (e) {
      setMessage(`Error: ${errorText(e)}`);
    } finally {
      setBusy('');
    }
  };

  const upload = async (datasetKey, files) => {
    if (!files?.length) return;
    await run(datasetKey, 'upload', async () => {
      for (const file of files) {
        const form = new FormData();
        form.append('dataset_key', datasetKey);
        if (subfolder.trim()) form.append('subfolder', subfolder.trim());
        form.append('file', file);
        await api.post('/datasets/upload', form, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
      }
      return `Uploaded ${files.length} file(s) to ${datasetKey}.`;
    });
  };

  const openPreview = async (datasetKey) => {
    await run(datasetKey, 'preview', async () => {
      const { data } = await api.get(`/datasets/${datasetKey}/preview`, { params: { limit: 15 } });
      setPreview({ key: datasetKey, ...data });
      return `Loaded preview from ${data.file_name}.`;
    });
  };

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold">Dataset Management</h1>
          <p className="text-xs text-slate-400">
            Manage user-provided datasets strictly separated by machine system. Originals are never modified.
          </p>
        </div>
        <button className="btn" onClick={() => setRefresh((r) => r + 1)}>
          <RefreshCw size={14} /> Rescan Folders
        </button>
      </div>

      {message && (
        <div className={`rounded-lg border px-3 py-2 text-sm ${message.startsWith('Error:') ? 'border-red-500/40 bg-red-500/10 text-red-200' : 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'}`}>
          {message}
        </div>
      )}

      <State loading={loading} error={error}>
        <div className="grid gap-4">
          {(datasets || []).map((ds) => (
            <Card key={ds.dataset_key} title={`${ds.name} (${ds.dataset_key})`}>
              <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded bg-white/5 px-2 py-0.5 text-slate-300">{ds.category}</span>
                <span className="inline-flex items-center gap-1 text-slate-400">
                  Validation: <Badge value={STATUS_BADGE[ds.validation_status] || ds.validation_status} />
                  <span className="text-slate-300">({ds.validation_status})</span>
                </span>
                <span className="inline-flex items-center gap-1 text-slate-400">
                  Preprocessing: <Badge value={STATUS_BADGE[ds.preprocessing_status] || 'Warning'} />
                  <span className="text-slate-300">({ds.preprocessing_status})</span>
                </span>
                <span className="inline-flex items-center gap-1 text-slate-400">
                  Model: <Badge value={STATUS_BADGE[ds.training_status] || 'Warning'} />
                  <span className="text-slate-300">({ds.training_status})</span>
                </span>
              </div>

              <div className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded bg-white/5 p-2.5">
                  <div className="label">File / Folder</div>
                  <div className="truncate font-medium">{ds.file_name || 'Not uploaded'}</div>
                  <div className="text-xs text-slate-500">{ds.file_format || '–'}</div>
                </div>
                <div className="rounded bg-white/5 p-2.5">
                  <div className="label">Records / Columns</div>
                  <div className="font-medium">{ds.record_count.toLocaleString()} / {ds.column_count}</div>
                  <div className="text-xs text-slate-500">Available: {ds.available ? 'Yes' : 'No'}</div>
                </div>
                <div className="rounded bg-white/5 p-2.5">
                  <div className="label">Missing / Duplicates</div>
                  <div className="font-medium">{ds.missing_count.toLocaleString()} / {ds.duplicate_count.toLocaleString()}</div>
                  <div className="text-xs text-slate-500">Quality check</div>
                </div>
                <div className="rounded bg-white/5 p-2.5">
                  <div className="label">Target Directory</div>
                  <div className="truncate text-xs text-slate-300">backend/datasets/{ds.dataset_key}/</div>
                </div>
              </div>

              {ds.columns_json?.length > 0 && (
                <div className="mt-3 text-xs text-slate-400">
                  <span className="font-medium text-slate-300">Columns:</span> {ds.columns_json.join(', ')}
                </div>
              )}

              {ds.last_error && (
                <div className="mt-3 flex items-start gap-2 rounded border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
                  <ShieldAlert size={15} className="mt-0.5 shrink-0" />
                  <span>{ds.last_error}</span>
                </div>
              )}

              <div className="mt-4 flex flex-wrap items-center gap-2">
                <label className="btn cursor-pointer">
                  <FileUp size={14} /> Upload File(s)
                  <input
                    type="file"
                    multiple
                    className="hidden"
                    onChange={(e) => upload(ds.dataset_key, e.target.files)}
                  />
                </label>
                {ds.dataset_key === 'NASA_IMS' && (
                  <input
                    className="input w-40 text-xs"
                    placeholder="Optional subfolder (e.g. 2nd_test)"
                    value={subfolder}
                    onChange={(e) => setSubfolder(e.target.value)}
                  />
                )}
                <button
                  className="btn"
                  disabled={!!busy}
                  onClick={() => run(ds.dataset_key, 'validate', async () => {
                    const { data } = await api.post(`/datasets/${ds.dataset_key}/validate`);
                    return `${ds.dataset_key} validation status: ${data.validation_status}.`;
                  })}
                >
                  <CheckCircle2 size={14} /> Validate
                </button>
                <button
                  className="btn"
                  disabled={!ds.available || !!busy}
                  onClick={() => openPreview(ds.dataset_key)}
                >
                  <Eye size={14} /> Preview
                </button>
                <button
                  className="btn btn-primary"
                  disabled={ds.validation_status !== 'valid' || !!busy}
                  onClick={() => run(ds.dataset_key, 'preprocess', async () => {
                    const { data } = await api.post(`/datasets/${ds.dataset_key}/preprocess`);
                    return `Preprocessed ${ds.dataset_key} successfully.`;
                  })}
                >
                  <Play size={14} /> {busy === `${ds.dataset_key}:preprocess` ? 'Processing…' : 'Preprocess'}
                </button>
              </div>
            </Card>
          ))}
        </div>
      </State>

      {preview && (
        <Card title={`Preview: ${preview.key} (${preview.file_name})`}>
          <Table
            rows={preview.rows || []}
            columns={(preview.columns || []).slice(0, 12).map((c) => ({
              key: c,
              label: c,
              render: (v) => (v === null || v === undefined ? '–' : typeof v === 'number' ? Number(v.toFixed(4)) : String(v)),
            }))}
          />
        </Card>
      )}
    </>
  );
}
