import { useState } from 'react';
import { Bell, Check } from 'lucide-react';
import { useApi } from '../hooks/useApi';
import { Badge, Card, State, Table, dateTime } from '../components/ui';
import { api, errorText } from '../services/api';

export default function Alerts() {
  const [includeResolved, setIncludeResolved] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const { data, loading, error } = useApi('/alerts', { include_resolved: includeResolved, limit: 200 }, refresh);
  const [msg, setMsg] = useState('');

  const ack = async (id) => {
    try {
      await api.put(`/alerts/${id}/acknowledge`);
      setRefresh((r) => r + 1);
    } catch (e) {
      setMsg(errorText(e));
    }
  };

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Bell size={20} className="text-amber-300" />
          <h1 className="text-xl font-semibold">Alerts & Notifications</h1>
        </div>
        <label className="flex items-center gap-2 text-sm text-slate-300">
          <input type="checkbox" checked={includeResolved} onChange={(e) => setIncludeResolved(e.target.checked)} />
          Show resolved alerts
        </label>
      </div>
      {msg && <p className="text-sm text-red-300">{msg}</p>}
      <Card title={`Alerts (${(data || []).length})`}>
        <State loading={loading} error={error} empty={!(data || []).length && 'No active alerts.'}>
          <Table
            rows={data || []}
            columns={[
              { key: 'created_at', label: 'Time', render: dateTime },
              { key: 'machine_label', label: 'Machine / Asset' },
              { key: 'category', label: 'Category' },
              { key: 'severity', label: 'Severity', render: (v) => <Badge value={v} /> },
              { key: 'issue', label: 'Issue' },
              { key: 'action', label: 'Recommended Action' },
              {
                key: 'acknowledged',
                label: 'Ack',
                render: (v, row) => v ? (
                  <span className="text-xs text-emerald-300">Acked ({row.acknowledged_by})</span>
                ) : (
                  <button className="btn py-1 text-xs" onClick={() => ack(row.id)}>
                    <Check size={12} /> Acknowledge
                  </button>
                ),
              },
            ]}
          />
        </State>
      </Card>
    </>
  );
}
