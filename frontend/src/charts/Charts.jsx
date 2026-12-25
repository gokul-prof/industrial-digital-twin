import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Card, State, time } from '../components/ui';

/** rows come newest first from the API */
export function Trend({ title, rows, dataKey, color = '#22d3ee', unit = '', domain = ['auto', 'auto'], scale = 1 }) {
  const data = [...(rows || [])].reverse().map((r) => ({ t: time(r.created_at), v: +(r[dataKey] * scale).toFixed(3) }));
  return (
    <Card title={title}>
      <State empty={!data.length && 'No data yet. Start the simulation.'}>
        <ResponsiveContainer width="100%" height={180}>
          <AreaChart data={data} margin={{ left: -12, right: 8, top: 4 }}>
            <CartesianGrid stroke="#ffffff10" vertical={false} />
            <XAxis dataKey="t" tick={{ fontSize: 10, fill: '#64748b' }} minTickGap={48} />
            <YAxis tick={{ fontSize: 10, fill: '#64748b' }} domain={domain} allowDataOverflow={false} />
            <Tooltip formatter={(v) => [`${v} ${unit}`, title]}
              contentStyle={{ background: '#0e1524', border: '1px solid #ffffff1a', borderRadius: 8 }} />
            <Area type="monotone" dataKey="v" stroke={color} fill={color} fillOpacity={0.12}
              strokeWidth={2} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </State>
    </Card>
  );
}
