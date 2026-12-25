import { useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { useLive } from '../hooks/useLive';
import { Badge, Card, MachineSelect, State, fmt } from '../components/ui';
import MachineModel, { PARTS, partStatus } from './MachineModel';

const UNITS = { temperature: '°C', vibration: 'mm/s', pressure: 'bar', rpm: 'RPM', load: '%' };

export default function DigitalTwin() {
  const { machine, live } = useLive();
  const [selected, setSelected] = useState('motor');
  const info = PARTS[selected];

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-xl font-semibold">Digital Twin</h1><MachineSelect />
      </div>
      <div className="grid gap-3 xl:grid-cols-[1fr_320px]">
        <Card className="h-[60vh] min-h-[380px] !p-0">
          <Canvas camera={{ position: [3.5, 3, 7], fov: 45 }}>
            <color attach="background" args={['#070b14']} />
            <ambientLight intensity={0.8} />
            <directionalLight position={[4, 6, 5]} intensity={2.2} />
            <directionalLight position={[-6, 2, -4]} intensity={1.2} color="#38bdf8" />
            <gridHelper args={[20, 20, '#164e63', '#111c30']} position={[0, -1.3, 0]} />
            <MachineModel live={live} selected={selected} onSelect={setSelected} />
            <OrbitControls minDistance={4} maxDistance={16} enablePan={false} />
          </Canvas>
        </Card>
        <div className="space-y-3">
          <Card title={machine ? `${machine.code} · ${machine.name}` : 'Machine'}>
            <State empty={!live && 'No live data for this machine.'}>
              {live && (
                <div className="space-y-1 text-sm">
                  <Badge value={live.health.status} />
                  <p>Health (rule-based) {fmt(live.health.score)}/100</p>
                  <p className="text-xs text-slate-400">
                    AI4I failure: {live.failure?.probability != null ? `${fmt(live.failure.probability * 100)}%` : 'Unavailable (separate dataset domain)'}
                  </p>
                  <p className="text-xs text-slate-400">
                    C-MAPSS RUL: {live.rul?.rul_value != null ? `${fmt(live.rul.rul_value, 1)} ${live.rul.rul_unit}` : 'Unavailable (separate dataset domain)'}
                  </p>
                  <p>State {live.reading.status}</p>
                  <p className="text-[11px] text-amber-300/80">Simulated telemetry</p>
                </div>)}
            </State>
          </Card>
          <Card title={info.label} action={<Badge value={partStatus(selected, live)} />}>
            {info.sensors.map((s) => (
              <div key={s} className="flex justify-between border-t border-white/5 py-2 text-sm">
                <span className="capitalize text-slate-400">{s}</span>
                <span className="tabular-nums">{fmt(live?.reading[s], 2)} {UNITS[s]}</span>
              </div>))}
            <div className="mt-3 flex flex-wrap gap-1">
              {Object.entries(PARTS).map(([id, p]) => (
                <button key={id} className={`btn !px-2 !text-xs ${id === selected ? 'btn-primary' : ''}`}
                  onClick={() => setSelected(id)}>{p.label}</button>))}
            </div>
            <p className="mt-3 text-xs text-slate-500">Drag to rotate, scroll to zoom, click a part. The model is a generic drive train used for every machine type.</p>
          </Card>
        </div>
      </div>
    </>
  );
}
