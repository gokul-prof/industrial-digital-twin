import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { COLORS } from '../components/ui';

export const PARTS = {
  body: { label: 'Pump / process housing', sensors: ['pressure'] },
  motor: { label: 'Drive motor', sensors: ['temperature', 'load'] },
  shaft: { label: 'Shaft and coupling', sensors: ['rpm'] },
  bearings: { label: 'Bearings', sensors: ['vibration'] },
  fan: { label: 'Cooling fan', sensors: ['temperature', 'rpm'] },
  gearbox: { label: 'Gearbox', sensors: ['load', 'vibration'] },
};

const RANK = { Normal: 0, Warning: 1, Critical: 2 };
export const partStatus = (part, live) => PARTS[part].sensors
  .map((s) => live?.health.sensor_status[s] || 'Normal')
  .sort((a, b) => RANK[b] - RANK[a])[0];

function Part({ id, live, selected, onSelect, children, ...props }) {
  return (
    <group {...props}
      onClick={(e) => { e.stopPropagation(); onSelect(id); }}
      onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer'; }}
      onPointerOut={() => { document.body.style.cursor = 'auto'; }}>
      {children(<Skin status={partStatus(id, live)} selected={selected === id} />)}
    </group>
  );
}

function Skin({ status, selected }) {
  const abnormal = status !== 'Normal';
  return (
    <meshStandardMaterial metalness={0.65} roughness={0.35}
      color={abnormal ? COLORS[status] : selected ? '#38bdf8' : '#64748b'}
      emissive={selected ? '#0ea5e9' : abnormal ? COLORS[status] : '#000000'}
      emissiveIntensity={selected ? 0.45 : abnormal ? 0.3 : 0} />
  );
}

function Indicator({ position, status }) {
  const ref = useRef();
  useFrame(({ clock }) => {
    ref.current.scale.setScalar(status === 'Normal' ? 1 : 1 + 0.45 * Math.abs(Math.sin(clock.elapsedTime * 4)));
  });
  return (
    <mesh ref={ref} position={position}>
      <sphereGeometry args={[0.11, 16, 16]} />
      <meshBasicMaterial color={COLORS[status]} />
    </mesh>
  );
}

const ALONG_X = [0, 0, Math.PI / 2];

export default function MachineModel({ live, selected, onSelect }) {
  const root = useRef();
  const shaft = useRef();
  const fan = useRef();
  const running = live?.reading.status === 'Running';

  useFrame(({ clock }, delta) => {
    if (!live) return;
    // visual speed is scaled down so rotation stays readable
    const speed = running ? Math.min(14, 1.5 + Math.log10(1 + live.reading.rpm) * 2) : 0;
    shaft.current.rotation.x += speed * delta;
    fan.current.rotation.x += speed * 1.4 * delta;
    const shake = running && live.health.sensor_status.vibration !== 'Normal'
      ? Math.min(0.04, live.reading.vibration * 0.004) : 0;
    root.current.position.y = Math.sin(clock.elapsedTime * 45) * shake;
  });

  const part = (id) => ({ id, live, selected, onSelect });
  const state = live?.health.status === 'Healthy' ? 'Healthy' : live?.health.status || 'Healthy';

  return (
    <group>
      <mesh position={[0, -1.15, 0]}>
        <boxGeometry args={[7, 0.25, 2.6]} />
        <meshStandardMaterial color="#1e293b" metalness={0.5} roughness={0.6} />
      </mesh>
      {/* status strip */}
      <mesh position={[0, -1.15, 1.31]}>
        <boxGeometry args={[6.6, 0.09, 0.03]} />
        <meshBasicMaterial color={COLORS[state]} />
      </mesh>

      <group ref={root}>
        <Part {...part('motor')} position={[-1.8, 0, 0]}>{(skin) => (<>
          <mesh rotation={ALONG_X}><cylinderGeometry args={[0.75, 0.75, 1.7, 32]} />{skin}</mesh>
          {[-0.55, -0.3, -0.05, 0.2, 0.45].map((x) => (
            <mesh key={x} position={[x, 0, 0]} rotation={ALONG_X}><cylinderGeometry args={[0.84, 0.84, 0.07, 32]} />{skin}</mesh>))}
          <mesh position={[0, 0.9, 0]}><boxGeometry args={[0.6, 0.3, 0.6]} />{skin}</mesh>
          <mesh position={[0, -0.85, 0]}><boxGeometry args={[1.4, 0.35, 1.2]} />{skin}</mesh>
        </>)}</Part>

        <Part {...part('fan')} position={[-3.05, 0, 0]}>{(skin) => (<>
          <group ref={fan}>
            {[0, 1, 2, 3, 4, 5].map((i) => (
              <group key={i} rotation={[(i * Math.PI) / 3, 0, 0]}>
                <mesh position={[0, 0.38, 0]} rotation={[0, 0.5, 0]}><boxGeometry args={[0.06, 0.55, 0.24]} />{skin}</mesh>
              </group>))}
            <mesh rotation={ALONG_X}><cylinderGeometry args={[0.16, 0.16, 0.25, 20]} />{skin}</mesh>
          </group>
          <mesh rotation={[0, Math.PI / 2, 0]}><torusGeometry args={[0.76, 0.05, 10, 40]} />{skin}</mesh>
        </>)}</Part>

        <Part {...part('shaft')}>{(skin) => (
          <group ref={shaft}>
            <mesh rotation={ALONG_X}><cylinderGeometry args={[0.14, 0.14, 3.6, 20]} />{skin}</mesh>
            <mesh position={[-0.35, 0, 0]} rotation={ALONG_X}><cylinderGeometry args={[0.34, 0.34, 0.3, 8]} />{skin}</mesh>
            <mesh position={[-0.35, 0.36, 0]}><boxGeometry args={[0.18, 0.12, 0.12]} />{skin}</mesh>
          </group>)}</Part>

        <Part {...part('bearings')}>{(skin) => [-0.75, 0.15].map((x) => (
          <group key={x} position={[x, 0, 0]}>
            <mesh rotation={[0, Math.PI / 2, 0]}><torusGeometry args={[0.27, 0.12, 14, 32]} />{skin}</mesh>
            <mesh position={[0, -0.68, 0]}><boxGeometry args={[0.28, 0.65, 0.7]} />{skin}</mesh>
          </group>))}</Part>

        <Part {...part('gearbox')} position={[0.85, 0, 0]}>{(skin) => (<>
          <mesh><boxGeometry args={[0.8, 1.1, 1.1]} />{skin}</mesh>
          <mesh position={[0, 0.65, 0]}><cylinderGeometry args={[0.12, 0.12, 0.2, 16]} />{skin}</mesh>
          <mesh position={[0, -0.8, 0]}><boxGeometry args={[0.7, 0.5, 0.9]} />{skin}</mesh>
        </>)}</Part>

        <Part {...part('body')} position={[2.15, 0, 0]}>{(skin) => (<>
          <mesh rotation={ALONG_X}><cylinderGeometry args={[0.9, 0.9, 0.9, 40]} />{skin}</mesh>
          <mesh position={[0, 1.15, 0]}><cylinderGeometry args={[0.28, 0.28, 0.8, 24]} />{skin}</mesh>
          <mesh position={[0, 1.55, 0]}><cylinderGeometry args={[0.42, 0.42, 0.12, 24]} />{skin}</mesh>
          <mesh position={[0.75, 0, 0]} rotation={ALONG_X}><cylinderGeometry args={[0.35, 0.35, 0.7, 24]} />{skin}</mesh>
          <mesh position={[0, -0.9, 0]}><boxGeometry args={[0.9, 0.3, 1.2]} />{skin}</mesh>
        </>)}</Part>

        <Indicator position={[-1.8, 1.25, 0]} status={partStatus('motor', live)} />
        <Indicator position={[-0.75, 0.62, 0]} status={partStatus('bearings', live)} />
        <Indicator position={[0.85, 1, 0]} status={partStatus('gearbox', live)} />
        <Indicator position={[2.15, 1.85, 0]} status={partStatus('body', live)} />
      </group>
    </group>
  );
}
