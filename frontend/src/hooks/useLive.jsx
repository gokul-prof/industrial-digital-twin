import { createContext, useContext, useEffect, useState } from 'react';
import { token } from '../services/api';
import { useApi } from './useApi';

const LiveContext = createContext(null);
export const useLive = () => useContext(LiveContext);

export function LiveProvider({ children }) {
  const [snapshot, setSnapshot] = useState({ running: false, machines: [] });
  const [connected, setConnected] = useState(false);
  const [selected, setSelected] = useState(null);
  const [version, setVersion] = useState(0);
  const machinesReq = useApi('/machines', undefined, `${version}:${snapshot.machines.length}`);

  useEffect(() => {
    let socket;
    let timer;
    let closed = false;
    const connect = () => {
      const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
      socket = new WebSocket(`${scheme}://${window.location.host}/ws/live`);
      socket.onopen = () => socket.send(token());
      socket.onmessage = (e) => { setSnapshot(JSON.parse(e.data)); setConnected(true); };
      socket.onclose = () => {
        setConnected(false);
        if (!closed) timer = setTimeout(connect, 2000);
      };
    };
    connect();
    return () => { closed = true; clearTimeout(timer); socket.close(); };
  }, []);

  const machines = machinesReq.data || [];
  const machine = machines.find((m) => m.id === selected) || machines[0];
  const live = snapshot.machines.find((m) => m.machine_id === machine?.id);
  // changes on every new reading; pages use it to refresh history
  const tick = snapshot.machines.map((m) => m.timestamp).sort().at(-1);
  const name = (id) => machines.find((m) => m.id === id)?.code || `#${id}`;

  const value = {
    snapshot, setSnapshot, connected, machines, machine, live, tick, name,
    select: setSelected,
    refreshMachines: () => setVersion((v) => v + 1),
    loading: machinesReq.loading, error: machinesReq.error,
  };
  return <LiveContext.Provider value={value}>{children}</LiveContext.Provider>;
}
