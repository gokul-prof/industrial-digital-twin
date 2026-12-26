
import { createContext, useContext, useEffect, useState } from 'react';
import { token } from '../services/api';
import { useApi } from './useApi';

const LiveContext = createContext(null);

export const useLive = () => useContext(LiveContext);

const BACKEND_WS_URL = 'wss://industrial-digital-twin.onrender.com/ws/live';

export function LiveProvider({ children }) {
  const [snapshot, setSnapshot] = useState({
    running: false,
    machines: [],
  });

  const [connected, setConnected] = useState(false);
  const [selected, setSelected] = useState(null);
  const [version, setVersion] = useState(0);

  const machinesReq = useApi(
    '/machines',
    undefined,
    `${version}:${snapshot.machines.length}`
  );

  useEffect(() => {
    let socket;
    let timer;
    let closed = false;

    const connect = () => {
      if (closed) return;

      socket = new WebSocket(BACKEND_WS_URL);

      socket.onopen = () => {
        const authToken = token();
        socket.send(authToken || '');
      };

      socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setSnapshot(data);
          setConnected(true);
        } catch (error) {
          console.error('WebSocket message error:', error);
        }
      };

      socket.onerror = (error) => {
        console.error('WebSocket connection error:', error);
      };

      socket.onclose = () => {
        setConnected(false);

        if (!closed) {
          timer = setTimeout(connect, 5000);
        }
      };
    };

    connect();

    return () => {
      closed = true;
      clearTimeout(timer);

      if (socket) {
        socket.close();
      }
    };
  }, []);

  const machines = machinesReq.data || [];

  const machine =
    machines.find((m) => m.id === selected) || machines[0];

  const live = snapshot.machines.find(
    (m) => m.machine_id === machine?.id
  );

  const tick = snapshot.machines
    .map((m) => m.timestamp)
    .sort()
    .at(-1);

  const name = (id) =>
    machines.find((m) => m.id === id)?.code || `#${id}`;

  const value = {
    snapshot,
    setSnapshot,
    connected,
    machines,
    machine,
    live,
    tick,
    name,
    select: setSelected,
    refreshMachines: () => setVersion((v) => v + 1),
    loading: machinesReq.loading,
    error: machinesReq.error,
  };

  return (
    <LiveContext.Provider value={value}>
      {children}
    </LiveContext.Provider>
  );
}
