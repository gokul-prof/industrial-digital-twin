import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { LiveProvider } from './hooks/useLive';
import Layout from './layouts/Layout';
import Dashboard from './dashboard/Dashboard';
import Login from './pages/Login';
import Settings from './pages/Settings';
import Datasets from './pages/Datasets';
import Training from './pages/Training';
import Alerts from './pages/Alerts';
import { AnomalyDetection, FailurePrediction, LiveMonitoring, MachineHealth, RulPrediction } from './pages/Monitoring';
import { Analytics, Maintenance, Reports } from './pages/Operations';
import { State } from './components/ui';
import { token } from './services/api';

const DigitalTwin = lazy(() => import('./digital-twin/DigitalTwin')); // three.js loads on demand

const Protected = () => (token() ? <LiveProvider><Layout /></LiveProvider> : <Navigate to="/login" replace />);

export default function App() {
  const pages = {
    live: <LiveMonitoring />,
    datasets: <Datasets />,
    training: <Training />,
    failure: <FailurePrediction />,
    anomaly: <AnomalyDetection />,
    rul: <RulPrediction />,
    health: <MachineHealth />,
    maintenance: <Maintenance />,
    alerts: <Alerts />,
    analytics: <Analytics />,
    reports: <Reports />,
    settings: <Settings />,
    twin: <Suspense fallback={<State loading />}><DigitalTwin /></Suspense>,
  };
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route element={<Protected />}>
          <Route index element={<Dashboard />} />
          {Object.entries(pages).map(([path, element]) => <Route key={path} path={path} element={element} />)}
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
