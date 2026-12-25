import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api, errorText } from '../services/api';

export default function Login() {
  const [form, setForm] = useState({ username: 'admin', password: '' });
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      const { data } = await api.post('/auth/login', form);
      sessionStorage.setItem('token', data.access_token);
      navigate('/');
    } catch (err) { setError(errorText(err)); setBusy(false); }
  };

  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <form onSubmit={submit} className="card w-full max-w-sm space-y-3 !p-6">
        <div>
          <h1 className="text-lg font-semibold text-cyan-300">Industrial Digital Twin</h1>
          <p className="text-sm text-slate-400">Sign in to the monitoring console</p>
        </div>
        {['username', 'password'].map((k) => (
          <label key={k} className="block">
            <span className="label">{k}</span>
            <input className="input mt-1 w-full" required type={k === 'password' ? 'password' : 'text'}
              value={form[k]} onChange={(e) => setForm({ ...form, [k]: e.target.value })} />
          </label>))}
        {error && <p role="alert" className="text-sm text-red-300">{error}</p>}
        <button className="btn btn-primary w-full" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
      </form>
    </div>
  );
}
