import { useCallback, useEffect, useRef, useState } from 'react';
import { api, errorText } from '../services/api';

/** GET a resource; refetches when url, params or `refresh` change. Keeps old data while reloading. */
export function useApi(url, params, refresh) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const latest = useRef(0);
  const key = url ? `${url}|${JSON.stringify(params || {})}` : null;

  const load = useCallback(async () => {
    if (!url) return;
    const id = ++latest.current;
    try {
      const { data } = await api.get(url, { params });
      if (id === latest.current) setState({ data, error: null, loading: false, key });
    } catch (e) {
      if (id === latest.current) setState((s) => ({ ...s, error: errorText(e), loading: false }));
    }
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { load(); }, [load, refresh]);
  // never show another machine's data while the new request is in flight
  const stale = state.key && state.key !== key;
  return { ...state, data: stale ? null : state.data, loading: state.loading || !!stale, reload: load };
}
