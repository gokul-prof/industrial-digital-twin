import axios from 'axios';

export const token = () => sessionStorage.getItem('token');
export const logout = () => {
  sessionStorage.removeItem('token');
  window.location.assign('/login');
};

export const api = axios.create({ baseURL: '/api', timeout: 30000 });

api.interceptors.request.use((config) => {
  if (token()) config.headers.Authorization = `Bearer ${token()}`;
  return config;
});

api.interceptors.response.use(
  (r) => r,
  (error) => {
    if (error.response?.status === 401 && !error.config.url.includes('/auth/')) logout();
    return Promise.reject(error);
  },
);

export const errorText = (e) => {
  const d = e.response?.data?.detail;
  if (Array.isArray(d)) return d.map((x) => `${x.loc.at(-1)}: ${x.msg}`).join(', ');
  return d || (e.response ? `Request failed (${e.response.status})` : 'Cannot reach the backend');
};

export async function download(url, params, filename) {
  const { data } = await api.get(url, { params, responseType: 'blob' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(data);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}
