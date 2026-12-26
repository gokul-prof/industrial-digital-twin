
import axios from 'axios';

export const token = () => sessionStorage.getItem('token');

export const logout = () => {
  sessionStorage.removeItem('token');
  window.location.assign('/login');
};

// Render Backend API connection
export const api = axios.create({
  baseURL: 'https://industrial-digital-twin.onrender.com/api',
  timeout: 30000,
});

// Attach authentication token to requests
api.interceptors.request.use((config) => {
  const authToken = token();

  if (authToken) {
    config.headers.Authorization = `Bearer ${authToken}`;
  }

  return config;
});

// Handle API response errors
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (
      error.response?.status === 401 &&
      !error.config?.url?.includes('/auth/')
    ) {
      logout();
    }

    return Promise.reject(error);
  },
);

// Display readable error messages
export const errorText = (error) => {
  const detail = error.response?.data?.detail;

  if (Array.isArray(detail)) {
    return detail
      .map((item) => `${item.loc.at(-1)}: ${item.msg}`)
      .join(', ');
  }

  return (
    detail ||
    (error.response
      ? `Request failed (${error.response.status})`
      : 'Cannot reach the backend')
  );
};

// Download reports and files
export async function download(url, params, filename) {
  const { data } = await api.get(url, {
    params,
    responseType: 'blob',
  });

  const link = document.createElement('a');
  link.href = URL.createObjectURL(data);
  link.download = filename;

  document.body.appendChild(link);
  link.click();
  link.remove();

  URL.revokeObjectURL(link.href);
}
