import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Keep base relative so the built assets work when FastAPI serves dist/ from
// any path. Dev server proxies /api to the FastAPI backend so relative fetch
// paths work in both dev and production. TOPO_API points the proxy at
// another backend for a check run (the default is the app's own port).
export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    proxy: {
      '/api': process.env.TOPO_API || 'http://127.0.0.1:8020',
    },
  },
});
