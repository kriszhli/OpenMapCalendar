import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // The vector decoders enter through the optional worker, after Vite's
  // initial dependency scan. Include them to avoid a reload on first tilt.
  optimizeDeps: { include: ['@mapbox/vector-tile', 'pbf'] },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return
          if (id.includes('/three/')) return id.endsWith('three.core.js') ? 'miniature-core' : 'miniature-renderer'
          if (id.includes('leaflet')) return 'leaflet'
          if (id.includes('framer-motion')) return 'motion'
          if (id.includes('react') || id.includes('scheduler')) return 'react-vendor'
          return 'vendor'
        },
      },
    },
  },
  server: {
    host: process.env.HOST || '127.0.0.1',
    // Keep Vite's default exclusions and serve private media only via the API.
    fs: {
      deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/calendar-data.json', '**/calendars/**', '**/photo-inbox/**'],
    },
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${process.env.PORT || 3000}`,
        changeOrigin: false,
      },
    },
  },
})
