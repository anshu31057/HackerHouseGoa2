import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
  ],

  resolve: {
    alias: {
      '@': path.resolve(__dirname, '.'),
    },
  },

  build: {
    target: 'es2020',
    minify: 'esbuild',

    // Don't spend time calculating gzip sizes
    reportCompressedSize: false,

    // Keep output clean
    emptyOutDir: true,

    rollupOptions: {
      output: {
        manualChunks: {
          vendor: [
            'react',
            'react-dom',
          ],
          icons: [
            'lucide-react',
          ],
          motion: [
            'motion',
          ],
        },
      },
    },
  },

  server: {
    hmr:
      process.env.DISABLE_HMR !== 'true',

    watch:
      process.env.DISABLE_HMR === 'true'
        ? null
        : {},
  },
});