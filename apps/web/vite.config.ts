import { defineConfig } from 'vite';
import { configDefaults } from 'vitest/config';
import react from '@vitejs/plugin-react';

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  worker: { format: 'es' },
  build: {
    manifest: true,
    rollupOptions: {
      output: {
        // Leave application modules under automatic splitting so shared label
        // and explanation utilities cannot pull inference into the homepage.
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('framer-motion')) return 'vendor-framer-motion';
          if (id.includes('lucide-react')) return 'vendor-icons';
          if (id.includes('react-router')) return 'vendor-router';
          if (id.includes('/react/') || id.includes('/react-dom/') || id.includes('scheduler')) {
            return 'vendor-react';
          }
          // Deliberately no catch-all here — anything else (notably
          // @tensorflow/tfjs, ~1MB) must stay under Rollup's own automatic
          // splitting so it keeps loading only behind its real dynamic
          // import boundary (lib/tfjs/model.ts), not eagerly on every page.
          return undefined;
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    // e2e/ holds Playwright specs (a different `test()`/`expect()` global,
    // run via `npm run test:e2e`) — Vitest must never try to collect them.
    exclude: [...configDefaults.exclude, 'e2e/**'],
  },
});
