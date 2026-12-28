// Inspect static JS/CSS import closures; lazy imports and model assets are excluded.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';

const root = process.argv.slice(2).find((arg) => !arg.startsWith('--')) ?? 'dist';
const check = process.argv.includes('--check');
const limitsKiB = { Home: 150, Research: 165 };
const manifest = JSON.parse(readFileSync(join(root, '.vite/manifest.json'), 'utf8'));
const entry = 'index.html';
const studio = 'src/pages/StudioPage.tsx';
const routes = {
  Home: [entry, 'src/pages/HomePage.tsx'],
  Research: [entry, studio, 'src/components/visualizations/ResearchDashboard.tsx'],
  'Grad-CAM': [entry, studio, 'src/components/visualizations/GradCamView.tsx'],
  'Model Lab': [entry, studio, 'src/components/visualizations/ModelLabView.tsx'],
};
for (const [route, keys] of Object.entries(routes)) {
  const seen = new Set();
  const files = new Set();
  function visit(key) {
    if (seen.has(key)) return;
    seen.add(key);
    const chunk = manifest[key];
    if (!chunk) throw new Error(`Manifest missing ${key}`);
    for (const file of [chunk.file, ...(chunk.css ?? [])]) {
      if (/\.(js|css)$/.test(file)) files.add(file);
    }
    for (const dependency of chunk.imports ?? []) visit(dependency);
  }
  keys.forEach(visit);
  let raw = 0;
  let gzip = 0;
  for (const file of files) {
    const bytes = readFileSync(join(root, file));
    raw += bytes.length;
    gzip += gzipSync(bytes, { level: 9 }).length;
  }
  const limit = limitsKiB[route];
  if (check && limit && gzip > limit * 1024) {
    console.error(`${route} exceeds its ${limit} KiB gzip budget`);
    process.exitCode = 1;
  }
  console.log(
    `${route}: ${files.size} files · ${(raw / 1024).toFixed(1)} KiB raw · ${(gzip / 1024).toFixed(1)} KiB gzip`,
  );
}
