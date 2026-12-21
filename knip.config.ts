import fs from 'node:fs'
import { fileURLToPath } from 'node:url'

const pages = JSON.parse(fs.readFileSync(fileURLToPath(new URL('./apps/client/src/pages.json', import.meta.url)), 'utf8'))
const entries = [
  ...pages.pages.map(page => `src/${page.path}.vue`),
  ...(pages.subPackages ?? []).flatMap(group => group.pages.map(page => `src/${group.root}/${page.path}.vue`)),
]

export default {
  workspaces: {
    '.': { entry: ['scripts/*.mjs'], project: ['scripts/*.mjs'] },
    'apps/client': {
      // Vite's Uni-app plugin executes relative to cwd; analysis must not run it.
      vite: false,
      entry: ['src/main.ts', 'src/App.vue', ...entries, 'src/env.d.ts', 'src/static/audio/recorder-worklet.js', 'vite.config.ts'],
      project: ['src/**/*.{ts,vue,js}', 'vite.config.ts'],
    },
  },
}
