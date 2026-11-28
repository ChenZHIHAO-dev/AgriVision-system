// Original filled interface glyphs. Line icons remain available for secondary controls.
import { mkdir, writeFile } from 'node:fs/promises'
import { Resvg } from '@resvg/resvg-js'
const shapes = {
  home: '<path d="M3 10.5 12 3l9 7.5V21H3Z"/><path d="M9 17h6v2H9Z" fill="white"/>',
  shield:
    '<path fill-rule="evenodd" d="M8 3h8a2 2 0 0 1 2 2v2h2a2 2 0 0 1 2 2v11H2V9a2 2 0 0 1 2-2h2V5a2 2 0 0 1 2-2Zm0 4h8V5H8Z"/><path d="M11 10h2v3h3v2h-3v3h-2v-3H8v-2h3Z" fill="white"/>',
  camera:
    '<path fill-rule="evenodd" d="m8 4-2 3H4a2 2 0 0 0-2 2v11h20V9a2 2 0 0 0-2-2h-2l-2-3Zm4 5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9Zm0 2a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5Z"/>',
  chat: '<path d="M4 3h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H9l-6 4v-4a2 2 0 0 1-1-2V5a2 2 0 0 1 2-2Z"/><g fill="white"><circle cx="7" cy="11" r="1.25"/><circle cx="12" cy="11" r="1.25"/><circle cx="17" cy="11" r="1.25"/></g>',
  user: '<rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/>',
}
const target = new URL('../apps/client/src/static/icons/solid/', import.meta.url)
const source = new URL('../apps/client/src/art/icons/', import.meta.url)
await mkdir(target, { recursive: true })
await mkdir(source, { recursive: true })
for (const [name, shape] of Object.entries(shapes)) {
  const svg = (color) =>
    `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="${color}">${shape}</svg>`
  await writeFile(new URL(name + '.svg', source), svg('currentColor'))
  const tones = {
    light: '#929695',
    dark: '#a6aaa8',
    'green-light': '#267a5d',
    'green-dark': '#6f9e86',
    white: '#ffffff',
    ...(name === 'shield' ? { 'amber-light': '#267a5d', 'amber-dark': '#bdbdbd' } : {}),
    ...(name === 'chat' ? { 'teal-light': '#267a5d', 'teal-dark': '#bdbdbd' } : {}),
  }
  for (const [tone, color] of Object.entries(tones))
    await writeFile(
      new URL(`${name}-${tone}.png`, target),
      new Resvg(svg(color), { fitTo: { mode: 'width', value: 96 } }).render().asPng(),
    )
}
console.log('Generated five original solid icons for navigation and primary actions.')
