import { mkdir, writeFile } from 'node:fs/promises'
import { Resvg } from '@resvg/resvg-js'
const base = '<rect width="180" height="128" rx="12" fill="#f0f5f0"/>'
const leaf =
  '<path d="M35 96Q22 28 139 18Q155 87 35 96Z" fill="#6fae6f"/><path d="M27 105 124 34m-66 45-8-26m30 8-3-23m-6 32 29 6m-6-25 26 4" fill="none" stroke="#e4efcb" stroke-width="2.5" stroke-linecap="round"/>'
const figures = {
  whole:
    '<path d="M89 110V36" stroke="#46845a" stroke-width="5"/><path d="M88 82Q36 84 37 48Q77 44 88 82m4-16q45 2 47-37-39 1-47 37M87 44Q58 31 75 12q24 7 12 32" fill="#70ac76"/><path d="M52 112q38-12 78 0" fill="none" stroke="#bdc6b3" stroke-width="3"/><g stroke="#9ba99e" stroke-width="2.5" fill="none"><path d="M22 36V16h20m96 0h20v20M22 93v20h20m96 0h20V93"/></g>',
  detail:
    leaf +
    '<path d="M89 49q16-9 23 7l-8 14q-21 2-15-21Z" fill="#a57b50"/><path d="m65 76 7-10 10 5-3 11Z" fill="#a57b50"/><circle cx="103" cy="61" r="29" fill="none" stroke="#ffffff" stroke-width="4"/><path d="m126 82 18 20" stroke="#ffffff" stroke-width="8" stroke-linecap="round"/>',
  reverse:
    leaf.replace('#6fae6f', '#a5bf84').replace('#e4efcb', '#5a8e5e') +
    '<path d="M139 75q25-25 12-47m-9 7 9-7 9 7" fill="none" stroke="#3f8060" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>',
}
const src = new URL('../apps/client/src/art/guidance/', import.meta.url),
  target = new URL('../apps/client/src/static/guidance/', import.meta.url)
await mkdir(src, { recursive: true })
await mkdir(target, { recursive: true })
for (const [name, shape] of Object.entries(figures)) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="180" height="128" viewBox="0 0 180 128">${base}${shape}</svg>`
  await writeFile(new URL(name + '.svg', src), svg)
  await writeFile(
    new URL(name + '.png', target),
    new Resvg(svg, { fitTo: { mode: 'width', value: 360 } }).render().asPng(),
  )
}
console.log('Generated three original capture guidance diagrams.')
