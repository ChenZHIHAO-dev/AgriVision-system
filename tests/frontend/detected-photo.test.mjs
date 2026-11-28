import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { build } from 'esbuild'
import { compileScript, parse } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'
const compiled = await build({
  stdin: {
    contents:
      "export * from './apps/client/src/lib/detectedPhoto.ts'; export { default as DetectedPhoto } from './apps/client/src/components/DetectedPhoto.vue'; export { default as RecognitionResult } from './apps/client/src/components/RecognitionResult.vue'; export { createApp, h, nextTick, ref } from 'vue'",
    resolveDir: process.cwd(),
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"', 'import.meta.env.BASE_URL': '"/"' },
  plugins: [
    {
      name: 'detected-photo-components',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]api\.ts$/ }, () => ({
          contents: 'export const imageUrl=(record)=>record.images.at(-1)?.url || ""',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (!['DetectedPhoto.vue', 'RecognitionResult.vue'].includes(path.basename(filename)))
            return { contents: 'export default {render:()=>null}', loader: 'js' }
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'detected-photo-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'image'].includes(tag),
                },
              },
            }).content,
            loader: 'ts',
            resolveDir: path.dirname(filename),
          }
        })
      },
    },
  ],
})
function load() {
  const module = { exports: {} }
  new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
    module,
    module.exports,
    createRequire(import.meta.url),
  )
  return module.exports
}
const evidence = (dimensions = { image_width: 100, image_height: 200 }) => ({
  image_id: 'last',
  image_index: 2,
  status: 'identified',
  title: '疑似病斑',
  model_version: 'detector',
  candidates: [],
  quality_issues: [],
  prediction_type: 'lesion_detection',
  box_format: 'normalized_xyxy',
  ...dimensions,
  detections: [{ id: 'lesion', name: '叶枯病斑', score: 0.8, box: [0.1, 0.2, 0.6, 0.8] }],
})
test('lesion boxes map into portrait and landscape aspectFit pixels without letterbox offsets', () => {
  const { aspectFitRect, detectionBoxes } = load()
  assert.deepEqual(aspectFitRect({ width: 400, height: 300 }, { width: 100, height: 200 }), {
    left: 125,
    top: 0,
    width: 150,
    height: 300,
  })
  assert.deepEqual(
    detectionBoxes({ width: 400, height: 300 }, evidence()).map(({ left, top, width, height }) => [
      left,
      top,
      width,
      height,
    ]),
    [[140, 60, 75, 180.00000000000003]],
  )
  const landscape = detectionBoxes(
    { width: 400, height: 300 },
    evidence({ image_width: 800, image_height: 200 }),
  )[0]
  assert.equal(landscape.left, 40)
  assert.equal(landscape.top, 120)
  assert.equal(landscape.width, 200)
  assert.ok(Math.abs(landscape.height - 60) < 1e-9)
  assert.deepEqual(detectionBoxes({ width: 0, height: 0 }, evidence()), [])
})
test('missing, empty, invalid or non-detection evidence never creates a lesion overlay', () => {
  const { detectionBoxes } = load(),
    frame = { width: 400, height: 300 }
  for (const value of [
    undefined,
    { ...evidence(), detections: [] },
    { ...evidence(), prediction_type: undefined },
    { ...evidence(), box_format: undefined },
    { ...evidence(), image_width: 0 },
    { ...evidence(), image_height: NaN },
  ])
    assert.deepEqual(detectionBoxes(frame, value), [])
  for (const box of [
    [0.5, 0.2, 0.1, 0.8],
    [-0.1, 0.2, 0.6, 0.8],
    [0.1, 0.2, 1.1, 0.8],
    [0.1, NaN, 0.6, 0.8],
    [0.1, 0.2, 0.6],
  ])
    assert.deepEqual(
      detectionBoxes(frame, { ...evidence(), detections: [{ ...evidence().detections[0], box }] }),
      [],
    )
})
test('result photo uses only its matching image_id and retains the original no-box image', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of [
    'window',
    'document',
    'Element',
    'SVGElement',
    'HTMLElement',
    'Node',
    'uni',
  ]) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value:
        name === 'uni'
          ? {
              createSelectorQuery() {
                return {
                  in() {
                    return this
                  },
                  select() {
                    return this
                  },
                  boundingClientRect(callback) {
                    callback({ width: 400, height: 300 })
                    return this
                  },
                  exec() {},
                }
              },
              onWindowResize() {},
              offWindowResize() {},
            }
          : name === 'window'
            ? window
            : window[name],
    })
  }
  const { createApp, h, nextTick, ref, RecognitionResult } = load()
  const receipt = ref({
    outcome: 'identified',
    image_results: [{ ...evidence(), image_id: 'first' }, evidence()],
  })
  const record = {
    id: 'case',
    images: [
      { id: 'first', url: 'first.jpg' },
      { id: 'last', url: 'last.jpg' },
    ],
    created_at: '2026-11-28T00:00:00Z',
    status: 'identified',
    candidates: [],
    title: '结果',
    advice: { summary: '观察叶片', actions: [], products: [], sources: [] },
  }
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    setup: () => () => h(RecognitionResult, { record, receipt: receipt.value, busy: false }),
  })
  try {
    app.mount(host)
    await nextTick()
    await nextTick()
    assert.equal(host.querySelector('.detected-photo > image').getAttribute('src'), 'last.jpg')
    assert.equal(host.querySelectorAll('.lesion-box').length, 1)
    assert.match(host.querySelector('.lesion-box').textContent, /疑似病斑/)
    assert.equal(host.querySelector('.lesion-box').style.left, '140px')
    receipt.value = { outcome: 'uncertain', image_results: [{ ...evidence(), image_id: 'first' }] }
    await nextTick()
    assert.equal(host.querySelectorAll('.lesion-box').length, 0)
    assert.equal(host.querySelectorAll('.detected-photo > image').length, 1)
    receipt.value = { outcome: 'uncertain', image_results: [{ ...evidence(), detections: [] }] }
    await nextTick()
    assert.equal(host.querySelectorAll('.lesion-box').length, 0)
  } finally {
    app.unmount()
    window.happyDOM.abort()
    for (const [name, descriptor] of originals)
      descriptor
        ? Object.defineProperty(globalThis, name, descriptor)
        : Reflect.deleteProperty(globalThis, name)
  }
})
