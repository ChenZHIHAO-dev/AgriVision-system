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
      "export * from './apps/client/src/lib/cropChoice.ts'; export { statusLabel } from './apps/client/src/lib/options.ts'; export { default as RecognitionResult } from './apps/client/src/components/RecognitionResult.vue'; export { createApp, h, nextTick, ref } from 'vue'",
    resolveDir: process.cwd(),
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"', 'import.meta.env.BASE_URL': '"/"' },
  plugins: [
    {
      name: 'crop-confirm-components',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]api\.ts$/ }, () => ({
          contents: 'export const imageUrl=(record)=>record.images.at(-1)?.url || ""',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (!filename.endsWith('RecognitionResult.vue'))
            return { contents: 'export default { render: () => null }', loader: 'js' }
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'crop-confirm-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'image', 'input'].includes(tag),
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

const options = [
  { id: 'maize', name: '玉米', aliases: ['苞谷', '包谷'], supported: true },
  { id: 'wheat', name: '小麦', aliases: ['麦子'], supported: true },
  { id: 'radish', name: '萝卜', supported: false },
]

test('crop search matches names, aliases and ids and an empty query lists every crop', () => {
  const { filterCropOptions } = load()
  assert.deepEqual(filterCropOptions(options, ''), options)
  assert.deepEqual(
    filterCropOptions(options, '  ').map((item) => item.id),
    ['maize', 'wheat', 'radish'],
  )
  assert.deepEqual(
    filterCropOptions(options, '麦').map((item) => item.id),
    ['wheat'],
  )
  assert.deepEqual(
    filterCropOptions(options, '苞谷').map((item) => item.id),
    ['maize'],
  )
  assert.deepEqual(
    filterCropOptions(options, 'RAD').map((item) => item.id),
    ['radish'],
  )
  assert.deepEqual(filterCropOptions(options, '水稻'), [])
})

test('a later crop request makes an earlier answer stale', () => {
  const { cropRequestGuard } = load()
  const guard = cropRequestGuard()
  const first = guard.begin()
  assert.equal(guard.isCurrent(first), true)
  const second = guard.begin()
  assert.equal(guard.isCurrent(first), false)
  assert.equal(guard.isCurrent(second), true)
})

test('status labels name an unverified organ check and an unsupported crop without asking for a retake', () => {
  const { statusLabel } = load()
  assert.equal(statusLabel('needs_leaf_photo', 'organ_not_verified'), '暂无法验证叶片')
  assert.equal(statusLabel('needs_leaf_photo', 'leaf_photo_needed'), '请补充叶片近照')
  assert.equal(statusLabel('awaiting_crop_confirmation'), '待确认作物')
  assert.equal(statusLabel('unsupported_crop_disease'), '暂不支持')
})

function routing(overrides = {}) {
  return {
    crop_id: 'maize',
    crop_name: '玉米',
    crop_source: 'model',
    crop_candidates: [
      { id: 'maize', name: '玉米', score: 0.93 },
      { id: 'wheat', name: '小麦', score: 0.04 },
    ],
    crop_score: 0.93,
    crop_model_version: 'crop-1',
    organ: 'leaf',
    organ_name: '叶片',
    organ_source: 'model',
    organ_status: 'recognized',
    organ_score: 0.88,
    organ_verified: true,
    decision: 'auto_routing_disabled',
    stop_reason: 'awaiting_user_confirmation',
    expert_ready: true,
    ...overrides,
  }
}

function caseRecord(status, route, outcome) {
  const receipt = {
    status,
    image_received: true,
    image_count: 1,
    outcome,
    summary: '已识别作物',
    candidates: [],
    model_version: null,
    disease_id: null,
    experimental: false,
    next_steps: ['可先确认或更正作物，继续描述症状并查阅资料'],
    image_results: [
      {
        image_id: 'photo-one',
        image_index: 1,
        status,
        title: '已识别为玉米',
        model_version: null,
        candidates: [],
        quality_issues: [],
        routing: route,
      },
    ],
  }
  return {
    id: 'case-one',
    crop: 'maize',
    crop_name: '玉米',
    created_at: '2026-12-22T00:00:00Z',
    updated_at: '2026-12-22T00:00:00Z',
    status,
    title: '已识别为玉米，确认后开始识别病害',
    candidates: [],
    disease_id: null,
    is_demo: false,
    images: [{ id: 'photo-one', quality: { issues: [] } }],
    advice: { summary: '确认作物后识别', actions: [], products: [], sources: [] },
    recognition: receipt,
  }
}

async function render(record, extra = {}) {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, nextTick, ref, RecognitionResult } = load()
  const state = ref(record),
    busy = ref(false),
    calls = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(RecognitionResult, {
        record: state.value,
        receipt: state.value.recognition,
        busy: busy.value,
        cropOptions: options,
        ...extra,
        onConfirmCrop: (image, crop, manualTrial, leafConfirmed) =>
          calls.push([image, crop, manualTrial, leafConfirmed]),
      }),
  })
  const close = async () => {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, value] of originals)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
  app.mount(host)
  return { host, calls, state, busy, nextTick, close }
}
const labels = (host) =>
  [...host.querySelectorAll('.crop-confirmation button, .crop-correction button')].map((item) =>
    item.textContent.trim(),
  )

test('a confident crop offers confirm-and-identify and change-crop instead of identifying automatically', async () => {
  const view = await render(caseRecord('awaiting_crop_confirmation', routing()))
  const { host, calls, nextTick } = view
  try {
    assert.equal(host.querySelector('.result-state').textContent.includes('待确认作物'), true)
    const group = host.querySelector('[aria-label="确认照片中的作物"]')
    assert.ok(group)
    assert.deepEqual(labels(group), ['确认玉米并识别', '更换作物'])
    assert.equal(host.querySelector('[aria-label="更正照片中的作物"]'), null)
    assert.equal(
      host.querySelector('.photo-route').textContent.replace(/\s+/g, ''),
      '照片可能是玉米（作物判断分数93%）·叶片（部位判断分数88%）·模型判断',
    )
    assert.deepEqual(calls, [])
    group.querySelector('.button.primary').click()
    assert.deepEqual(calls, [['photo-one', 'maize', undefined, false]])
    group.querySelector('.button.quiet').click()
    await nextTick()
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    assert.deepEqual(
      [...list.querySelectorAll('button')].map((item) => item.textContent.trim()),
      ['玉米', '小麦', '萝卜暂不支持', '不确定/其他'],
    )
    list.querySelectorAll('button')[1].click()
    assert.deepEqual(calls.at(-1), ['photo-one', 'wheat', undefined, false])
  } finally {
    await view.close()
  }
})

test('an uncertain crop shows a searchable list and an unsure option without submitting the first candidate', async () => {
  const record = caseRecord(
    'needs_crop_confirmation',
    routing({
      crop_id: null,
      crop_name: '作物待确认',
      crop_score: null,
      decision: 'crop_uncertain',
      stop_reason: 'crop_not_confirmed',
    }),
    'crop_confirmation_needed',
  )
  const view = await render(record)
  const { host, calls, nextTick } = view
  try {
    assert.equal(host.querySelector('[aria-label="确认照片中的作物"]'), null)
    assert.deepEqual(calls, [])
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    assert.ok(list && list.querySelector('.crop-search'))
    // The list is already open, so no separate "手动核对作物" toggle is offered.
    assert.equal(
      [...host.querySelectorAll('.crop-correction > .text-button')].some((item) =>
        item.textContent.includes('手动核对作物'),
      ),
      false,
    )
    const search = list.querySelector('.crop-search')
    search.value = '麦'
    search.dispatchEvent(new window.Event('input'))
    await nextTick()
    assert.deepEqual(
      [...list.querySelectorAll('button')].map((item) => item.textContent.trim()),
      ['小麦', '不确定/其他'],
    )
    search.value = '番茄'
    search.dispatchEvent(new window.Event('input'))
    await nextTick()
    assert.equal(list.textContent.includes('没有匹配的作物'), true)
    search.value = ''
    search.dispatchEvent(new window.Event('input'))
    await nextTick()
    ;[...list.querySelectorAll('button')].at(-1).click()
    assert.deepEqual(calls, [['photo-one', 'other', undefined, false]])
  } finally {
    await view.close()
  }
})

test('an unverified organ check is reported as unavailable verification, with no leaf checkbox for ordinary use', async () => {
  const route = routing({
    organ: 'unknown',
    organ_name: '部位待判断',
    organ_status: 'unvalidated',
    organ_score: null,
    organ_verified: false,
    decision: 'auto_routing_disabled',
    stop_reason: 'organ_not_model_certified',
  })
  const view = await render(caseRecord('needs_leaf_photo', route, 'organ_not_verified'))
  const { host, calls } = view
  try {
    assert.equal(host.querySelector('.result-state').textContent.includes('暂无法验证叶片'), true)
    assert.equal(host.querySelector('.result-state').textContent.includes('请补充叶片近照'), false)
    assert.equal(host.textContent.includes('我确认这是该作物的清晰叶片照片'), false)
    assert.equal(host.querySelector('[aria-label="更正照片中的作物"]'), null)
    assert.deepEqual(calls, [])
  } finally {
    await view.close()
  }
})

test('only the local administrator trial shows the leaf confirmation, unchecked, bound to the current photo and crop', async () => {
  const route = () =>
    routing({
      organ: 'unknown',
      organ_name: '部位待判断',
      organ_source: 'model',
      organ_status: 'unvalidated',
      organ_score: null,
      organ_verified: false,
      decision: 'organ_uncertain',
      stop_reason: 'organ_not_model_certified',
    })
  const view = await render(caseRecord('needs_leaf_photo', route(), 'organ_not_verified'), {
    leafConfirmation: true,
  })
  const { host, calls, state, nextTick } = view
  try {
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    const box = list.querySelector('[aria-pressed]')
    assert.equal(box.textContent.includes('我确认这是该作物的清晰叶片照片'), true)
    assert.equal(box.getAttribute('aria-pressed'), 'false')
    // Unchecked: the crop is confirmed only, and the leaf statement is not claimed.
    list.querySelectorAll('button')[1].click()
    assert.deepEqual(calls.at(-1), ['photo-one', 'maize', undefined, false])
    box.click()
    await nextTick()
    assert.equal(box.getAttribute('aria-pressed'), 'true')
    // The checked state is also visible in the label, independently of button styling.
    assert.equal(box.textContent.includes('✓'), true)
    list.querySelectorAll('button')[2].click()
    assert.deepEqual(calls.at(-1), ['photo-one', 'wheat', undefined, true])
    // A later answer for another crop, or another photo, needs a fresh confirmation.
    state.value = caseRecord(
      'needs_leaf_photo',
      { ...route(), crop_id: 'wheat', crop_name: '小麦' },
      'organ_not_verified',
    )
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'false')
    host.querySelector('[aria-pressed]').click()
    await nextTick()
    state.value = {
      ...caseRecord('needs_leaf_photo', route(), 'organ_not_verified'),
      images: [{ id: 'photo-two', quality: { issues: [] } }],
    }
    state.value.recognition.image_results[0].image_id = 'photo-two'
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'false')
    // A photo the model judged not to be a leaf cannot be confirmed as one.
    state.value = caseRecord(
      'needs_leaf_photo',
      routing({
        organ: 'edible_organ',
        organ_name: '果实或根',
        decision: 'organ_mismatch',
        stop_reason: 'organ_not_leaf',
      }),
      'leaf_photo_needed',
    )
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]'), null)
  } finally {
    await view.close()
  }
})
