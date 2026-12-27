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
      "export * from './apps/client/src/lib/recognitionGuidance.ts'; export * from './apps/client/src/lib/cropChoice.ts'; export * from './apps/client/src/lib/cropCorrection.ts'; export { statusLabel } from './apps/client/src/lib/options.ts'; export { default as RecognitionResult } from './apps/client/src/components/RecognitionResult.vue'; export { default as RecognitionSummary } from './apps/client/src/components/RecognitionSummary.vue'; export { createApp, h, nextTick, ref, isRef } from 'vue'",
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
          if (!/Recognition(Result|Summary)\.vue$/.test(filename))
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

for (const [crop, name] of [
  ['potato', '土豆'],
  ['radish', '萝卜'],
  ['carrot', '胡萝卜'],
]) {
  test(`${crop}: unready organ capability preserves confirmation and offers local actions without submitting`, async () => {
    const route = routing({
      crop_id: crop,
      crop_name: name,
      crop_source: 'user_confirmed',
      organ: 'unknown',
      organ_status: 'unvalidated',
      organ_verified: false,
      stop_reason: 'organ_not_model_certified',
    })
    let back = 0,
      consult = 0,
      vision = 0
    const record = caseRecord('needs_leaf_photo', route, 'organ_not_verified')
    const original = JSON.stringify(record)
    const view = await render(record, {
      onBack: () => back++,
      onConsult: () => consult++,
      onVision: () => vision++,
    })
    try {
      assert.match(view.host.textContent, new RegExp('已保留你确认的' + name))
      assert.match(view.host.textContent, /系统暂不能核实照片部位/)
      assert.equal(view.host.querySelector('[aria-label="确认照片中的作物"]'), null)
      const local = [...view.host.querySelectorAll('.guidance-actions button')]
      assert.equal(local.length, 2)
      local[0].click()
      local[1].click()
      assert.equal(back, 1)
      assert.equal(consult, 1)
      assert.equal(vision, 0)
      assert.deepEqual(view.calls, [])
      assert.equal(JSON.stringify(record), original)
      assert.equal(view.host.textContent.includes('我确认这是该作物的清晰叶片照片'), false)
    } finally {
      await view.close()
    }
  })
  test(`${crop}: per-image uncertain organ differs from unavailable system capability`, async () => {
    const route = routing({
      crop_id: crop,
      crop_name: name,
      crop_source: 'user_confirmed',
      organ: 'unknown',
      organ_source: 'model',
      organ_status: 'uncertain',
      organ_verified: false,
      stop_reason: 'organ_not_model_certified',
    })
    const view = await render(caseRecord('needs_leaf_photo', route, 'organ_not_verified'))
    try {
      assert.match(view.host.textContent, /本图部位未判明/)
      assert.match(view.host.textContent, /补拍一张清晰的叶片近照/)
      assert.equal(view.host.querySelector('.guidance-actions'), null)
      assert.deepEqual(view.calls, [])
    } finally {
      await view.close()
    }
  })
  test(`${crop}: recognized non-leaf and missing expert have distinct explanations`, async () => {
    const route = routing({
      crop_id: crop,
      crop_name: name,
      crop_source: 'user_confirmed',
      organ: 'edible_organ',
      organ_name: '食用部位',
      organ_source: 'model',
      organ_status: 'recognized',
      organ_verified: true,
      stop_reason: 'organ_not_leaf',
    })
    const view = await render(caseRecord('needs_leaf_photo', route, 'leaf_photo_needed'))
    try {
      assert.match(view.host.textContent, /仅支持叶片/)
      view.state.value = caseRecord(
        'unsupported_crop_disease',
        {
          ...route,
          organ: 'leaf',
          organ_name: '叶片',
          stop_reason: 'expert_not_found',
        },
        'unsupported_crop_disease',
      )
      await view.nextTick()
      assert.match(view.host.textContent, /当前未提供该作物的病害专家/)
      assert.deepEqual(view.calls, [])
    } finally {
      await view.close()
    }
  })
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

function installDom() {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const restore = async () => {
    await window.happyDOM.close()
    for (const [name, value] of originals)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
  return { window, restore }
}

async function render(record, extra = {}) {
  const { window, restore } = installDom()
  const { createApp, h, nextTick, ref, isRef, RecognitionResult } = load()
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
        ...Object.fromEntries(
          Object.entries(extra).map(([key, value]) => [key, isRef(value) ? value.value : value]),
        ),
        onConfirmCrop: (image, crop, manualTrial, leafConfirmed) =>
          calls.push([image, crop, manualTrial, leafConfirmed]),
      }),
  })
  const close = async () => {
    app.unmount()
    await restore()
  }
  app.mount(host)
  return { host, calls, state, busy, nextTick, close }
}
const labels = (host) =>
  [...host.querySelectorAll('.crop-confirmation button, .crop-correction button')].map((item) =>
    item.textContent.trim(),
  )

test('photo selection changes per-image controls and clears consent and unsaved crop choices', async () => {
  const record = caseRecord('awaiting_crop_confirmation', routing())
  record.images.push({ id: 'photo-two', quality: { issues: [] } })
  record.recognition.image_results.push({
    ...record.recognition.image_results[0],
    image_id: 'photo-two',
    image_index: 2,
    routing: routing({ crop_id: 'wheat', crop_name: '小麦' }),
  })
  const emitted = []
  const view = await render(record, {
    fieldTrial: true,
    visionAvailable: true,
    onVision: (id) => emitted.push(id),
  })
  try {
    const box = () => view.host.querySelector('.vision-consent [role=checkbox]')
    box().click()
    await view.nextTick()
    view.host.querySelector('[aria-label="选择第1张照片"]').click()
    await view.nextTick()
    assert.match(view.host.querySelector('.selected-photo-label').textContent, /1 \/ 2/)
    assert.equal(box().getAttribute('aria-checked'), 'false')
    assert.match(view.host.querySelector('.photo-route').textContent, /玉米/)
    view.host.querySelector('[aria-label="作物候选前两项"] button').click()
    await view.nextTick()
    assert.equal(view.calls[0][0], 'photo-one')
    assert.deepEqual(emitted, [])
  } finally {
    await view.close()
  }
})

test('external vision is opt-in for one selected photo and resets when the photo changes', async () => {
  const record = caseRecord('awaiting_crop_confirmation', routing())
  const emitted = []
  const view = await render(record, { visionAvailable: true, onVision: (id) => emitted.push(id) })
  try {
    const box = () => view.host.querySelector('.vision-consent [role="checkbox"]')
    const send = () => view.host.querySelector('.vision-consent .button')
    assert.equal(send().disabled, true)
    box().click()
    await view.nextTick()
    assert.equal(send().disabled, false)
    send().click()
    await view.nextTick()
    assert.deepEqual(emitted, ['photo-one'])
    assert.equal(send().disabled, true)
    box().click()
    await view.nextTick()
    view.state.value.images = [{ id: 'photo-two', quality: { issues: [] } }]
    view.state.value.recognition.image_results[0].image_id = 'photo-two'
    await view.nextTick()
    assert.equal(send().disabled, true)
    assert.equal(box().getAttribute('aria-checked'), 'false')
    assert.match(view.host.textContent, /非确诊/)
  } finally {
    await view.close()
  }
})

test('vision consent expires on same-photo crop confirmation, withdrawal and version changes', async () => {
  const record = caseRecord('awaiting_crop_confirmation', routing())
  record.versions = [{ request_id: 'initial', image_id: 'photo-one' }]
  const view = await render(record, { visionAvailable: true })
  try {
    const box = () => view.host.querySelector('.vision-consent [role="checkbox"]')
    const send = () => view.host.querySelector('.vision-consent .button')
    for (const update of [
      () => {
        view.state.value.id = 'case-two'
      },
      () => {
        view.state.value.crop = 'wheat'
      },
      () => {
        view.state.value.versions.push({ request_id: 'reconfirmed', image_id: 'photo-one' })
      },
      () => {
        view.state.value.recognition.image_results[0].routing.crop_source = 'user_declined'
        view.state.value.recognition.image_results[0].routing.crop_id = null
      },
    ]) {
      box().click()
      await view.nextTick()
      assert.equal(send().disabled, false)
      update()
      await view.nextTick()
      assert.equal(send().disabled, true)
      assert.equal(box().getAttribute('aria-checked'), 'false')
    }
  } finally {
    await view.close()
  }
})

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
    assert.equal(host.querySelector('.result-state').textContent.includes('暂不能核实部位'), true)
    assert.equal(host.querySelector('.result-state').textContent.includes('请补充叶片近照'), false)
    assert.equal(host.textContent.includes('我确认这是该作物的清晰叶片照片'), false)
    assert.equal(host.querySelector('[aria-label="更正照片中的作物"]'), null)
    assert.deepEqual(calls, [])
  } finally {
    await view.close()
  }
})

const unverified = () =>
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
const trialCrops = [
  { id: 'maize', name: '玉米' },
  { id: 'wheat', name: '小麦' },
]
const buttons = (host) =>
  [...host.querySelectorAll('.crop-confirmation button, .crop-correction button')].map((item) => ({
    text: item.textContent.trim(),
    disabled: item.disabled,
    pressed: item.getAttribute('aria-pressed'),
    click: () => item.click(),
  }))

test('only the local administrator trial shows the leaf confirmation, bound to the current photo and the selected crop', async () => {
  const view = await render(caseRecord('needs_leaf_photo', unverified(), 'organ_not_verified'), {
    leafConfirmation: true,
    manualTrialCrops: trialCrops,
  })
  const { host, calls, state, nextTick } = view
  try {
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    const box = list.querySelector('[aria-pressed]')
    // Nothing is selected yet: the tick names no crop and cannot be checked.
    assert.equal(box.textContent.includes('先选择作物，再确认这是它的清晰叶片照片'), true)
    assert.equal(box.disabled, true)
    // A trial crop is selected first; the tick then names that crop and only that crop.
    buttons(list)
      .find((item) => item.text === '玉米')
      .click()
    await nextTick()
    assert.deepEqual(calls, [])
    assert.equal(box.disabled, false)
    assert.equal(
      host.querySelector('[aria-pressed]').textContent.includes('我确认这是玉米的清晰叶片照片'),
      true,
    )
    host.querySelector('[aria-pressed]').click()
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'true')
    assert.equal(host.querySelector('[aria-pressed]').textContent.includes('✓'), true)
    // Choosing another crop voids the tick at once: nothing is sent for the new crop unchecked.
    buttons(list)
      .find((item) => item.text === '小麦')
      .click()
    await nextTick()
    assert.deepEqual(calls, [])
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'false')
    assert.equal(
      host.querySelector('[aria-pressed]').textContent.includes('我确认这是小麦的清晰叶片照片'),
      true,
    )
    host.querySelector('[aria-pressed]').click()
    await nextTick()
    buttons(list)
      .find((item) => item.text === '确认小麦并识别')
      .click()
    assert.deepEqual(calls, [['photo-one', 'wheat', undefined, true]])
    // Another photo needs a fresh selection and confirmation.
    state.value = {
      ...caseRecord('needs_leaf_photo', unverified(), 'organ_not_verified'),
      images: [{ id: 'photo-two', quality: { issues: [] } }],
    }
    state.value.recognition.image_results[0].image_id = 'photo-two'
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'false')
    assert.equal(host.querySelector('[aria-pressed]').disabled, true)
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

test('a crop without a trial expert, and the unsure choice, never carry the leaf confirmation', async () => {
  const view = await render(caseRecord('needs_leaf_photo', unverified(), 'organ_not_verified'), {
    leafConfirmation: true,
    manualTrialCrops: trialCrops,
  })
  const { host, calls, nextTick } = view
  try {
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    buttons(list)
      .find((item) => item.text === '玉米')
      .click()
    await nextTick()
    host.querySelector('[aria-pressed]').click()
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'true')
    // "暂不支持" has no trial expert: it is sent at once and without the leaf mark.
    buttons(list)
      .find((item) => item.text === '萝卜暂不支持')
      .click()
    assert.deepEqual(calls.at(-1), ['photo-one', 'radish', undefined, false])
    buttons(list)
      .find((item) => item.text === '不确定/其他')
      .click()
    assert.deepEqual(calls.at(-1), ['photo-one', 'other', undefined, false])
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'true')
  } finally {
    await view.close()
  }
})

test('the correction panel and search reset when the record changes or its result is updated', async () => {
  const first = {
    ...caseRecord(
      'identified',
      routing({ decision: 'routed', stop_reason: null }),
      'consistent_support',
    ),
    versions: [{ title: '已识别为玉米', created_at: '2026-12-22T00:00:00Z', request_id: 'r1' }],
  }
  const view = await render(first)
  const { host, state, nextTick } = view
  try {
    const toggle = () =>
      [...host.querySelectorAll('.crop-correction > .text-button')].find((item) =>
        item.textContent.includes('更正作物'),
      )
    toggle().click()
    await nextTick()
    const search = host.querySelector('.crop-search')
    assert.ok(search)
    search.value = '麦'
    search.dispatchEvent(new window.Event('input'))
    await nextTick()
    assert.equal(host.querySelector('.crop-search').value, '麦')
    // A new recognition result adds a version; the panel and search start over.
    state.value = {
      ...state.value,
      updated_at: '2026-12-22T00:00:01Z',
      title: '疑似小麦白粉病',
      versions: [
        ...first.versions,
        { title: '疑似小麦白粉病', created_at: '2026-12-22T00:00:01Z', request_id: 'r2' },
      ],
    }
    await nextTick()
    assert.equal(host.querySelector('.crop-search'), null)
    toggle().click()
    await nextTick()
    assert.equal(host.querySelector('.crop-search').value, '')
  } finally {
    await view.close()
  }
})

test('a chat message alone keeps the correction panel, its search and the leaf tick', async () => {
  const first = {
    ...caseRecord('needs_leaf_photo', unverified(), 'organ_not_verified'),
    versions: [
      { title: '当前暂无法验证叶片', created_at: '2026-12-22T00:00:00Z', request_id: 'r1' },
    ],
  }
  const view = await render(first, { leafConfirmation: true, manualTrialCrops: trialCrops })
  const { host, state, nextTick } = view
  try {
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    const search = list.querySelector('.crop-search')
    search.value = '米'
    search.dispatchEvent(new window.Event('input'))
    await nextTick()
    buttons(list)
      .find((item) => item.text === '玉米')
      .click()
    await nextTick()
    host.querySelector('[aria-pressed]').click()
    await nextTick()
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'true')
    // Sending a message updates the record's time without touching any recognition result.
    state.value = { ...state.value, updated_at: '2026-12-22T00:00:05Z' }
    await nextTick()
    assert.equal(host.querySelector('[aria-label="更正照片中的作物"]'), list)
    assert.equal(host.querySelector('.crop-search').value, '米')
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'true')
    assert.equal(
      host.querySelector('[aria-pressed]').textContent.includes('我确认这是玉米的清晰叶片照片'),
      true,
    )
    // A new result for the photo voids the tick and the search.
    state.value = {
      ...state.value,
      versions: [
        ...first.versions,
        { title: '疑似玉米大斑病', created_at: '2026-12-22T00:00:06Z', request_id: 'r2' },
      ],
    }
    await nextTick()
    assert.equal(host.querySelector('.crop-search').value, '')
    assert.equal(host.querySelector('[aria-pressed]').getAttribute('aria-pressed'), 'false')
  } finally {
    await view.close()
  }
})

test('a pending correction hides the old disease result and shows the processing text', async () => {
  const { ref } = load()
  const pending = ref('作物已改为小麦，正在重新检查并识别…')
  const view = await render(caseRecord('identified', routing(), 'consistent_support'), { pending })
  const { host, state, nextTick } = view
  try {
    assert.equal(
      host.querySelector('.correction-pending').textContent,
      '作物已改为小麦，正在重新检查并识别…',
    )
    assert.equal(host.querySelector('.diagnosis-name'), null)
    assert.equal(host.querySelector('.diagnosis-summary'), null)
    assert.equal(host.querySelector('.brief-advice'), null)
    assert.equal(host.textContent.includes('已识别为玉米'), false)
    // Once the new result arrives the old result stays hidden and the new one is shown.
    state.value = {
      ...caseRecord(
        'unsupported_crop_disease',
        routing({ crop_id: 'wheat', crop_name: '小麦', crop_source: 'user_confirmed' }),
        'disease_model_unavailable',
      ),
      title: '暂不支持小麦的病害识别，可继续描述症状',
    }
    pending.value = ''
    await nextTick()
    assert.equal(host.querySelector('.correction-pending'), null)
    assert.equal(
      host.querySelector('.diagnosis-name').textContent,
      '暂不支持小麦的病害识别，可继续描述症状',
    )
    assert.equal(host.querySelector('.result-state').textContent.includes('暂不支持'), true)
  } finally {
    await view.close()
  }
})

test('each photo shows its own stop reason, and an unverified organ check never asks for another photo', async () => {
  const { restore } = installDom()
  const { RecognitionSummary, createApp, h } = load()
  const receipt = {
    image_received: true,
    image_count: 3,
    status: 'needs_leaf_photo',
    outcome: 'leaf_photo_needed',
    summary: '',
    candidates: [],
    image_results: [
      {
        image_id: 'a',
        image_index: 1,
        status: 'needs_leaf_photo',
        title: '',
        model_version: null,
        candidates: [],
        quality_issues: [],
        stop_reason: 'organ_not_model_certified',
      },
      {
        image_id: 'b',
        image_index: 2,
        status: 'needs_leaf_photo',
        title: '',
        model_version: null,
        candidates: [],
        quality_issues: [],
      },
      {
        image_id: 'c',
        image_index: 3,
        status: 'needs_leaf_photo',
        title: '',
        model_version: null,
        candidates: [],
        quality_issues: [],
        stop_reason: 'organ_not_leaf',
      },
    ],
  }
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({ render: () => h(RecognitionSummary, { result: receipt }) })
  app.mount(host)
  try {
    assert.deepEqual(
      [...host.querySelectorAll('.receipt-state')].map((item) => item.textContent.trim()),
      ['暂不能核实部位', '需叶片近照', '需叶片近照'],
    )
  } finally {
    await restore()
  }
})

function harness() {
  const { createCropCorrection } = load()
  const log = []
  let caseId = 'case-one'
  const deferred = []
  const sends = []
  const controller = createCropCorrection({
    send: (input) => {
      sends.push(input)
      return new Promise((resolve, reject) => deferred.push({ resolve, reject }))
    },
    reload: (id) => {
      log.push(['reload', id])
      return Promise.resolve({ id, title: 'latest' })
    },
    currentCaseId: () => caseId,
    onPending: (id, text) => log.push(['pending', id, text]),
    onRestored: () => log.push(['restored']),
    onApplied: (record) => log.push(['applied', record.id, record.title]),
    onError: (message) => log.push(['error', message]),
    onBusy: (value) => log.push(['busy', value]),
  })
  return { controller, log, sends, deferred, switchTo: (id) => (caseId = id) }
}
const apiError = (status, message) =>
  Object.assign(new Error(message), { name: 'ApiError', status })
const settle = () => new Promise((resolve) => setImmediate(resolve))

test('a correction hides the old result while pending and shows the new one, sending the result it was based on', async () => {
  const h = harness()
  const run = h.controller.run(
    {
      caseId: 'case-one',
      imageId: 'img',
      cropId: 'wheat',
      expectedRequestId: 'r1',
      leafConfirmed: true,
    },
    '处理中',
  )
  assert.equal(
    JSON.stringify(h.sends),
    JSON.stringify([
      {
        caseId: 'case-one',
        imageId: 'img',
        cropId: 'wheat',
        expectedRequestId: 'r1',
        leafConfirmed: true,
      },
    ]),
  )
  assert.deepEqual(h.log, [
    ['busy', true],
    ['pending', 'case-one', '处理中'],
  ])
  h.deferred[0].resolve({ id: 'case-one', title: 'new' })
  assert.equal(await run, 'applied')
  assert.deepEqual(h.log.slice(2), [
    ['applied', 'case-one', 'new'],
    ['busy', false],
  ])
})

test('a lost response or a 409 reads the latest record and never replays the request', async () => {
  for (const [failure, outcome, message] of [
    [new Error('timeout'), 'uncertain', /可能已经提交/],
    [apiError(503, '服务暂不可用'), 'uncertain', /可能已经提交/],
    [apiError(409, '这张照片的结果已更新'), 'conflict', /已更新/],
  ]) {
    const h = harness()
    const run = h.controller.run(
      { caseId: 'case-one', imageId: 'img', cropId: 'maize', expectedRequestId: 'old' },
      '处理中',
    )
    h.deferred[0].reject(failure)
    assert.equal(await run, outcome)
    assert.equal(h.sends.length, 1)
    assert.deepEqual(
      h.log.filter((item) => item[0] !== 'error'),
      [
        ['busy', true],
        ['pending', 'case-one', '处理中'],
        ['reload', 'case-one'],
        ['applied', 'case-one', 'latest'],
        ['busy', false],
      ],
    )
    assert.equal(h.log[4][0], 'error')
    assert.match(h.log[4][1], message)
  }
})

test('a 409 for a busy record is reported as not completed, not as an updated result', async () => {
  const h = harness()
  const run = h.controller.run(
    { caseId: 'case-one', imageId: 'img', cropId: 'maize', expectedRequestId: 'old' },
    '处理中',
  )
  // The server refused before doing anything: the lock carries its own code on the 409.
  h.deferred[0].reject(
    Object.assign(new Error('这条记录正在处理，请稍后重试'), {
      name: 'ApiError',
      status: 409,
      code: 'case_busy',
    }),
  )
  assert.equal(await run, 'rejected')
  assert.equal(h.sends.length, 1)
  assert.deepEqual(
    h.log.map((item) => (item[0] === 'error' ? [item[0], item[1].message] : item)),
    [
      ['busy', true],
      ['pending', 'case-one', '处理中'],
      ['restored'],
      // The page receives the error itself, so its own text is shown and an ApiError keeps its identity.
      ['error', '这条记录正在处理，请稍后重试'],
      ['busy', false],
    ],
  )
})

test('a refused correction says it was not completed, restores the old result and lets the user retry', async () => {
  const h = harness()
  const run = h.controller.run({ caseId: 'case-one', imageId: 'img', cropId: 'maize' }, '处理中')
  h.deferred[0].reject(apiError(410, '原始照片已不可用，请重新上传'))
  assert.equal(await run, 'rejected')
  assert.deepEqual(
    h.log.map((item) => (item[0] === 'error' ? [item[0], item[1].message] : item)),
    [
      ['busy', true],
      ['pending', 'case-one', '处理中'],
      ['restored'],
      ['error', '原始照片已不可用，请重新上传'],
      ['busy', false],
    ],
  )
})

test('a late answer after switching records is dropped, releases nothing and shows no error', async () => {
  const h = harness()
  const run = h.controller.run({ caseId: 'case-one', imageId: 'img', cropId: 'maize' }, '处理中')
  h.switchTo('case-two')
  h.controller.invalidate()
  h.deferred[0].reject(apiError(500, 'late failure'))
  assert.equal(await run, 'stale')
  assert.equal(
    h.log.some((item) => item[0] === 'error'),
    false,
  )
  assert.equal(
    h.log.some((item) => item[0] === 'reload'),
    false,
  )
  assert.deepEqual(h.log, [
    ['busy', true],
    ['pending', 'case-one', '处理中'],
  ])
})

test('an earlier request that ends during a later one neither releases processing nor reports its error', async () => {
  const { createCropCorrection } = load()
  const log = []
  const deferred = []
  const controller = createCropCorrection({
    send: () => new Promise((resolve, reject) => deferred.push({ resolve, reject })),
    reload: () => Promise.resolve({ id: 'case-one' }),
    currentCaseId: () => 'case-one',
    onPending: () => log.push(['pending']),
    onRestored: () => log.push(['restored']),
    onApplied: (record) => log.push(['applied', record.id]),
    onError: (message) => log.push(['error', message]),
    onBusy: (value) => log.push(['busy', value]),
  })
  const first = controller.run({ caseId: 'case-one', imageId: 'a', cropId: 'maize' }, '一')
  const second = controller.run({ caseId: 'case-one', imageId: 'a', cropId: 'wheat' }, '二')
  deferred[0].reject(apiError(500, 'first failed'))
  assert.equal(await first, 'stale')
  assert.deepEqual(log, [['busy', true], ['pending'], ['busy', true], ['pending']])
  deferred[1].resolve({ id: 'case-one' })
  assert.equal(await second, 'applied')
  assert.deepEqual(log.slice(4), [
    ['applied', 'case-one'],
    ['busy', false],
  ])
})

test('when the latest record cannot be read after a lost response the old result returns and nothing is replayed', async () => {
  const { createCropCorrection } = load()
  const log = []
  const controller = createCropCorrection({
    send: () => Promise.reject(new Error('timeout')),
    reload: () => Promise.reject(new Error('offline')),
    currentCaseId: () => 'case-one',
    onPending: () => log.push(['pending']),
    onRestored: () => log.push(['restored']),
    onApplied: () => log.push(['applied']),
    onError: (message) => log.push(['error', message]),
    onBusy: (value) => log.push(['busy', value]),
  })
  assert.equal(
    await controller.run({ caseId: 'case-one', imageId: 'a', cropId: 'maize' }, '处理中'),
    'uncertain',
  )
  assert.deepEqual(log, [
    ['busy', true],
    ['pending'],
    ['restored'],
    [
      'error',
      '没有收到服务器的明确回应，也未能读取最新记录。请刷新记录后再操作，没有自动重新提交。',
    ],
    ['busy', false],
  ])
})

// ---------------------------------------------------------------- second content review

const confirmedCrop = (crop = 'maize', name = '玉米') =>
  caseRecord(
    'identified',
    routing({
      crop_id: crop,
      crop_name: name,
      crop_source: 'user_confirmed',
      organ: 'leaf',
      organ_source: 'user_confirmed',
      organ_status: 'user_confirmed',
      organ_score: null,
      organ_verified: false,
      decision: 'routed',
      stop_reason: null,
    }),
    'identified',
  )

test('a confirmed crop can be withdrawn to "unsure/other" straight after its identification', async () => {
  const record = confirmedCrop()
  record.title = '疑似玉米南方锈病'
  record.disease_id = 'maize_southern_rust'
  const view = await render(record)
  const { host, calls, nextTick } = view
  try {
    // The list is closed on a result; the correction button opens it.
    assert.equal(host.querySelector('[aria-label="更正照片中的作物"]'), null)
    ;[...host.querySelectorAll('.text-button')]
      .find((item) => item.textContent.includes('更正作物'))
      .click()
    await nextTick()
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    assert.ok(list)
    const unsure = [...list.querySelectorAll('button')].find(
      (item) => item.textContent.trim() === '不确定/其他',
    )
    assert.ok(unsure, 'the unsure option is offered after a confirmation')
    unsure.click()
    assert.deepEqual(calls, [['photo-one', 'other', undefined, false]])
  } finally {
    await view.close()
  }
})

test('a crop that was changed after its confirmation can still be withdrawn to "unsure/other"', async () => {
  const record = confirmedCrop('wheat', '小麦')
  record.crop = 'wheat'
  const view = await render(record)
  const { host, calls, nextTick } = view
  try {
    ;[...host.querySelectorAll('.text-button')]
      .find((item) => item.textContent.includes('更正作物'))
      .click()
    await nextTick()
    const list = host.querySelector('[aria-label="更正照片中的作物"]')
    const unsure = [...list.querySelectorAll('button')].find(
      (item) => item.textContent.trim() === '不确定/其他',
    )
    assert.ok(unsure)
    unsure.click()
    assert.deepEqual(calls, [['photo-one', 'other', undefined, false]])
  } finally {
    await view.close()
  }
})

// The page's own `showError` and its crop-correction wiring, read from index.vue and run together.
async function pageWiring() {
  const { parse } = await import('@vue/compiler-sfc')
  const { transform } = await import('esbuild')
  const page = parse(
    await readFile(path.join(process.cwd(), 'apps/client/src/pages/index/index.vue'), 'utf8'),
  ).descriptor.scriptSetup.content
  const transport = await readFile(
    path.join(process.cwd(), 'apps/client/src/lib/transport.ts'),
    'utf8',
  )
  // The text from a start token to the bracket that closes its first opening one.
  function block(source, start) {
    const from = source.indexOf(start)
    assert.ok(from >= 0, start)
    const open = source.indexOf('{', from)
    let depth = 0
    for (let index = open; index < source.length; index++) {
      if (source[index] === '{') depth++
      if (source[index] === '}' && --depth === 0) return source.slice(from, index + 1)
    }
    throw new Error('unclosed block: ' + start)
  }
  const javascript = async (code) => (await transform(code, { loader: 'ts', format: 'cjs' })).code
  const run = (code, names = [], ...values) => {
    const module = { exports: {} }
    new Function('module', 'exports', ...names, code)(module, module.exports, ...values)
    return module.exports
  }
  const { ApiError } = run(
    await javascript(
      block(transport, 'export class ApiError').replace('export class', 'class') +
        '\nexports.ApiError = ApiError',
    ),
  )
  const { createCropCorrection, CORRECTION_ERRORS, ref } = load()
  const state = {
    error: ref(''),
    busy: ref(false),
    busyText: ref(''),
    cropPending: ref(''),
    current: ref({ id: 'case-one' }),
    sends: [],
    reloads: [],
    expired: 0,
  }
  const request = (url, method, body) =>
    new Promise((resolve, reject) => {
      if (method === 'POST') state.sends.push({ url, body })
      else state.reloads.push(url)
      // A read of the latest record answers with the record unless a case replaces it.
      if (method !== 'POST' && !state.readAnswer)
        return resolve({ id: 'case-one', title: 'latest' })
      state.answer({ resolve, reject })
    })
  const showError = run(
    (await javascript(block(page, 'function showError('))) + '\nexports.showError = showError',
    [
      'error',
      'ApiError',
      'mode',
      'current',
      'cropLookup',
      'rememberDraft',
      'drafts',
      'chatText',
      'viewPath',
      'auth',
      'records',
      'retainedCase',
      'lastPhotoCase',
      'selectedCard',
      'editOpen',
      'regionOpen',
      'adminOpen',
      'openAuth',
      'selectedPhoto',
    ],
    state.error,
    ApiError,
    ref('live'),
    state.current,
    ref(null),
    () => {},
    { get: () => ({}) },
    ref(''),
    ref({ layers: [] }),
    { expire: () => state.expired++ },
    ref([]),
    ref(null),
    ref(null),
    ref(null),
    ref(false),
    ref(false),
    ref(false),
    (...args) => (state.opened = args),
    ref(null),
  ).showError
  // The page's own handler object: `onError: showError` is what the controller is given.
  const { cropCorrection } = run(
    await javascript('exports.cropCorrection = ' + block(page, 'createCropCorrection(') + ')'),
    [
      'createCropCorrection',
      'request',
      'current',
      'lastPhotoCase',
      'cropPending',
      'busyText',
      'busy',
      'showError',
    ],
    createCropCorrection,
    request,
    state.current,
    ref(null),
    state.cropPending,
    state.busyText,
    state.busy,
    showError,
  )
  return { controller: cropCorrection, state, ApiError, messages: CORRECTION_ERRORS }
}

test('with the page wiring, a 409, a lost response and a busy record each show their own message and nothing is replayed', async () => {
  const wiring = await pageWiring()
  const { controller, state, ApiError, messages } = wiring
  const input = { caseId: 'case-one', imageId: 'img', cropId: 'maize', expectedRequestId: 'r1' }
  const cases = [
    [
      'conflict',
      () => new ApiError('这张照片的结果已更新，请查看最新结果后再操作', 409),
      /已载入最新结果/,
      1,
    ],
    ['uncertain', () => new Error('请求超时'), /可能已经提交/, 1],
    ['busy', () => new ApiError('这条记录正在处理，请稍后重试', 409, 'case_busy'), /正在处理/, 0],
  ]
  for (const [name, failure, expected, reloads] of cases) {
    state.answer = ({ reject }) => setTimeout(() => reject(failure()), 0)
    const outcome = await controller.run(input, '处理中')
    assert.equal(state.sends.length, 1, name)
    assert.equal(state.reloads.length, reloads, name)
    assert.equal(outcome, name === 'busy' ? 'rejected' : name)
    assert.ok(expected.test(state.error.value), `${name}: ${state.error.value}`)
    assert.notEqual(state.error.value, '操作未完成，请重试', name)
    assert.equal(state.busy.value, false, name)
    state.sends.length = 0
    state.reloads.length = 0
  }
  // The three messages are distinct and none of them asks the page to send again.
  assert.equal(
    new Set([messages.conflict, messages.uncertain, '这条记录正在处理，请稍后重试']).size,
    3,
  )
})

test('with the page wiring, a 401 from a crop correction still ends the session instead of showing text', async () => {
  const wiring = await pageWiring()
  const { controller, state, ApiError } = wiring
  state.answer = ({ reject }) => setTimeout(() => reject(new ApiError('登录已过期', 401)), 0)
  const outcome = await controller.run(
    { caseId: 'case-one', imageId: 'img', cropId: 'maize' },
    '处理中',
  )
  // The refusal is refused work, not a lost answer; the ApiError identity survives to showError.
  assert.equal(outcome, 'rejected')
  assert.equal(state.reloads.length, 0)
  assert.equal(state.expired, 1)
  assert.ok(state.opened)
  assert.equal(state.error.value, '登录已过期')
})

test('with the page wiring, a 401 while reloading after a 409 or a timeout ends the session and stays unconfirmed', async () => {
  const input = { caseId: 'case-one', imageId: 'img', cropId: 'maize', expectedRequestId: 'r1' }
  const triggers = [
    ['conflict', (ApiError) => new ApiError('这张照片的结果已更新，请查看最新结果后再操作', 409)],
    ['uncertain', () => new Error('请求超时')],
  ]
  for (const [outcome, sendFailure] of triggers) {
    const { controller, state, ApiError } = await pageWiring()
    // The submission fails as before; the read of the latest record then answers 401.
    state.readAnswer = true
    const failures = [sendFailure(ApiError), new ApiError('登录已过期', 401)]
    let answer = 0
    state.answer = ({ reject }) => setTimeout(() => reject(failures[answer++]), 0)
    const result = await controller.run(input, '处理中')
    assert.equal(state.sends.length, 1, outcome)
    assert.equal(state.reloads.length, 1, outcome)
    assert.equal(result, outcome)
    // The session ends as for any 401; the page does not only report a failed reload.
    assert.equal(state.expired, 1, outcome)
    assert.ok(state.opened, outcome)
    assert.equal(state.error.value, '登录已过期', outcome)
    assert.equal(state.busy.value, false, outcome)
  }
})

test('a 401 on reload reaches the error handler as the original error without applying or replaying', async () => {
  const { createCropCorrection } = load()
  for (const failure of [apiError(409, 'updated'), new Error('timeout')]) {
    const expired = apiError(401, '登录已过期')
    const log = []
    const controller = createCropCorrection({
      send: async () => {
        log.push('send')
        throw failure
      },
      reload: async () => {
        log.push('reload')
        throw expired
      },
      currentCaseId: () => 'case-one',
      onPending: () => {},
      onRestored: () => log.push('restored'),
      onApplied: () => assert.fail('a failed reload cannot apply a record'),
      onError: (error) => {
        assert.equal(error, expired)
        log.push('expired')
      },
      onBusy: (busy) => log.push(busy),
    })
    await controller.run({ caseId: 'case-one', imageId: 'img', cropId: 'maize' }, '处理中')
    assert.deepEqual(log, [true, 'send', 'reload', 'restored', 'expired', false])
  }
})


for (const [reason, expected] of [
  ['expert_not_found', '当前未提供'], ['expert_disabled', '已停用'],
  ['expert_not_permitted', '未获准'], ['expert_unreadable', '无法读取'],
]) {
  test(`serialized API ${reason} without expert_ready: single and multi image`, async () => {
    const route = routing({ stop_reason: reason, organ: 'unknown', organ_verified: false })
    delete route.expert_ready
    const record = caseRecord('unsupported_crop_disease', route, reason)
    const before = JSON.stringify(record)
    const { recognitionGuidance } = load()
    const image = record.recognition.image_results[0]
    assert.match(recognitionGuidance(image).summary, new RegExp(expected))
    const view = await render(record)
    try {
      assert.match(view.host.textContent, new RegExp(expected))
      assert.equal(view.host.querySelectorAll('.guidance-actions button').length, 2)
      assert.deepEqual(view.calls, [])
    } finally { await view.close() }
    const { restore } = installDom()
    const { createApp, h, RecognitionSummary } = load()
    const host = document.createElement('div'); document.body.append(host)
    const app = createApp({render:()=>h(RecognitionSummary,{result:{...record.recognition,image_count:2,image_results:[image,{...image,image_id:'second',image_index:2}]}})})
    try {
      app.mount(host)
      const states=[...host.querySelectorAll('.receipt-state')].map(x=>x.textContent)
      assert.deepEqual(states,[0,1].map(()=>reason === 'expert_not_permitted' ? '病害识别暂未开放' : '病害专家未就绪'))
      assert.equal(host.textContent.includes('本次已确认叶片'), false)
    } finally { app.unmount(); await restore() }
    assert.equal(JSON.stringify(record), before)
  })
}

test('crop model unavailable is distinct; no-routing preview and unknown reasons retain original hints', async () => {
  const { recognitionGuidance } = load()
  const route = routing({crop_id:null,crop_name:'作物待确认',stop_reason:'crop_model_unavailable'})
  const record = caseRecord('needs_model',route,'crop_model_unavailable')
  const image = record.recognition.image_results[0]
  const hint = recognitionGuidance(image)
  assert.match(hint.title,/作物识别模型/)
  assert.equal(hint.summary.includes('作物信息已保留'),false)
  assert.equal(hint.summary.includes('病害专家'),false)
  assert.equal(recognitionGuidance({...image,routing:null}),null)
  assert.equal(recognitionGuidance({...image,routing:undefined}),null)
  assert.equal(recognitionGuidance({...image,quality_issues:['blurred']}),null)
  assert.equal(recognitionGuidance({...image,status:'unsupported_crop_disease',routing:{...route,crop_id:'maize',stop_reason:'unknown_reason'}}),null)
  const view=await render(record)
  try { assert.match(view.host.textContent,/作物识别模型尚未就绪/);assert.deepEqual(view.calls,[]) } finally {await view.close()}
  const preview=caseRecord('needs_model',null,'needs_model')
  preview.title='图片已保存，等待模型接入';preview.advice.summary='目前未连接图片识别服务'
  const original=await render(preview)
  try {assert.match(original.host.textContent,/目前未连接图片识别服务/);assert.equal(original.host.querySelector('.guidance-actions'),null)} finally {await original.close()}
})


test('mixed multi-image receipt keeps crop failure, no-routing preview and quality hints separate', async () => {
  const { restore }=installDom()
  const { createApp,h,RecognitionSummary }=load()
  const base=caseRecord('needs_model',null,'needs_model').recognition
  const image=base.image_results[0]
  const images=[
    {...image,image_id:'crop',image_index:1,routing:routing({crop_id:null,stop_reason:'crop_model_unavailable'})},
    {...image,image_id:'preview',image_index:2,title:'图片已保存，等待模型接入',routing:null},
    {...image,image_id:'quality',image_index:3,title:'照片不清晰',quality_issues:['blurred'],routing:routing({crop_id:null,stop_reason:'crop_model_unavailable'})},
  ]
  const host=document.createElement('div');document.body.append(host)
  const app=createApp({render:()=>h(RecognitionSummary,{result:{...base,summary:'多图分别核对',image_count:3,image_results:images}})})
  try {
    app.mount(host)
    assert.deepEqual([...host.querySelectorAll('.receipt-state')].map(e=>e.textContent),['作物识别未就绪','模型未就绪','模型未就绪'])
    assert.match(host.textContent,/图片已保存，等待模型接入/)
    assert.match(host.textContent,/照片不清晰/)
    assert.equal(host.textContent.includes('病害专家'),false)
    assert.equal(host.querySelector('.receipt-summary').textContent,'多图分别核对')
  } finally {app.unmount();await restore()}
})
