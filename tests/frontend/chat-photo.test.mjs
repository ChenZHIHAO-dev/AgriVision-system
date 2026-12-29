import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { build } from 'esbuild'
import { compileScript, parse } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'

const root = process.cwd()
const compiled = await build({
  stdin: {
    contents:
      "export { chatPhotoContext } from './apps/client/src/lib/chatPhoto.ts'; export { crops,mentionedCrops,diseaseModelReady } from './apps/client/src/lib/crops.ts'; export { default as CropIdentificationDialog } from './apps/client/src/components/CropIdentificationDialog.vue'; export { default as ScopeDialog } from './apps/client/src/components/RecognitionScopeDialog.vue'; export { default as PhotoCapture } from './apps/client/src/components/PhotoCapture.vue'; export { default as DiseaseExamples } from './apps/client/src/components/DiseaseExamples.vue'; export { diseaseExamples } from './apps/client/src/lib/diseaseExamples.ts'; export { default as Result } from './apps/client/src/components/RecognitionResult.vue'; export { compactPageHeader, desktopPhotoUpload } from './apps/client/src/lib/platformChrome.ts'; export { createApp, h, ref, nextTick } from 'vue'",
    resolveDir: root,
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"', 'import.meta.env.BASE_URL': '"/"' },
  plugins: [
    {
      name: 'photo-context-components',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]api\.ts$/ }, () => ({
          contents: 'export const imageUrl=()=>""; export const request=()=>Promise.reject(new Error("not enabled in this fixture"))',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (filename.endsWith('AppIcon.vue') || filename.endsWith('DetectedPhoto.vue'))
            return { contents: 'export default { render: () => null }', loader: 'js' }
          if (filename.endsWith('UiDialog.vue'))
            return {
              contents:
                "import {h} from 'vue'; export default {setup(_, {slots}) {return () => h('section', [...(slots.default?.() || []), ...(slots.footer?.() || [])])}}",
              loader: 'js',
            }
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'chat-photo-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'image', 'scroll-view'].includes(tag),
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

test('a new chat photo has no implicit crop and only reuses its own record context', () => {
  const { chatPhotoContext } = load()
  assert.deepEqual(chatPhotoContext(null), { crop: null, stage: '不清楚', variety: '' })
  assert.equal(chatPhotoContext({ crop: null, stage: '苗期', variety: '' }).crop, null)
  assert.deepEqual(chatPhotoContext({ crop: 'maize', stage: '苗期', variety: '品种A' }), {
    crop: 'maize',
    stage: '苗期',
    variety: '品种A',
  })
})

test('compact headers apply only to entry pages, preserving conversation and history controls', () => {
  const { compactPageHeader } = load()
  assert.equal(compactPageHeader('home', false), true)
  assert.equal(compactPageHeader('identify', false), true)
  for (const page of ['home', 'identify', 'history', 'profile', 'knowledge'])
    assert.equal(compactPageHeader(page, true), false)
  assert.equal(compactPageHeader('history', false), false)
})

test('computer photo upload stays a file picker even when its window becomes narrow', () => {
  const { desktopPhotoUpload } = load()
  for (const platform of ['windows', 'mac', 'linux'])
    assert.equal(desktopPhotoUpload(platform), true)
  for (const platform of ['ios', 'android']) assert.equal(desktopPhotoUpload(platform), false)
})

test('automatic photo entry has no crop or organ choices and uses explicit camera/upload controls', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, ref, nextTick, PhotoCapture } = load()
  const desktop = ref(true),
    busy = ref(false),
    loading = ref(false),
    calls = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(PhotoCapture, {
        busy: busy.value,
        loading: loading.value,
        desktopWeb: desktop.value,
        onCapture: (source) => calls.push(source),
      }),
  })
  try {
    app.mount(host)
    assert.equal(host.querySelector('.crop-picker'), null)
    assert.equal(host.querySelector('[aria-label="选择照片部位"]'), null)
    assert.equal(host.querySelector('.crop-lookup-link'), null)
    assert.ok(host.textContent.includes('对准病症部位，保持清晰、光线充足'))
    const area = host.querySelector('.capture-upload-area'),
      capture = host.querySelector('.capture-primary')
    area.querySelector('.camera-description').click()
    assert.deepEqual(calls, [])
    assert.equal(capture.disabled, false)
    capture.click()
    assert.deepEqual(calls, ['album'])
    assert.equal(host.querySelector('.album-button'), null)
    busy.value = true
    await nextTick()
    assert.equal(capture.disabled, true)
    busy.value = false
    loading.value = true
    await nextTick()
    assert.equal(capture.disabled, true)
    loading.value = false
    desktop.value = false
    await nextTick()
    capture.click()
    host.querySelector('.album-button').click()
    assert.deepEqual(calls, ['album', 'camera', 'album'])
    for (const button of area.querySelectorAll('button'))
      assert.equal(button.querySelector('button'), null)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, value] of originals)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
})

test('crop confirmation appears after a photo, offers two candidates and an open searchable list', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, ref, nextTick, Result } = load(),
    calls = [],
    busy = ref(false)
  const routing = {
    crop_id: null,
    crop_name: '作物待确认',
    crop_source: 'model',
    crop_model_version: 'test-crop',
    organ: 'unknown',
    organ_name: '部位待判断',
    organ_source: 'unavailable',
    organ_status: 'unavailable',
    decision: 'crop_uncertain',
    crop_candidates: [
      { id: 'radish', name: '萝卜', score: 0.51 },
      { id: 'rapeseed', name: '油菜', score: 0.48 },
    ],
  }
  const receipt = {
    status: 'needs_crop_confirmation',
    image_received: true,
    image_count: 1,
    outcome: 'crop_confirmation_needed',
    summary: '未确认作物',
    candidates: [],
    model_version: null,
    disease_id: null,
    experimental: false,
    next_steps: [],
    image_results: [
      {
        image_id: 'photo-one',
        image_index: 1,
        status: 'needs_crop_confirmation',
        title: '请核对',
        model_version: null,
        candidates: [],
        quality_issues: [],
        routing,
      },
    ],
  }
  const record = {
    id: 'case-one',
    crop: null,
    crop_name: '作物待识别',
    created_at: '2026-12-20T00:00:00Z',
    status: 'needs_crop_confirmation',
    title: '请核对作物',
    candidates: [],
    is_demo: false,
    images: [{ id: 'photo-one' }],
    advice: { summary: '作物暂不能可靠确认', actions: [], products: [], sources: [] },
    recognition: receipt,
  }
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(Result, {
        record,
        receipt,
        busy: busy.value,
        cropOptions: [{ id: 'maize', name: '玉米' }],
        onConfirmCrop: (...args) => calls.push(args),
      }),
  })
  try {
    app.mount(host)
    const candidates = host.querySelectorAll('.crop-confirmation button')
    // Two model candidates, one searchable crop and "不确定/其他"; nothing is submitted by default.
    assert.equal(candidates.length, 4)
    assert.deepEqual(calls, [])
    const choices = host.querySelector('[aria-label="更正照片中的作物"]')
    assert.ok(choices && choices.querySelector('input'))
    assert.equal(choices.querySelector('.crop-search').getAttribute('aria-label'), '搜索作物')
    assert.equal(choices.lastElementChild.textContent.includes('不确定/其他'), true)
    candidates[0].click()
    assert.deepEqual(calls, [['photo-one', 'radish', undefined, false]])
    assert.equal(choices.querySelector('.crop-search').value, '')
    busy.value = true
    await nextTick()
    assert.equal(candidates[0].disabled, true)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, value] of originals)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
})

test('confirmed tomato and cucumber enter disease flow only when their own model is ready', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, ref, nextTick, CropIdentificationDialog } = load()
  const names = {
    tomato: '番茄',
    cucumber: '黄瓜',
    rice: '水稻',
    carrot: '胡萝卜',
    radish: '萝卜（含白萝卜）',
  }
  const crop = ref('tomato'),
    modelReady = ref(false),
    calls = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(CropIdentificationDialog, {
        ready: true,
        diagnosisModels: [{ crop: crop.value, ready: modelReady.value }],
        desktopWeb: true,
        busy: false,
        photo: '',
        error: '',
        result: {
          status: 'recognized',
          crop_id: crop.value,
          candidates: [{ id: crop.value, name: names[crop.value], score: 0.98 }],
        },
        onSelect: (value) => calls.push(value),
      }),
  })
  try {
    app.mount(host)
    assert.equal(host.querySelector('.button.primary'), null)
    assert.equal(host.querySelectorAll('.crop-lookup-manual .button.quiet').length, 0)
    host.querySelector('.crop-manual-toggle').click()
    await nextTick()
    assert.equal(host.querySelectorAll('.crop-lookup-manual .button.quiet').length, 7)
    modelReady.value = true
    await nextTick()
    host.querySelector('.button.primary').click()
    assert.equal(calls.at(-1), 'tomato')
    crop.value = 'cucumber'
    await nextTick()
    host.querySelector('.button.primary').click()
    assert.equal(calls.at(-1), 'cucumber')
    for (const id of ['carrot', 'radish']) {
      crop.value = id
      modelReady.value = false
      await nextTick()
      assert.ok(host.querySelector('.crop-lookup-name').textContent.includes(names[id]))
      assert.ok(host.textContent.includes('叶片也可拍'))
      assert.ok(!host.textContent.includes('优先拍清完整根部'))
      assert.ok(host.textContent.includes('病害模型暂未接入'))
      assert.equal(host.querySelector('.button.primary'), null)
      const manual = [...host.querySelectorAll('.crop-lookup-manual .button.quiet')].find(
        (button) => button.textContent.includes(names[id]),
      )
      assert.equal(manual.disabled, true)
      const previous = calls.length
      manual.click()
      assert.equal(calls.length, previous)
      modelReady.value = true
      await nextTick()
      assert.ok(!host.textContent.includes('该作物病害模型暂未接入'))
      host.querySelector('.button.primary').click()
      assert.equal(calls.at(-1), id)
    }
    crop.value = 'rice'
    await nextTick()
    assert.equal(host.querySelector('.button.primary'), null)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, original] of originals)
      original ? Object.defineProperty(globalThis, name, original) : delete globalThis[name]
  }
})

test('range dialog shows only actual model labels, separates healthy, and explains unavailable scope', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, ref, nextTick, ScopeDialog } = load()
  const kind = ref('disease'),
    model = ref({
      ready: true,
      version: 'fixture',
      experimental: true,
      labels: ['tomato_spot', 'healthy'],
      label_names: { tomato_spot: '测试番茄叶斑', healthy: '健康参考' },
    })
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(ScopeDialog, {
        kind: kind.value,
        title: '范围',
        model: model.value,
        crop: 'radish',
        cards: [
          {
            id: 'radish_leaf',
            crop: 'radish',
            title: '叶片资料',
            organ: 'leaf',
            category: '叶部病害',
          },
          {
            id: 'radish_root',
            crop: 'radish',
            title: '根部资料',
            organ: 'root',
            category: '根部病害',
          },
          {
            id: 'radish_pest',
            crop: 'radish',
            title: '虫害资料',
            organ: 'leaf',
            category: '叶部虫害',
          },
        ],
      }),
  })
  try {
    app.mount(host)
    assert.deepEqual(
      [...host.querySelectorAll('.scope-label-list .scope-label')].map((e) => e.textContent),
      ['测试番茄叶斑'],
    )
    assert.deepEqual(
      [...host.querySelectorAll('.scope-label')].map((e) => e.textContent),
      ['测试番茄叶斑', '健康参考'],
    )
    assert.ok(host.textContent.includes('超出范围的照片也可能被误判'))
    model.value = {
      ready: true,
      version: 'detector-fixture',
      labels: ['carrot_alternaria_leaf_blight'],
      label_names: { carrot_alternaria_leaf_blight: '胡萝卜链格孢叶枯病斑' },
    }
    await nextTick()
    assert.deepEqual(
      [...host.querySelectorAll('.scope-label')].map((e) => e.textContent),
      ['胡萝卜链格孢叶枯病斑'],
    )
    assert.ok(host.textContent.includes('没有健康类别'))
    assert.ok(host.textContent.includes('未检出病斑不代表植株健康'))
    model.value = { ...model.value, ready: false }
    await nextTick()
    assert.equal(host.querySelector('.scope-label'), null)
    assert.ok(host.textContent.includes('暂未接入'))
    assert.equal(host.querySelectorAll('.scope-knowledge-card').length, 3)
    assert.deepEqual(
      [...host.querySelectorAll('.scope-knowledge-heading')].map((node) => node.textContent),
      ['叶片病害与症状 · 1', '根部病害与症状 · 1', '虫害 · 1'],
    )
    assert.ok(host.textContent.includes('资料收录不等于模型已支持'))
    assert.equal(
      [...host.querySelectorAll('.scope-knowledge-card')].filter((node) =>
        node.textContent.includes('模型已支持'),
      ).length,
      0,
    )
    model.value = { ready: true, version: 'old-backend' }
    await nextTick()
    assert.ok(host.textContent.includes('尚未提供模型类别清单'))
    kind.value = 'crop'
    model.value = {
      ready: true,
      version: 'fixture',
      labels: ['rice', 'grape'],
      label_names: { rice: '水稻', grape: '葡萄' },
    }
    await nextTick()
    assert.deepEqual(
      [...host.querySelectorAll('.scope-label')].map((e) => e.textContent),
      ['水稻', '葡萄'],
    )
    assert.ok(!host.textContent.includes('小麦'))
    model.value = {
      ready: true,
      version: 'leaf-scope-fixture',
      labels: ['radish', 'tomato'],
      label_names: { radish: '萝卜', tomato: '番茄' },
    }
    await nextTick()
    assert.ok(host.textContent.includes('可以拍清晰叶片识别作物'))
    assert.ok(host.textContent.includes('不能可靠区分萝卜的根皮颜色或品种'))
    assert.ok(!host.textContent.includes('优先使用清晰根部照片'))
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, original] of originals)
      original ? Object.defineProperty(globalThis, name, original) : delete globalThis[name]
  }
})

test('crop names use longest spans and keep red-radish ambiguity explicit', () => {
  const { mentionedCrops, diseaseModelReady } = load()
  assert.deepEqual(mentionedCrops('胡萝卜叶子发黄'), ['carrot'])
  assert.deepEqual(mentionedCrops('白萝卜叶片'), ['radish'])
  assert.deepEqual(mentionedCrops('胡萝卜和白萝卜'), ['carrot', 'radish'])
  assert.deepEqual(mentionedCrops('红萝卜'), ['carrot', 'radish'])
  assert.equal(diseaseModelReady([{ crop: 'carrot', ready: true }], 'radish'), false)
  assert.equal(diseaseModelReady([{ crop: 'radish', ready: false }], 'radish'), false)
  assert.equal(diseaseModelReady([{ crop: 'radish', ready: true }], 'radish'), true)
})

test('owner manual leaf trial is post-photo, explicit, quality-bound and resets on lost permission', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, ref, nextTick, Result } = load()
  const owner = ref(false),
    busy = ref(false),
    models = ref([]),
    calls = []
  const record = ref({
    id: 'case-trial',
    crop: 'maize',
    crop_name: '玉米',
    created_at: '2026-12-20T00:00:00Z',
    status: 'needs_leaf_photo',
    title: '部位未确认',
    candidates: [],
    is_demo: false,
    images: [{ id: 'photo-trial', quality: { issues: [] } }],
    advice: { summary: '需要补充叶片照片', actions: [], products: [], sources: [] },
    recognition: {
      image_results: [
        {
          image_id: 'photo-trial',
          image_index: 1,
          status: 'needs_leaf_photo',
          title: '部位未确认',
          candidates: [],
          quality_issues: [],
          routing: {
            crop_id: 'maize',
            crop_name: '玉米',
            crop_source: 'model',
            crop_candidates: [],
            organ: 'unknown',
            organ_name: '部位待判断',
            organ_source: 'model',
            organ_status: 'unvalidated',
          },
        },
      ],
    },
  })
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(Result, {
        record: record.value,
        busy: busy.value,
        ownerManualTrial: owner.value,
        manualTrialCrops: models.value,
        onConfirmCrop: (...args) => calls.push(args),
      }),
  })
  const button = (label) =>
    [...host.querySelectorAll('button')].find((item) => item.textContent.trim() === label)
  try {
    app.mount(host)
    models.value = [{ id: 'maize', name: '玉米' }]
    await nextTick()
    assert.equal(button('手动试用叶病模型（实验）'), undefined)
    owner.value = true
    await nextTick()
    assert.ok(button('手动试用叶病模型（实验）'))
    assert.equal(host.querySelector('[aria-label="手动试用叶病模型"]'), null)
    button('手动试用叶病模型（实验）').click()
    await nextTick()
    assert.equal(button('玉米').disabled, true)
    button('玉米').click()
    assert.deepEqual(calls, [])
    button('我确认这是叶片近照').click()
    await nextTick()
    busy.value = true
    await nextTick()
    assert.equal(button('玉米').disabled, true)
    busy.value = false
    await nextTick()
    assert.equal(button('玉米').disabled, false)
    button('玉米').click()
    assert.deepEqual(calls, [['photo-trial', 'maize', true]])
    await nextTick()
    assert.equal(host.querySelector('[aria-label="手动试用叶病模型"]'), null)
    assert.equal(record.value.recognition.image_results[0].routing.organ_status, 'unvalidated')
    button('手动试用叶病模型（实验）').click()
    await nextTick()
    button('我确认这是叶片近照').click()
    await nextTick()
    owner.value = false
    await nextTick()
    assert.equal(button('手动试用叶病模型（实验）'), undefined)
    owner.value = true
    await nextTick()
    assert.equal(host.querySelector('[aria-label="手动试用叶病模型"]'), null)
    button('手动试用叶病模型（实验）').click()
    await nextTick()
    assert.equal(button('玉米').disabled, true)
    record.value.images[0].quality.issues = ['照片模糊']
    await nextTick()
    assert.equal(button('手动试用叶病模型（实验）'), undefined)
    record.value.images[0].quality.issues = []
    record.value.recognition.image_results[0].quality_issues = ['照片过暗']
    await nextTick()
    assert.equal(button('手动试用叶病模型（实验）'), undefined)
    record.value.recognition.image_results[0].quality_issues = []
    record.value.is_demo = true
    await nextTick()
    assert.equal(button('手动试用叶病模型（实验）'), undefined)
    assert.equal(calls.length, 1)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, original] of originals)
      original ? Object.defineProperty(globalThis, name, original) : delete globalThis[name]
  }
})

test('dataset originals are absent and no-image disease cards retain reading and attribution', async () => {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, nextTick, DiseaseExamples, diseaseExamples } = load()
  const host = document.createElement('div'),
    opened = [],
    sources = []
  document.body.append(host)
  const cards = diseaseExamples.map((example) => ({
    id: example.cardId,
    crop: example.crop,
    title: example.cardId,
  }))
  const app = createApp({
    render: () =>
      h(DiseaseExamples, {
        cards,
        onOpen: (card) => opened.push(card.id),
        onSource: (source) => sources.push(source),
      }),
  })
  try {
    app.mount(host)
    const removed = ['tomato_early_blight', 'tomato_late_blight', 'tomato_leaf_mold']
    for (const id of removed) {
      assert.equal(diseaseExamples.find((example) => example.cardId === id).path, null)
      await assert.rejects(
        readFile(path.join(root, 'apps/client/src/static/diseases', id + '.jpg')),
        { code: 'ENOENT' },
      )
    }
    assert.equal(host.querySelectorAll('.example-no-image').length, 3)
    assert.equal(host.querySelectorAll('.example-open image').length, 11)
    assert.equal(
      host.querySelectorAll('image').length,
      diseaseExamples.filter((example) => example.path).length,
    )
    assert.ok([...host.querySelectorAll('image')].every((image) => image.getAttribute('src')))
    const card = [...host.querySelectorAll('.example-card')].find((card) =>
      card.textContent.includes('tomato_early_blight'),
    )
    card.querySelector('.example-open').click()
    card.querySelector('.example-source').click()
    assert.deepEqual(opened, ['tomato_early_blight'])
    assert.ok(sources[0].url.includes('PlantVillage-Dataset'))
    assert.ok(sources[0].title.includes('CC BY-SA 3.0'))
    const tomato = [...host.querySelectorAll('.examples-filters button')].find(
      (button) => button.textContent.trim() === '番茄',
    )
    tomato.click()
    await nextTick()
    assert.equal(host.querySelectorAll('.example-no-image').length, 3)
    assert.equal(host.querySelectorAll('.example-open image').length, 0)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, value] of originals)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
})

test('capture guidance does not reference removed dataset images', async () => {
  const source = await readFile(
    path.join(root, 'apps/client/src/components/PhotoCapture.vue'),
    'utf8',
  )
  for (const filename of [
    'tomato_early_blight.jpg',
    'tomato_late_blight.jpg',
    'tomato_leaf_mold.jpg',
  ])
    assert.ok(!source.includes(filename))
  assert.ok(source.includes('拍清异常部位'))
  assert.ok(source.includes('guide-symbol'))
})

test('legacy local picker shows all choices, binds an existing crop and never requests crop recognition', async () => {
  const window=new Window(), originals=new Map()
  for(const name of ['window','document','Element','SVGElement','HTMLElement','Node']){
    originals.set(name,Object.getOwnPropertyDescriptor(globalThis,name))
    Object.defineProperty(globalThis,name,{configurable:true,value:name==='window'?window:window[name]})
  }
  const {createApp,h,CropIdentificationDialog}=load(), selections=[], closed=[]
  const host=document.createElement('div');document.body.append(host)
  const app=createApp({render:()=>h(CropIdentificationDialog,{localOnly:true,boundCrop:'cucumber',ready:false,desktopWeb:true,busy:false,photo:'synthetic-local',result:null,error:'',diagnosisModels:[{crop:'wheat',ready:true},{crop:'cucumber',ready:true}],onSelect:c=>selections.push(c),onClose:()=>closed.push(true)})})
  try{
    app.mount(host)
    assert.equal(host.querySelector('.crop-lookup-actions'),null)
    assert.equal(host.querySelectorAll('.local-crops button').length,7)
    const buttons=[...host.querySelectorAll('.local-crops button')]
    assert.equal(buttons.filter(b=>!b.disabled).length,1)
    const bound=buttons.find(b=>b.textContent.includes('黄瓜'))
    assert.equal(bound.disabled,false);bound.click();assert.deepEqual(selections,['cucumber'])
    buttons.find(b=>b.textContent.includes('小麦')).click();assert.deepEqual(selections,['cucumber'])
    const cancel=[...host.querySelectorAll('button')].find(b=>b.textContent.includes('取消，暂不上传'))
    cancel.click();assert.deepEqual(closed,[true])
  }finally{app.unmount();await window.happyDOM.close();for(const [name,value] of originals)value?Object.defineProperty(globalThis,name,value):delete globalThis[name]}
})

test('admin field declaration is current-photo explicit, resets on switch/revoke and never emits manual trial', async () => {
  const window = new Window(), originals = new Map()
  for (const name of ['window','document','Element','SVGElement','HTMLElement','Node']) {
    originals.set(name,Object.getOwnPropertyDescriptor(globalThis,name))
    Object.defineProperty(globalThis,name,{configurable:true,value:name==='window'?window:window[name]})
  }
  const {createApp,h,ref,nextTick,Result}=load(),calls=[]
  const crops=ref([{crop:'cucumber',name:'黄瓜',version:'synthetic-expert',organ:'leaf',declaration_source:'admin_declaration',model_organ_verified:false}])
  const image=(id,index)=>({image_id:id,image_index:index,status:'needs_leaf_photo',title:'未核部位',candidates:[],quality_issues:[],routing:{crop_id:'cucumber',crop_name:'黄瓜',crop_source:'model',crop_candidates:[{id:'cucumber',name:'黄瓜',score:.6},{id:'tomato',name:'番茄',score:.3}],organ:'unknown',organ_status:'unavailable',organ_source:'unavailable',stop_reason:'organ_not_model_certified'}})
  const record={id:'synthetic-case',crop:null,crop_name:'待核',is_demo:false,title:'未核',images:[{id:'one',quality:{issues:[]}},{id:'two',quality:{issues:[]}}],versions:[{image_id:'one',request_id:'1'.repeat(32)},{image_id:'two',request_id:'2'.repeat(32)}],advice:{summary:'synthetic',actions:[],sources:[],products:[]},recognition:{image_results:[image('one',1),image('two',2)]}}
  const host=document.createElement('div');document.body.append(host)
  const app=createApp({render:()=>h(Result,{record,busy:false,fieldTrial:true,adminTrialCrops:crops.value,cropOptions:[{id:'cucumber',name:'黄瓜'}],onConfirmCrop:(...a)=>calls.push(a)})})
  const button=text=>[...host.querySelectorAll('button')].find(x=>x.textContent.trim()===text)
  try{
    app.mount(host)
    button('黄瓜 60%').click();await nextTick()
    assert.equal(button('确认黄瓜并识别').disabled,true)
    const leaf=()=>[...host.querySelectorAll('button')].find(x=>x.textContent.includes('我确认这是黄瓜的清晰叶片照片'))
    assert.match(leaf().textContent,/管理员内测声明，非器官验证/)
    leaf().click();await nextTick();button('确认黄瓜并识别').click();await nextTick()
    assert.deepEqual(calls,[['two','cucumber',undefined,true]])
    host.querySelector('[aria-label="选择第1张照片"]').click();await nextTick()
    button('黄瓜 60%').click();await nextTick();assert.equal(leaf().getAttribute('aria-pressed'),'false')
    assert.equal(button('确认黄瓜并识别').disabled,true)
    crops.value=[];await nextTick();assert.equal(leaf(),undefined)
    assert.deepEqual(calls,[['two','cucumber',undefined,true]])
  }finally{app.unmount();await window.happyDOM.close();for(const [n,v] of originals)v?Object.defineProperty(globalThis,n,v):delete globalThis[n]}
})


test('a pending or rejected selected image never inherits another photo disease advice, products or sources', async()=>{
 const window=new Window(), originals=new Map()
 for(const name of ['window','document','Element','SVGElement','HTMLElement','Node']){
  originals.set(name,Object.getOwnPropertyDescriptor(globalThis,name));Object.defineProperty(globalThis,name,{configurable:true,value:name==='window'?window:window[name]})
 }
 const {createApp,h,ref,nextTick,Result}=load()
 const first={image_id:'first',image_index:1,status:'identified',disease_id:'disease-a',title:'first accepted',candidates:[],quality_issues:[]}
 const second={image_id:'second',image_index:2,status:'needs_crop_confirmation',disease_id:null,title:'本图待确认',candidates:[],quality_issues:[]}
 const record=ref({id:'synthetic-scope',crop:'cucumber',crop_name:'黄瓜',is_demo:false,status:'identified',title:'old case title',disease_id:'disease-a',images:[{id:'first',quality:{issues:[]}},{id:'second',quality:{issues:[]}}],versions:[],advice:{summary:'OLD-DISEASE-SUMMARY',actions:['OLD-DISEASE-ACTION'],products:[{id:'old',name:'OLD-PRODUCT',instructions:'OLD-INSTRUCTIONS',label_url:'https://example.com/label'}],sources:[{title:'OLD-DISEASE-SOURCE',url:'https://example.com/source'}]},recognition:{image_results:[first,second]}})
 const host=document.createElement('div');document.body.append(host);const app=createApp({render:()=>h(Result,{record:record.value,busy:false,knowledgeCards:[{id:'disease-a',crop:'cucumber',summary:'FIRST-PHOTO-KNOWLEDGE',actions:['FIRST-ACTION'],sources:[{title:'FIRST-SOURCE',url:'https://example.com/first'}]}]})})
 try{
  app.mount(host)
  assert.match(host.querySelector('.diagnosis-summary').textContent,/本图待确认/)
  assert.equal(host.querySelector('.brief-sources'),null);assert.equal(host.querySelector('.matched-products'),null)
  assert.doesNotMatch(host.textContent,/OLD-DISEASE|OLD-PRODUCT/)
  host.querySelector('[aria-label="选择第1张照片"]').click();await nextTick()
  assert.match(host.textContent,/OLD-DISEASE-SUMMARY/);assert.ok(host.querySelector('.brief-sources'))
  record.value.status='needs_crop_confirmation';record.value.disease_id=null;await nextTick()
  assert.match(host.textContent,/FIRST-PHOTO-KNOWLEDGE/);assert.match(host.textContent,/FIRST-SOURCE/)
  assert.doesNotMatch(host.textContent,/OLD-DISEASE|OLD-PRODUCT/)
  host.querySelector('[aria-label="选择第2张照片"]').click();await nextTick()
  for(const status of ['needs_crop_confirmation','needs_leaf_photo','uncertain','needs_retake']){
   record.value.recognition.image_results[1]={...second,status};await nextTick()
   assert.doesNotMatch(host.textContent,/OLD-DISEASE|OLD-PRODUCT/)
   assert.equal(host.querySelector('.brief-sources'),null);assert.equal(host.querySelector('.matched-products'),null)
  }
 }finally{app.unmount();await window.happyDOM.close();for(const [n,v] of originals)v?Object.defineProperty(globalThis,n,v):delete globalThis[n]}
})
