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
      "export { default as Dialog } from './apps/client/src/components/ChatPhotoDialog.vue'; export { chatPhotoContext } from './apps/client/src/lib/chatPhoto.ts'; export { crops,mentionedCrops,diseaseModelReady } from './apps/client/src/lib/crops.ts'; export { default as CropIdentificationDialog } from './apps/client/src/components/CropIdentificationDialog.vue'; export { default as ScopeDialog } from './apps/client/src/components/RecognitionScopeDialog.vue'; export { default as PhotoCapture } from './apps/client/src/components/PhotoCapture.vue'; export { compactPageHeader, desktopPhotoUpload } from './apps/client/src/lib/platformChrome.ts'; export { createApp, h, ref, nextTick } from 'vue'",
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
          contents: 'export const imageUrl=()=>""',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (filename.endsWith('AppIcon.vue'))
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

test('unknown crop dialog requires an explicit choice and offers a text-only exit', async () => {
  const window = new Window()
  const originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const { createApp, h, nextTick, Dialog, ref } = load()
  const chosen = [],
    closed = []
  const visible = ref(true),
    photo = ref('first-photo'),
    busy = ref(false),
    models = ref(
      ['wheat', 'maize', 'peanut', 'cucumber', 'tomato'].map((crop) => ({ crop, ready: true })),
    )
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    setup: () => () =>
      visible.value
        ? h(Dialog, {
            photo: photo.value,
            diagnosisModels: models.value,
            busy: busy.value,
            onConfirm: (crop) => chosen.push(crop),
            onClose: () => closed.push(true),
          })
        : null,
  })
  try {
    app.mount(host)
    const confirm = () => host.querySelector('.button.primary')
    assert.equal(confirm().disabled, true)
    assert.equal(host.querySelectorAll('[aria-pressed="true"]').length, 0)
    assert.deepEqual(
      [...host.querySelectorAll('.photo-crop-choices button')].map((button) =>
        button.textContent.trim(),
      ),
      ['小麦', '玉米', '花生', '黄瓜', '番茄', '胡萝卜', '萝卜（含白萝卜）'],
    )
    confirm().click()
    assert.deepEqual(chosen, [])
    host.querySelectorAll('.photo-crop-choices button')[1].click()
    await nextTick()
    assert.equal(confirm().disabled, false)
    confirm().click()
    assert.deepEqual(chosen, ['maize'])
    for (const [index, crop] of [
      [3, 'cucumber'],
      [4, 'tomato'],
    ]) {
      host.querySelectorAll('.photo-crop-choices button')[index].click()
      await nextTick()
      confirm().click()
      assert.equal(chosen.at(-1), crop)
    }
    for (const [index, crop] of [
      [5, 'carrot'],
      [6, 'radish'],
    ]) {
      host.querySelectorAll('.photo-crop-choices button')[index].click()
      await nextTick()
      const before = chosen.length
      assert.equal(confirm().disabled, true)
      assert.ok(host.textContent.includes('病害模型暂未接入'))
      confirm().click()
      assert.equal(chosen.length, before)
      models.value.push({ crop, ready: true })
      await nextTick()
      confirm().click()
      assert.equal(chosen.at(-1), crop)
    }
    busy.value = true
    await nextTick()
    assert.equal(confirm().disabled, true)
    busy.value = false
    await nextTick()
    host.querySelector('.button.quiet').click()
    assert.equal(closed.length, 1)
    visible.value = false
    await nextTick()
    photo.value = 'second-photo'
    visible.value = true
    await nextTick()
    assert.equal(confirm().disabled, true)
    assert.equal(host.querySelectorAll('[aria-pressed="true"]').length, 0)
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, original] of originals) {
      if (original) Object.defineProperty(globalThis, name, original)
      else delete globalThis[name]
    }
  }
})

test('computer photo upload stays a file picker even when its window becomes narrow', () => {
  const { desktopPhotoUpload } = load()
  for (const platform of ['windows', 'mac', 'linux'])
    assert.equal(desktopPhotoUpload(platform), true)
  for (const platform of ['ios', 'android']) assert.equal(desktopPhotoUpload(platform), false)
})

test('only explicit photo controls activate upload; phone keeps camera and album choices', async () => {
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
    calls = [],
    scopes = [],
    selectedCrop = ref('wheat'),
    models = ref([{ crop: 'wheat', ready: true }]),
    asks = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(PhotoCapture, {
        crop: selectedCrop.value,
        models: models.value,
        onAsk: (crop) => asks.push(crop),
        busy: busy.value,
        loading: false,
        desktopWeb: desktop.value,
        onCapture: (x) => calls.push(x),
        onScope: (kind) => scopes.push(kind),
      }),
  })
  try {
    app.mount(host)
    const area = host.querySelector('.capture-upload-area')
    assert.equal(host.querySelector('.crop-choices'), null)
    host.querySelector('.crop-picker').click()
    await nextTick()
    assert.equal(host.querySelectorAll('.crop-choices button').length, 7)
    host.querySelector('.crop-choices button').click()
    await nextTick()
    assert.equal(host.querySelector('.crop-choices'), null)
    host.querySelector('[aria-label="查看小麦识别范围"]').click()
    host.querySelector('[aria-label="查看作物识别范围"]').click()
    assert.deepEqual(scopes, ['disease', 'crop'])
    assert.deepEqual(calls, [])
    assert.notEqual(area.tagName, 'BUTTON')
    const capture = host.querySelector('.capture-primary')
    assert.ok(capture.getAttribute('aria-label').includes('电脑'))
    area.querySelector('.camera-description').click()
    assert.deepEqual(calls, [], 'descriptive artwork does not trigger file picking')
    capture.click()
    assert.deepEqual(calls, ['album'])
    assert.equal(host.querySelector('.album-button'), null)
    busy.value = true
    await nextTick()
    assert.equal(capture.disabled, true)
    busy.value = false
    desktop.value = false
    await nextTick()
    capture.click()
    host.querySelector('.album-button').click()
    assert.deepEqual(calls, ['album', 'camera', 'album'])
    for (const id of ['carrot', 'radish']) {
      selectedCrop.value = id
      await nextTick()
      const before = calls.length
      assert.equal(capture.disabled, true)
      assert.equal(host.querySelector('.album-button').disabled, true)
      assert.ok(host.textContent.includes('病害模型暂未接入'))
      capture.click()
      assert.equal(calls.length, before)
      host.querySelector('.recognition-scope .text-button').click()
      assert.equal(asks.at(-1), id)
      models.value.push({ crop: id, ready: true })
      await nextTick()
      assert.equal(capture.disabled, false)
      capture.click()
      assert.equal(calls.length, before + 1)
    }
    for (const button of area.querySelectorAll('button'))
      assert.equal(button.querySelector('button'), null)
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
