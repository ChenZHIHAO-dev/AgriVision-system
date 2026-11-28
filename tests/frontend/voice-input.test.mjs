import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { parse, compileScript } from '@vue/compiler-sfc'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { Window } from 'happy-dom'
import path from 'node:path'
const root = process.cwd()
const compiled = await build({
  stdin: {
    contents:
      "export {default as Voice} from './apps/client/src/components/VoiceInput.vue';export {createApp,h,ref,nextTick} from 'vue'",
    resolveDir: root,
  },
  write: false,
  bundle: true,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"' },
  plugins: [
    {
      name: 'voice-ui',
      setup(b) {
        b.onResolve({ filter: /lib\/voiceRecorder$/ }, () => ({
          path: 'recorder',
          namespace: 'fixture',
        }))
        b.onResolve({ filter: /lib\/api$/ }, () => ({ path: 'api', namespace: 'fixture' }))
        b.onLoad({ filter: /.*/, namespace: 'fixture' }, ({ path: p }) => ({
          contents:
            p === 'recorder'
              ? `export function createVoiceRecorder(callbacks){const t=globalThis.__voiceTest;t.callbacks=callbacks;t.created++;return{start(){t.started++},stop(){t.stopped++;callbacks.onResult({path:'memory.wav',durationSeconds:2,release(){t.released++}})},cancel(){t.cancelled++}}}`
              : `export function transcribeVoice(path){globalThis.__voiceTest.uploads.push(path);return globalThis.__voiceTest.response}`,
          loader: 'js',
        }))
        b.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (filename.endsWith('AppIcon.vue'))
            return { contents: 'export default {render:()=>null}', loader: 'js' }
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'voice-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: { isCustomElement: (tag) => ['view', 'text'].includes(tag) },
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
async function mounted(run) {
  const window = new Window()
  const previous = new Map()
  for (const name of ['window', 'document', 'Element', 'HTMLElement', 'SVGElement', 'Node']) {
    previous.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      value: name === 'window' ? window : window[name],
      configurable: true,
    })
  }
  let resolve, reject
  const fixture = {
    created: 0,
    started: 0,
    stopped: 0,
    cancelled: 0,
    released: 0,
    uploads: [],
    response: new Promise((a, b) => {
      resolve = a
      reject = b
    }),
  }
  globalThis.__voiceTest = fixture
  const module = { exports: {} }
  new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
    module,
    module.exports,
    createRequire(import.meta.url),
  )
  const { Voice, createApp, h, ref, nextTick } = module.exports
  const available = ref(true),
    confirmed = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () => h(Voice, { available: available.value, onConfirm: (v) => confirmed.push(v) }),
  })
  app.mount(host)
  const flush = async () => {
    await Promise.resolve()
    await nextTick()
    await Promise.resolve()
    await nextTick()
  }
  const press = async () => {
    host
      .querySelector('.voice-hold')
      .dispatchEvent(new window.MouseEvent('mousedown', { bubbles: true }))
    await flush()
  }
  const release = async () => {
    host
      .querySelector('.voice-hold')
      .dispatchEvent(new window.MouseEvent('mouseup', { bubbles: true }))
    await flush()
  }
  try {
    await run({
      host,
      fixture,
      available,
      confirmed,
      resolve,
      reject,
      press,
      release,
      flush,
      window,
    })
  } finally {
    app.unmount()
    await window.happyDOM.close()
    delete globalThis.__voiceTest
    for (const [name, d] of previous) {
      if (d) Object.defineProperty(globalThis, name, d)
      else delete globalThis[name]
    }
  }
}
test('voice result stays editable until confirmation and releases temporary audio', async () =>
  mounted(async (t) => {
    await t.press()
    t.fixture.callbacks.onStart()
    await t.flush()
    await t.release()
    assert.deepEqual(t.fixture.uploads, ['memory.wav'])
    assert.deepEqual(t.confirmed, [])
    t.resolve({ text: '小麦叶片发黄' })
    await t.flush()
    const input = t.host.querySelector('textarea')
    assert.equal(input.value, '小麦叶片发黄')
    input.value = '小麦叶片发黄，怎么办？'
    input.dispatchEvent(new t.window.Event('input', { bubbles: true }))
    await t.flush()
    t.host.querySelector('.voice-review-actions .primary').click()
    await t.flush()
    assert.deepEqual(t.confirmed, ['小麦叶片发黄，怎么办？'])
    assert.equal(t.fixture.released, 1)
  }))
test('cancelling pending microphone access discards late audio without uploading', async () =>
  mounted(async (t) => {
    await t.press()
    t.host.querySelector('.voice-cancel').click()
    await t.flush()
    await t.fixture.callbacks.onResult({
      path: 'late.wav',
      durationSeconds: 1,
      release: () => t.fixture.released++,
    })
    await t.flush()
    assert.deepEqual(t.fixture.uploads, [])
    assert.equal(t.fixture.released, 1)
    assert.equal(t.host.querySelector('textarea'), null)
  }))
test('cancelling transcription ignores its late result', async () =>
  mounted(async (t) => {
    await t.press()
    t.fixture.callbacks.onStart()
    await t.flush()
    await t.release()
    t.host.querySelector('.voice-cancel').click()
    await t.flush()
    t.resolve({ text: '不应进入草稿' })
    await t.flush()
    assert.equal(t.host.querySelector('textarea'), null)
    assert.deepEqual(t.confirmed, [])
    assert.equal(t.fixture.released, 1)
  }))
test('unavailable service never opens microphone', async () =>
  mounted(async (t) => {
    t.available.value = false
    await t.flush()
    await t.press()
    assert.equal(t.fixture.created, 0)
    assert.equal(t.host.querySelector('.voice-hold').disabled, true)
  }))
test('permission failure keeps the error visible and does not request transcription', async () =>
  mounted(async (t) => {
    await t.press()
    t.fixture.callbacks.onError('请允许麦克风访问后再试。')
    await t.flush()
    assert.match(t.host.textContent, /请允许麦克风/)
    assert.deepEqual(t.fixture.uploads, [])
  }))

test('upward cancellation remains authoritative when the recorder auto-finishes at its limit', async () =>
  mounted(async (t) => {
    const button = t.host.querySelector('.voice-hold')
    const touch = (type, y) =>
      button.dispatchEvent(
        Object.assign(new t.window.Event(type, { bubbles: true, cancelable: true }), {
          touches: [{ clientY: y }],
        }),
      )
    touch('touchstart', 300)
    t.fixture.callbacks.onStart()
    await t.flush()
    touch('touchmove', 100)
    await t.flush()
    assert.match(button.textContent, /松开取消/)
    void t.fixture.callbacks.onResult({
      path: 'limit.wav',
      durationSeconds: 60,
      release: () => t.fixture.released++,
    })
    await t.flush()
    assert.deepEqual(t.fixture.uploads, [])
    assert.equal(t.fixture.released, 1)
    assert.equal(t.host.querySelector('.voice-panel'), null)
  }))

test('a valid touch coordinate at the screen top still activates upward cancellation', async () =>
  mounted(async (t) => {
    const button = t.host.querySelector('.voice-hold')
    const touch = (type, y) =>
      button.dispatchEvent(
        Object.assign(new t.window.Event(type, { bubbles: true, cancelable: true }), {
          touches: [{ clientY: y }],
        }),
      )
    touch('touchstart', 300)
    t.fixture.callbacks.onStart()
    await t.flush()
    touch('touchmove', 0)
    await t.flush()
    assert.match(button.textContent, /松开取消/)
  }))

test('losing hold-button focus cancels active capture without cancelling a submitted transcription', async () =>
  mounted(async (t) => {
    await t.press()
    t.fixture.callbacks.onStart()
    await t.flush()
    t.host.querySelector('.voice-hold').dispatchEvent(new t.window.Event('blur'))
    await t.flush()
    assert.equal(t.fixture.cancelled, 1)
    assert.equal(t.host.querySelector('.voice-panel'), null)
    await t.press()
    t.fixture.callbacks.onStart()
    await t.flush()
    await t.release()
    t.host.querySelector('.voice-hold').dispatchEvent(new t.window.Event('blur'))
    t.resolve({ text: '保留已提交的识别文字' })
    await t.flush()
    assert.equal(t.host.querySelector('textarea').value, '保留已提交的识别文字')
  }))

test('service availability changing during capture cancels it and discards late audio', async () =>
  mounted(async (t) => {
    await t.press()
    t.fixture.callbacks.onStart()
    await t.flush()
    t.available.value = false
    await t.flush()
    assert.equal(t.fixture.cancelled, 1)
    assert.equal(t.host.querySelector('.voice-panel'), null)
    await t.fixture.callbacks.onResult({
      path: 'offline.wav',
      durationSeconds: 1,
      release: () => t.fixture.released++,
    })
    assert.deepEqual(t.fixture.uploads, [])
    assert.equal(t.fixture.released, 1)
  }))
