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
      "export {default as Feedback} from './apps/client/src/components/FieldFeedback.vue'; export {createApp,h,ref,nextTick} from 'vue'",
    resolveDir: process.cwd(),
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"' },
  plugins: [
    {
      name: 'field-feedback',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]api\.ts$/ }, () => ({
          contents: 'export const request=(...args)=>globalThis.__fieldRequest(...args)',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'field-feedback-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'textarea'].includes(tag),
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
async function harness() {
  const window = new Window(),
    originals = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      configurable: true,
      value: name === 'window' ? window : window[name],
    })
  }
  const module = { exports: {} }
  new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
    module,
    module.exports,
    createRequire(import.meta.url),
  )
  const { Feedback, createApp, h, ref, nextTick } = module.exports,
    state = ref({ caseId: 'case-one', imageId: 'photo-one', busy: false }),
    calls = []
  globalThis.__fieldRequest = (url, method = 'GET', data) =>
    new Promise((resolve, reject) => calls.push({ url, method, data, resolve, reject }))
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(Feedback, {
        ...state.value,
        crops: [
          { id: 'wheat', name: '小麦' },
          { id: 'maize', name: '玉米' },
        ],
      }),
  })
  app.mount(host)
  const flush = async () => {
    for (let i = 0; i < 4; i++) {
      await Promise.resolve()
      await nextTick()
    }
  }
  const button = (text) =>
    [...host.querySelectorAll('button')].find((b) => b.textContent.trim() === text)
  const click = async (text) => {
    const item = button(text)
    assert.ok(item, text)
    item.click()
    await flush()
  }
  return {
    host,
    state,
    calls,
    flush,
    click,
    button,
    close: async () => {
      app.unmount()
      delete globalThis.__fieldRequest
      await window.happyDOM.close()
      for (const [name, value] of originals)
        value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
    },
  }
}
const opener = '反馈识别错误 / 查看已保存纠错'
function resolveRead(h, feedback = null) {
  h.calls
    .findLast((c) => c.url.endsWith('/feedback') && c.method === 'GET')
    .resolve({ feedback, expected_request_id: '3'.repeat(32) })
  h.calls
    .findLast((c) => c.url === '/api/knowledge')
    .resolve({ items: [{ id: 'wheat_rust', crop: 'wheat', title: '合成病名' }] })
}

test('feedback is explicit, preserves disease/healthy revisions and reopens the saved form', async () => {
  const h = await harness()
  try {
    assert.equal(h.calls.length, 0)
    await h.click(opener)
    resolveRead(h)
    await h.flush()
    await h.click('小麦')
    await h.click('选择病名')
    await h.click('合成病名')
    assert.equal(h.calls.filter((c) => c.method === 'POST').length, 0)
    assert.equal(h.button('保存本张纠错').disabled, true)
    h.host.querySelector('[role=checkbox]').click()
    await h.flush()
    await h.click('保存本张纠错')
    const post = h.calls.find((c) => c.method === 'POST')
    assert.equal(post.data.disease_id, 'wheat_rust')
    assert.equal(post.data.expected_request_id, '3'.repeat(32))
    assert.equal(post.data.retain_consent, true)
    const saved = { revision: 1, input: post.data, saved_at: 'synthetic', training_allowed: false }
    post.resolve(saved)
    await h.flush()
    assert.match(h.host.textContent, /已保存纠错/)
    await h.click('收起')
    await h.click(opener)
    resolveRead(h, saved)
    await h.flush()
    assert.equal(h.button('合成病名').getAttribute('aria-pressed'), 'true')
    assert.equal(h.button('保存本张纠错').disabled, true)
    await h.click('健康')
    h.host.querySelector('[role=checkbox]').click()
    await h.flush()
    await h.click('保存本张纠错')
    const healthy = h.calls.findLast((c) => c.method === 'POST')
    assert.equal(healthy.data.expected_revision, 1)
    assert.equal(healthy.data.disease_id, null)
    assert.equal(healthy.data.diagnosis, 'healthy')
    healthy.resolve({
      revision: 2,
      input: healthy.data,
      saved_at: 'synthetic',
      training_allowed: false,
    })
    await h.flush()
    await h.click('收起')
    await h.click(opener)
    resolveRead(h, {
      revision: 2,
      input: healthy.data,
      saved_at: 'synthetic',
      training_allowed: false,
    })
    await h.flush()
    assert.equal(h.button('健康').getAttribute('aria-pressed'), 'true')
    assert.equal(h.button('撤回本张纠错').disabled, false)
    await h.click('撤回本张纠错')
    const withdrawn=h.calls.findLast(c=>c.method==='POST')
    assert.equal(withdrawn.data.retain_consent,false)
    assert.equal(withdrawn.data.crop,null)
    withdrawn.resolve({revision:3,input:withdrawn.data,saved_at:'synthetic',training_allowed:false})
    await h.flush()
    assert.match(h.host.textContent,/本张纠错已撤回/)
    await h.click('收起');await h.click(opener)
    resolveRead(h,{revision:3,input:withdrawn.data,saved_at:'synthetic',training_allowed:false});await h.flush()
    assert.equal(h.button('健康').getAttribute('aria-pressed'),'false')
  } finally {
    await h.close()
  }
})

test('switching photos discards unsaved input and ignores late read and save results', async () => {
  const h = await harness()
  try {
    await h.click(opener)
    const oldReads = [...h.calls]
    h.state.value.imageId = 'photo-two'
    await h.flush()
    assert.equal(h.host.querySelector('.feedback-form'), null)
    await h.click(opener)
    oldReads[0].resolve({
      feedback: { revision: 8, input: { crop: 'maize', diagnosis: 'healthy' }, saved_at: 'old' },
      expected_request_id: 'old',
    })
    oldReads[1].resolve({ items: [] })
    await h.flush()
    assert.match(h.host.textContent, /正在读取/)
    resolveRead(h)
    await h.flush()
    assert.equal(h.button('玉米').getAttribute('aria-pressed'), 'false')
    await h.click('小麦')
    await h.click('健康')
    h.host.querySelector('[role=checkbox]').click()
    await h.flush()
    await h.click('保存本张纠错')
    const oldPost = h.calls.findLast((c) => c.method === 'POST')
    h.state.value.imageId = 'photo-three'
    await h.flush()
    await h.click(opener)
    oldPost.reject(new Error('late failure'))
    await h.flush()
    assert.match(h.host.textContent, /正在读取/)
    assert.doesNotMatch(h.host.textContent, /late failure/)
    assert.equal(h.host.querySelector('.feedback-saved'), null)
    resolveRead(h)
    await h.flush()
    assert.equal(h.host.querySelector('[role=checkbox]').getAttribute('aria-checked'), 'false')
    assert.ok(h.calls.every((c) => !c.url.includes('vision') && !c.url.includes('messages')))
  } finally {
    await h.close()
  }
})


test('feedback rejects stale request snapshots and clears consent on request or session changes', async()=>{
 const h=await harness()
 try{
  h.state.value={...h.state.value,expectedRequestId:'4'.repeat(32),contextKey:'admin-one'};await h.flush()
  await h.click(opener);resolveRead(h);await h.flush()
  assert.match(h.host.textContent,/预测版本已变化/)
  assert.equal(h.calls.filter(x=>x.method==='POST').length,0)
  h.state.value={...h.state.value,expectedRequestId:'3'.repeat(32)};await h.flush()
  await h.click(opener);resolveRead(h);await h.flush()
  h.host.querySelector('[role=checkbox]').click();await h.flush()
  assert.equal(h.host.querySelector('[role=checkbox]').getAttribute('aria-checked'),'true')
  h.state.value={...h.state.value,contextKey:'admin-two'};await h.flush()
  assert.equal(h.host.querySelector('.feedback-form'),null)
  assert.equal(h.calls.filter(x=>x.method==='POST').length,0)
 }finally{await h.close()}
})
