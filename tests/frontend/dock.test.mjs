import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { build } from 'esbuild'
import { compileScript, parse } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const compiled = await build({
  stdin: {
    contents:
      "export {default as Dock} from './apps/client/src/components/NavigationDock.vue'; export {createApp,h,ref,nextTick} from 'vue'",
    resolveDir: root,
    loader: 'ts',
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"' },
  plugins: [
    {
      name: 'vue-dock-component',
      setup(builder) {
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: name }) => {
          if (path.basename(name) === 'AppIcon.vue')
            return {
              contents:
                "import {h} from 'vue'; export default { props:['name'], setup(props) { return () => h('span',{'aria-hidden':'true'},props.name) } }",
              loader: 'js',
            }
          // This harness exercises the H5 event bindings, not the native selector API.
          const source = (await readFile(name, 'utf8')).replace(
            /\/\/ #ifndef H5[\s\S]*?\/\/ #endif/g,
            '',
          )
          const { descriptor } = parse(source, { filename: name })
          const script = compileScript(descriptor, {
            id: 'dock-component-test',
            inlineTemplate: true,
            templateOptions: {
              compilerOptions: { isCustomElement: (tag) => ['view', 'text'].includes(tag) },
            },
          })
          return { contents: script.content, loader: 'ts', resolveDir: path.dirname(name) }
        })
      },
    },
  ],
})

function timerClock() {
  let now = 10000,
    next = 0
  const tasks = new Map()
  return {
    Date: class extends Date {
      static now() {
        return now
      }
    },
    setTimeout(callback, delay = 0) {
      const id = ++next
      tasks.set(id, { at: now + delay, callback })
      return id
    },
    clearTimeout(id) {
      tasks.delete(id)
    },
    advance(ms) {
      const end = now + ms
      while (true) {
        const task = [...tasks]
          .filter(([, item]) => item.at <= end)
          .sort((a, b) => a[1].at - b[1].at)[0]
        if (!task) break
        now = task[1].at
        tasks.delete(task[0])
        task[1].callback()
      }
      now = end
    },
  }
}

async function mounted(run) {
  // Isolated unit DOM; no browser, user tab, network or native window is controlled.
  const window = new Window(),
    previous = new Map(),
    clock = timerClock()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    previous.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      value: name === 'window' ? window : window[name],
      configurable: true,
      writable: true,
    })
  }
  const module = { exports: {} }
  new Function(
    'module',
    'exports',
    'require',
    'setTimeout',
    'clearTimeout',
    'Date',
    'uni',
    compiled.outputFiles[0].text,
  )(
    module,
    module.exports,
    createRequire(import.meta.url),
    clock.setTimeout,
    clock.clearTimeout,
    clock.Date,
    { getStorageSync: () => 'light' },
  )
  const { Dock, createApp, h, ref, nextTick } = module.exports
  const active = ref('identify'),
    hidden = ref(false),
    changes = [],
    actions = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(Dock, {
        active: active.value,
        keyboardOpen: hidden.value,
        onCapture: () => actions.push('capture'),
        onConsult: () => actions.push('consult'),
        onNavigate: (page) => {
          changes.push(page)
          active.value = page
        },
      }),
  })
  try {
    app.mount(host)
    const bar = host.querySelector('.av-dock')
    bar.querySelector('.dock-tabs').getBoundingClientRect = () => ({
      left: 12,
      top: 776,
      width: 366,
      height: 58,
      right: 378,
      bottom: 834,
      x: 12,
      y: 776,
      toJSON() {
        return {}
      },
    })
    const point = (target, type, x = 73, y = 795, pointerType = 'mouse', pointerId = 9) =>
      target.dispatchEvent(
        new window.PointerEvent('pointer' + type, {
          isPrimary: true,
          pointerId,
          pointerType,
          bubbles: true,
          cancelable: true,
          button: 0,
          clientX: x,
          clientY: y,
        }),
      )
    await run({
      window,
      host,
      bar,
      buttons: [...bar.querySelectorAll('button')],
      changes,
      actions,
      active,
      clock,
      tick: nextTick,
      point,
      hidden,
    })
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, descriptor] of previous) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor)
      else delete globalThis[name]
    }
  }
}

test('five-slot navigation separates camera action from diagnosis and AI destinations', async () => {
  await mounted(async ({ buttons, changes, actions, active, tick }) => {
    assert.equal(buttons.length, 5)
    assert.deepEqual(
      buttons.map((button) => button.getAttribute('aria-label')),
      ['首页', '诊断', '拍照识别作物', 'AI 对话', '我的'],
    )
    assert.equal(buttons[1].getAttribute('aria-current'), 'page')
    buttons[2].click()
    assert.deepEqual(actions, ['capture'])
    assert.deepEqual(changes, [])
    buttons[3].click()
    assert.deepEqual(actions, ['capture', 'consult'])
    active.value = 'assistant'
    await tick()
    assert.equal(buttons[3].getAttribute('aria-current'), 'page')
    buttons[4].click()
    await tick()
    assert.deepEqual(changes, ['profile'])
    assert.equal(buttons[4].getAttribute('aria-current'), 'page')
    buttons[0].click()
    await tick()
    assert.equal(buttons[0].getAttribute('aria-current'), 'page')
    active.value = 'history'
    await tick()
    assert.equal(buttons[1].getAttribute('aria-current'), 'page')
  })
})
test('keyboard hides and disables all navigation actions without moving the current page', async () => {
  await mounted(async ({ buttons, hidden, bar, changes, actions, tick }) => {
    hidden.value = true
    await tick()
    assert.equal(bar.getAttribute('aria-hidden'), 'true')
    for (const button of buttons) {
      assert.equal(button.disabled, true)
      button.click()
    }
    assert.deepEqual(changes, [])
    assert.deepEqual(actions, [])
    hidden.value = false
    await tick()
    buttons[2].click()
    assert.deepEqual(actions, ['capture'])
  })
})
