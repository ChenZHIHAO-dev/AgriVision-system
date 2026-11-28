import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'
import { compileScript, compileStyle, parse } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const compiled = await build({
  stdin: {
    contents:
      "export { default as Dashboard } from './apps/client/src/components/DashboardHome.vue'; export { createApp, h, nextTick, ref } from 'vue'",
    resolveDir: root,
  },
  bundle: true,
  write: false,
  format: 'cjs',
  platform: 'node',
  define: { 'process.env.NODE_ENV': '"production"', 'import.meta.env.BASE_URL': '"/"' },
  plugins: [
    {
      name: 'dashboard-test-components',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]api\.ts$/ }, () => ({
          contents: 'export const imageUrl = () => ""',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          const name = path.basename(filename)
          if (name === 'AppIcon.vue')
            return { contents: 'export default { render: () => null }', loader: 'js' }
          if (name === 'KnowledgeLibrary.vue') {
            return {
              contents:
                "import { h } from 'vue'; export default { props: ['section'], render() { return h('section', {'data-library-section': this.section}) } }",
              loader: 'js',
            }
          }
          const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
          return {
            contents: compileScript(descriptor, {
              id: 'dashboard-record-test',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'scroll-view', 'image'].includes(tag),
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

test('home has public crop atlas and knowledge instead of private diagnosis history', async () => {
  const window = new Window(),
    environment = new Map()
  for (const name of ['window', 'document', 'Element', 'SVGElement', 'HTMLElement', 'Node']) {
    environment.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      value: name === 'window' ? window : window[name],
      configurable: true,
    })
  }
  const module = { exports: {} }
  new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
    module,
    module.exports,
    createRequire(import.meta.url),
  )
  const { createApp, Dashboard, h, ref, nextTick } = module.exports
  const section = ref('resources'),
    actions = []
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h(Dashboard, {
        cards: [],
        mobile: true,
        section: section.value,
        'onUpdate:section': (value) => (section.value = value),
        onCapture: () => actions.push('capture'),
        onDiagnose: () => actions.push('diagnose'),
        onConsult: () => actions.push('consult'),
        onLibrary: (crop) => actions.push(crop),
      }),
  })
  try {
    app.mount(host)
    assert.doesNotMatch(host.textContent, /最近记录|登录后查看记录/)
    assert.equal(host.querySelectorAll('.home-action').length, 3)
    for (const button of host.querySelectorAll('.home-action')) button.click()
    assert.deepEqual(actions, ['capture', 'diagnose', 'consult'])
    assert.equal(host.querySelectorAll('.atlas-card').length, 7)
    host.querySelector('[aria-label="查看番茄病害与种植资料"]').click()
    assert.equal(actions.at(-1), 'tomato')
    host.querySelectorAll('.atlas-filters button')[2].click()
    await nextTick()
    assert.equal(host.querySelectorAll('.atlas-card').length, 4)
    host.querySelectorAll('[role="tab"]')[1].click()
    await nextTick()
    assert.equal(
      host.querySelector('[data-library-section]').getAttribute('data-library-section'),
      'news',
    )
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, descriptor] of environment) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor)
      else delete globalThis[name]
    }
  }
})

test('WeChat dashboard gives the component host a full-width box before laying out its contents', async () => {
  const filename = path.join(root, 'apps/client/src/components/DashboardHome.vue')
  const { descriptor } = parse(await readFile(filename, 'utf8'), { filename })
  const wechatStyle = descriptor.styles.find((style) => style.content.includes('#ifdef MP-WEIXIN'))
  assert.ok(wechatStyle)
  const { code, errors } = compileStyle({
    source: wechatStyle.content,
    filename,
    id: 'dashboard-layout-test',
    scoped: wechatStyle.scoped,
  })
  assert.deepEqual(errors, [])
  const hostRule = code.match(/:host\s*\{([^}]+)\}/)?.[1]
  assert.ok(hostRule, 'the rule must target the native host without a Vue scope qualifier')
  assert.match(hostRule, /(^|;)\s*width:\s*100%;/)
  assert.match(hostRule, /(^|;)\s*min-width:\s*0;/)
})
