import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { build } from 'esbuild'
import { compileScript, parse } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'

const root = process.cwd()
function platformSource(source, platform) {
  const active = [true]
  return source
    .split('\n')
    .filter((line) => {
      const condition = line.match(/#(ifdef|ifndef)\s+(H5|MP-WEIXIN|APP-PLUS)/)
      if (condition) {
        active.push(
          active.at(-1) &&
            (condition[1] === 'ifdef' ? condition[2] === platform : condition[2] !== platform),
        )
        return false
      }
      if (line.includes('#endif')) {
        active.pop()
        return false
      }
      return active.at(-1)
    })
    .join('\n')
}
const compiled = new Map()
for (const platform of ['H5', 'MP-WEIXIN', 'APP-PLUS']) {
  const code = await build({
    stdin: {
      contents:
        "export {default as Camera} from './apps/client/src/components/GuidedCamera.vue'; export {createApp,h,nextTick} from 'vue'",
      resolveDir: root,
    },
    bundle: true,
    write: false,
    platform: 'node',
    format: 'cjs',
    define: { 'process.env.NODE_ENV': '"test"' },
    plugins: [
      {
        name: 'camera-platform',
        setup(builder) {
          builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
            const { descriptor } = parse(
              platformSource(await readFile(filename, 'utf8'), platform),
              { filename },
            )
            return {
              contents: compileScript(descriptor, {
                id: 'camera-test',
                inlineTemplate: true,
                templateOptions: {
                  compilerOptions: {
                    isCustomElement: (tag) =>
                      ['view', 'text', 'cover-view', 'camera'].includes(tag),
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
  compiled.set(platform, code.outputFiles[0].text)
}
const deferred = () => {
  let resolve, reject
  const promise = new Promise((a, b) => {
    resolve = a
    reject = b
  })
  return { promise, resolve, reject }
}
async function mount(platform, run, config = {}) {
  const window = new Window(),
    previous = new Map(),
    emitted = []
  for (const name of [
    'window',
    'document',
    'navigator',
    'Element',
    'SVGElement',
    'HTMLElement',
    'Node',
    'URL',
  ]) {
    previous.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
    Object.defineProperty(globalThis, name, {
      value: name === 'window' ? window : window[name],
      configurable: true,
    })
  }
  const request = deferred(),
    stops = [],
    scope = {},
    contextCalls = [],
    captures = []
  const stream = { getTracks: () => [{ stop: () => stops.push('stop') }] }
  Object.defineProperty(window.navigator, 'mediaDevices', {
    value: { getUserMedia: () => request.promise },
    configurable: true,
  })
  window.HTMLMediaElement.prototype.play = config.play || (() => Promise.resolve())
  window.HTMLMediaElement.prototype.pause = () => {}
  const mediaSources = new WeakMap()
  Object.defineProperty(window.HTMLMediaElement.prototype, 'srcObject', {
    get() {
      return mediaSources.get(this) || null
    },
    set(value) {
      mediaSources.set(this, value)
    },
    configurable: true,
  })

  Object.defineProperty(window.HTMLVideoElement.prototype, 'videoWidth', {
    get: () => 1920,
    configurable: true,
  })
  Object.defineProperty(window.HTMLVideoElement.prototype, 'videoHeight', {
    get: () => 1080,
    configurable: true,
  })
  window.HTMLCanvasElement.prototype.getContext = () => ({
    drawImage: (...args) => captures.push(args),
  })
  let encode
  window.HTMLCanvasElement.prototype.toBlob = function (callback) {
    encode = callback
  }
  window.URL.createObjectURL = () => {
    captures.push('url')
    return 'blob:captured'
  }
  const module = { exports: {} }
  new Function('module', 'exports', 'require', 'uni', compiled.get(platform))(
    module,
    module.exports,
    createRequire(import.meta.url),
    {
      createCameraContext: (value) => {
        contextCalls.push(value)
        return { takePhoto: (options) => captures.push(options) }
      },
    },
  )
  const { Camera, createApp, h, nextTick } = module.exports
  const trigger = document.createElement('button')
  document.body.append(trigger)
  trigger.focus()
  const host = document.createElement('div')
  document.body.append(host)
  const app = createApp({
    render: () =>
      h('div', { class: 'av-app' }, [
        h('main', { class: 'main-shell' }, [h('button', {}, 'background')]),
        h(Camera, {
          purpose: config.purpose || 'diagnosis',
          onClose: () => emitted.push(['close']),
          onAlbum: () => emitted.push(['album']),
          onSystem: () => emitted.push(['system']),
          onPhoto: (path) => emitted.push(['photo', path]),
        }),
      ]),
  })
  app.config.globalProperties.$scope = scope
  app.mount(host)
  const settle = async () => {
    await Promise.resolve()
    await Promise.resolve()
    await nextTick()
  }
  try {
    await run({
      host,
      trigger,
      window,
      request,
      stream,
      stops,
      emitted,
      contextCalls,
      captures,
      scope,
      unmount: () => app.unmount(),
      settle,
      encode: () => encode,
    })
  } finally {
    app.unmount()
    await window.happyDOM.close()
    for (const [name, value] of previous)
      value ? Object.defineProperty(globalThis, name, value) : delete globalThis[name]
  }
}

test('H5 uses a native video and releases the camera before leaving for the album', async () => {
  await mount('H5', async ({ host, request, stream, stops, emitted, settle }) => {
    const video = host.querySelector('#guided-camera-video')
    assert.equal(video.tagName, 'VIDEO')
    assert.equal(video.muted, true)
    assert.equal(video.playsInline, true)
    request.resolve(stream)
    await settle()
    assert.equal(video.srcObject, stream)
    host.querySelector('[aria-label="从相册选照片"]').click()
    assert.deepEqual(stops, ['stop'])
    assert.deepEqual(emitted, [['album']])
    assert.equal(host.querySelector('#guided-camera-video'), null)
  })
})
test('closing H5 while permission is pending stops a late stream without emission', async () => {
  await mount('H5', async ({ host, request, stream, stops, emitted, settle, unmount }) => {
    host.querySelector('[aria-label="关闭相机"]').click()
    unmount()
    request.resolve(stream)
    await settle()
    assert.deepEqual(stops, ['stop'])
    assert.deepEqual(emitted, [['close']])
  })
})
test('H5 play rejection stops tracks and exposes the system camera fallback', async () => {
  await mount(
    'H5',
    async ({ host, request, stream, stops, settle, emitted }) => {
      request.resolve(stream)
      await settle()
      assert.deepEqual(stops, ['stop'])
      assert.ok(host.querySelector('.camera-unavailable'))
      assert.equal(host.querySelector('.camera-frame'), null)
      host.querySelector('.system-camera-action').click()
      assert.deepEqual(emitted, [['system']])
    },
    { play: () => Promise.reject(new Error('play denied')) },
  )
})
test('H5 captures actual video dimensions once and transfers the photo after releasing tracks', async () => {
  await mount('H5', async ({ host, request, stream, captures, stops, emitted, settle, encode }) => {
    request.resolve(stream)
    await settle()
    const shutter = host.querySelector('[aria-label="拍摄照片"]')
    shutter.click()
    shutter.click()
    assert.equal(captures.length, 1)
    const [video, x, y, width, height] = captures[0]
    assert.equal(video.tagName, 'VIDEO')
    assert.deepEqual([x, y, width, height], [0, 0, 1800, 1013])
    encode()(new Blob(['test'], { type: 'image/jpeg' }))
    assert.deepEqual(stops, ['stop'])
    assert.deepEqual(emitted, [['photo', 'blob:captured']])
  })
})
test('H5 does not create or emit a photo when encoding finishes after closing', async () => {
  await mount('H5', async ({ host, request, stream, captures, emitted, settle, encode }) => {
    request.resolve(stream)
    await settle()
    host.querySelector('[aria-label="拍摄照片"]').click()
    host.querySelector('[aria-label="关闭相机"]').click()
    encode()(new Blob(['test']))
    assert.equal(captures.includes('url'), false)
    assert.deepEqual(emitted, [['close']])
  })
})
test('WeChat uses the component scope and ignores a photo callback after closing', async () => {
  await mount(
    'MP-WEIXIN',
    async ({ host, window, captures, contextCalls, scope, emitted, settle }) => {
      const camera = host.querySelector('camera')
      camera.dispatchEvent(new window.Event('initdone'))
      await settle()
      host.querySelector('[aria-label="拍摄照片"]').click()
      assert.deepEqual(contextCalls, [scope])
      assert.equal(captures.length, 1)
      host.querySelector('[aria-label="关闭相机"]').click()
      captures[0].success({ tempImagePath: 'wxfile://late-photo' })
      assert.deepEqual(emitted, [['close']])
    },
  )
})
test('WeChat native errors remove the camera so fallback controls remain visible', async () => {
  await mount('MP-WEIXIN', async ({ host, window, settle }) => {
    host.querySelector('camera').dispatchEvent(new window.Event('error'))
    await settle()
    assert.equal(host.querySelector('camera'), null)
    assert.ok(host.querySelector('.camera-unavailable'))
    assert.equal(host.querySelector('.camera-frame'), null)
  })
})
test('App presents guidance with a working system-camera action without embedding unsupported camera', async () => {
  await mount('APP-PLUS', async ({ host, emitted, settle }) => {
    await settle()
    assert.equal(host.querySelector('camera,video'), null)
    host.querySelector('.system-camera-action').click()
    assert.deepEqual(emitted, [['system']])
  })
})

test('H5 camera traps keyboard focus, activates controls with Enter and restores focus after Escape', async () => {
  await mount(
    'H5',
    async ({ host, trigger, window, request, stream, emitted, settle, unmount }) => {
      request.resolve(stream)
      await settle()
      const close = host.querySelector('[aria-label="关闭相机"]')
      const shutter = host.querySelector('[aria-label="拍摄照片"]')
      assert.equal(document.activeElement, close)
      assert.equal(host.querySelector('.main-shell').inert, true)
      close.dispatchEvent(
        new window.KeyboardEvent('keydown', {
          key: 'Tab',
          shiftKey: true,
          bubbles: true,
          cancelable: true,
        }),
      )
      assert.equal(document.activeElement, shutter)
      shutter.dispatchEvent(
        new window.KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true }),
      )
      assert.equal(document.activeElement, close)
      close.dispatchEvent(
        new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }),
      )
      assert.deepEqual(emitted, [['close']])
      unmount()
      await settle()
      assert.equal(document.activeElement, trigger)
    },
  )
})

test('H5 camera keyboard Enter activates the album action', async () => {
  await mount('H5', async ({ host, window, request, stream, emitted, settle }) => {
    request.resolve(stream)
    await settle()
    const album = host.querySelector('[aria-label="从相册选照片"]')
    album.focus()
    album.dispatchEvent(
      new window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }),
    )
    assert.deepEqual(emitted, [['album']])
    for (const corner of host.querySelectorAll('.frame-corner'))
      assert.equal(corner.children.length, 2)
  })
})

test('crop camera explicitly accepts a complete leaf and keeps one crop per photograph across platforms', async () => {
  for (const platform of ['H5', 'MP-WEIXIN', 'APP-PLUS']) {
    await mount(
      platform,
      async ({ host, settle }) => {
        await settle()
        const instructions = host.textContent
        assert.ok(instructions.includes(platform === 'APP-PLUS' ? '拍清完整叶形' : '叶片也可拍'))
        assert.ok(!instructions.includes('拍完整根部'))
        assert.ok(instructions.includes('每张只拍一种'))
      },
      { purpose: 'crop' },
    )
  }
})
