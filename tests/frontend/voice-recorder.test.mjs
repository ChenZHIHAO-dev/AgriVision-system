import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import vm from 'node:vm'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
function platformSource(source, platform) {
  const stack = [true]
  return source
    .split('\n')
    .filter((line) => {
      const match = line.match(/\/\/ #(ifdef|ifndef) ([A-Z0-9-]+)/)
      if (match) {
        const yes = match[2] === platform
        stack.push(stack.at(-1) && (match[1] === 'ifdef' ? yes : !yes))
        return false
      }
      if (line.match(/\/\/ #endif/)) {
        stack.pop()
        return false
      }
      return stack.at(-1)
    })
    .join('\n')
}
async function bundle(platform) {
  const result = await build({
    entryPoints: [path.join(root, 'apps/client/src/lib/voiceRecorder.ts')],
    bundle: true,
    write: false,
    format: 'cjs',
    platform: 'node',
    define: { 'import.meta.env.BASE_URL': '"/"' },
    plugins: [
      {
        name: 'voice-platform',
        setup(builder) {
          builder.onLoad({ filter: /voiceRecorder\.ts$/ }, async ({ path: filename }) => ({
            contents: platformSource(await readFile(filename, 'utf8'), platform),
            loader: 'ts',
            resolveDir: path.dirname(filename),
          }))
        },
      },
    ],
  })
  return result.outputFiles[0].text
}
const [h5, native] = await Promise.all([bundle('H5'), bundle('MP-WEIXIN')])
function clock() {
  let now = 1000,
    next = 0
  const timers = new Map()
  return {
    Date: class extends Date {
      static now() {
        return now
      }
    },
    setTimeout(fn, ms) {
      const id = ++next
      timers.set(id, { at: now + ms, fn })
      return id
    },
    clearTimeout(id) {
      timers.delete(id)
    },
    advance(ms) {
      const end = now + ms
      while (true) {
        const task = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0]
        if (!task) break
        timers.delete(task[0])
        now = task[1].at
        task[1].fn()
      }
      now = end
    },
  }
}
function evaluate(code, globals = {}) {
  const module = { exports: {} }
  const entries = Object.entries(globals)
  new Function('module', 'exports', 'require', ...entries.map(([key]) => key), code)(
    module,
    module.exports,
    createRequire(import.meta.url),
    ...entries.map(([, value]) => value),
  )
  return module.exports
}
function callbacks() {
  const events = [],
    results = [],
    errors = [],
    levels = []
  return {
    events,
    results,
    errors,
    levels,
    callbacks: {
      onStart: () => events.push('start'),
      onLevel: (value) => levels.push(value),
      onResult: (value) => results.push(value),
      onError: (value) => errors.push(value),
    },
  }
}
function nativeHarness() {
  const time = clock(),
    listeners = {},
    removed = [],
    starts = []
  let stopCount = 0
  const manager = {
    onStart(fn) {
      ;(listeners.start ||= []).push(fn)
    },
    onStop(fn) {
      ;(listeners.stop ||= []).push(fn)
    },
    onError(fn) {
      ;(listeners.error ||= []).push(fn)
    },
    onInterruptionBegin(fn) {
      ;(listeners.interrupt ||= []).push(fn)
    },
    start(options) {
      starts.push(options)
    },
    stop() {
      stopCount++
    },
  }
  const uni = {
    getRecorderManager: () => manager,
    onAppHide: (fn) => (listeners.hide ||= []).push(fn),
    getFileSystemManager: () => ({ unlink: ({ filePath }) => removed.push(filePath) }),
  }
  const { createVoiceRecorder } = evaluate(native, {
    uni,
    setTimeout: time.setTimeout,
    clearTimeout: time.clearTimeout,
    Date: time.Date,
  })
  return {
    createVoiceRecorder,
    time,
    listeners,
    starts,
    removed,
    stopCount: () => stopCount,
    emit: (kind, value) => listeners[kind]?.forEach((fn) => fn(value)),
  }
}

test('native WAV recording has one shared listener set and an idempotent file release', () => {
  const h = nativeHarness(),
    a = callbacks(),
    b = callbacks()
  const first = h.createVoiceRecorder(a.callbacks),
    second = h.createVoiceRecorder(b.callbacks)
  assert.equal(h.starts.length, 0, 'constructing the controller must not open the microphone')
  first.start()
  assert.deepEqual(h.starts[0], {
    duration: 60000,
    sampleRate: 16000,
    numberOfChannels: 1,
    format: 'wav',
  })
  assert.deepEqual(a.events, [])
  h.emit('start')
  h.time.advance(850)
  first.stop()
  h.emit('stop', { tempFilePath: '/tmp/first.wav' })
  assert.equal(a.results[0].durationSeconds, 0.85)
  a.results[0].release()
  a.results[0].release()
  assert.deepEqual(h.removed, ['/tmp/first.wav'])
  second.start()
  h.emit('start')
  h.time.advance(1000)
  second.stop()
  h.emit('stop', { tempFilePath: '/tmp/second.wav' })
  assert.equal(a.results.length, 1)
  assert.equal(b.results.length, 1)
  assert.equal(h.listeners.stop.length, 1)
  assert.equal(h.listeners.start.length, 1)
  assert.equal(h.listeners.hide.length, 1)
})

test('a cancelled permission-pending native session drains before a newer controller can start', () => {
  const h = nativeHarness(),
    a = callbacks(),
    b = callbacks()
  const first = h.createVoiceRecorder(a.callbacks),
    second = h.createVoiceRecorder(b.callbacks)
  first.start()
  first.cancel()
  second.start()
  assert.equal(h.starts.length, 1)
  assert.match(b.errors[0], /上一段/)
  h.emit('start')
  assert.equal(h.stopCount(), 1)
  h.emit('stop', { tempFilePath: '/tmp/cancelled.wav' })
  assert.deepEqual(a.events, [])
  assert.deepEqual(a.results, [])
  assert.deepEqual(a.errors, [])
  assert.deepEqual(h.removed, ['/tmp/cancelled.wav'])
  second.start()
  h.emit('start')
  h.time.advance(1000)
  second.stop()
  h.emit('stop', { tempFilePath: '/tmp/current.wav' })
  assert.equal(b.results.length, 1)
  assert.equal(a.results.length, 0)
})

test('native short recordings, permission denial, app hiding, and 60 second cutoff preserve cancellation semantics', () => {
  const h = nativeHarness(),
    a = callbacks(),
    recorder = h.createVoiceRecorder(a.callbacks)
  recorder.start()
  h.emit('start')
  h.time.advance(200)
  recorder.stop()
  h.emit('stop', { tempFilePath: '/tmp/short.wav' })
  assert.match(a.errors.pop(), /太短/)
  assert.equal(a.results.length, 0)
  recorder.start()
  h.emit('error', { errMsg: 'authorize:fail auth deny' })
  assert.match(a.errors.pop(), /麦克风权限/)
  recorder.start()
  h.emit('start')
  h.time.advance(60000)
  assert.equal(h.stopCount(), 2)
  h.emit('stop', { tempFilePath: '/tmp/max.wav' })
  assert.equal(a.results[0].durationSeconds, 60)
  recorder.start()
  h.emit('start')
  h.emit('hide')
  h.emit('stop', { tempFilePath: '/tmp/hidden.wav' })
  assert.equal(a.results.length, 1)
  assert.match(a.errors.pop(), /取消/)
})

const flush = async () => {
  for (let i = 0; i < 8; i++) await Promise.resolve()
}
function browserHarness() {
  const time = clock(),
    pending = [],
    contexts = [],
    urls = new Map(),
    revoked = []
  class Node {
    connect() {}
    disconnect() {
      this.disconnected = true
    }
  }
  class Context {
    state = 'running'
    sampleRate = 16000
    destination = new Node()
    constructor() {
      contexts.push(this)
    }
    resume() {
      return Promise.resolve()
    }
    close() {
      this.state = 'closed'
      return Promise.resolve()
    }
    createMediaStreamSource() {
      return new Node()
    }
    createGain() {
      return Object.assign(new Node(), { gain: { value: 1 } })
    }
    createScriptProcessor() {
      return (this.processor = new Node())
    }
  }
  const document = Object.assign(new EventTarget(), { hidden: false }),
    window = Object.assign(new EventTarget(), { isSecureContext: true, AudioContext: Context })
  const navigator = {
    mediaDevices: {
      getUserMedia: () => new Promise((resolve, reject) => pending.push({ resolve, reject })),
    },
  }
  const URL = {
    createObjectURL: (blob) => {
      const url = 'blob:fake-' + urls.size
      urls.set(url, blob)
      return url
    },
    revokeObjectURL: (url) => revoked.push(url),
  }
  const { createVoiceRecorder } = evaluate(h5, {
    navigator,
    document,
    window,
    AudioWorkletNode: undefined,
    URL,
    Blob,
    setTimeout: time.setTimeout,
    clearTimeout: time.clearTimeout,
  })
  function stream() {
    const track = Object.assign(new EventTarget(), {
      stopped: false,
      stop() {
        this.stopped = true
      },
    })
    return { track, getTracks: () => [track], getAudioTracks: () => [track] }
  }
  function pcm(context, samples) {
    context.processor.onaudioprocess({ inputBuffer: { getChannelData: () => samples } })
  }
  return { createVoiceRecorder, pending, contexts, urls, revoked, stream, pcm, document, time }
}

test('browser cancellation stops a late microphone stream without leaking it into a new recording', async () => {
  const h = browserHarness(),
    a = callbacks(),
    recorder = h.createVoiceRecorder(a.callbacks)
  assert.equal(h.pending.length, 0)
  recorder.start()
  recorder.cancel()
  recorder.start()
  const old = h.stream(),
    live = h.stream()
  h.pending[0].resolve(old)
  await flush()
  assert.equal(old.track.stopped, true)
  assert.deepEqual(a.events, [])
  h.pending[1].resolve(live)
  await flush()
  assert.deepEqual(a.events, ['start'])
  h.pcm(h.contexts[0], new Float32Array(16000).fill(0.1))
  recorder.stop()
  await flush()
  assert.equal(live.track.stopped, true)
  assert.equal(h.contexts[0].state, 'closed')
  assert.equal(a.results.length, 1)
  const result = a.results[0],
    wav = new DataView(await h.urls.get(result.path).arrayBuffer())
  assert.equal(result.durationSeconds, 1)
  assert.equal(wav.getUint32(24, true), 16000)
  assert.equal(wav.getUint16(22, true), 1)
  assert.equal(wav.byteLength, 32044)
  assert.ok(a.levels.some((value) => value > 0 && value < 1))
  result.release()
  result.release()
  assert.deepEqual(h.revoked, [result.path])
})

test('browser permission refusal, short audio, and page hiding do not emit a transcription result', async () => {
  const h = browserHarness(),
    a = callbacks(),
    recorder = h.createVoiceRecorder(a.callbacks)
  recorder.start()
  h.pending[0].reject(Object.assign(new Error('denied'), { name: 'NotAllowedError' }))
  await flush()
  assert.match(a.errors.pop(), /麦克风权限/)
  recorder.start()
  const stream = h.stream()
  h.pending[1].resolve(stream)
  await flush()
  h.pcm(h.contexts[0], new Float32Array(1600))
  recorder.stop()
  await flush()
  assert.match(a.errors.pop(), /太短/)
  recorder.start()
  const next = h.stream()
  h.pending[2].resolve(next)
  await flush()
  h.document.hidden = true
  h.document.dispatchEvent(new Event('visibilitychange'))
  assert.equal(next.track.stopped, true)
  assert.equal(a.results.length, 0)
  assert.match(a.errors.pop(), /取消/)
})

test('worklet captures variable stereo block sizes, mixes to mono and flushes final PCM once', async () => {
  let Processor
  class Base {
    port = {
      messages: [],
      onmessage: null,
      postMessage(data) {
        this.messages.push(data)
      },
    }
  }
  vm.runInNewContext(
    await readFile(path.join(root, 'apps/client/src/static/audio/recorder-worklet.js'), 'utf8'),
    {
      AudioWorkletProcessor: Base,
      registerProcessor: (_, ctor) => {
        Processor = ctor
      },
      Float32Array,
    },
  )
  const processor = new Processor()
  processor.process([[new Float32Array(77).fill(0.2), new Float32Array(77).fill(0.4)]])
  processor.process([[new Float32Array(221).fill(0.2), new Float32Array(221).fill(0.4)]])
  processor.port.onmessage({ data: { type: 'flush' } })
  assert.equal(processor.port.messages[0].samples.length, 298)
  assert.ok(Math.abs(processor.port.messages[0].samples[0] - 0.3) < 1e-6)
  assert.equal(processor.port.messages[1].type, 'flushed')
  assert.equal(processor.process([[new Float32Array(128)]]), false)
})
