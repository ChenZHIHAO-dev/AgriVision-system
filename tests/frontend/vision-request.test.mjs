import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { transform } from 'esbuild'
import { computed, ref, watch } from 'vue'

// Exercise the actual page block, with transport/navigation injected, not a mirrored controller.
const page = await readFile('apps/client/src/pages/index/index.vue', 'utf8')
const start = page.indexOf('const visionBusy = ref(false)')
const end = page.indexOf('async function sendMessage(', start)
assert.ok(start > 0 && end > start)
const { code } = await transform(
  `function setup(state) {
  const { current, mode, user, viewPath, busy, error, request, showError, openChat, onUnmounted } = state;
  const dataMode = () => mode.value;
  ${page.slice(start, end)}
  return { requestVision, visionBusy };
}`,
  { loader: 'ts' },
)
const setup = new Function('ref', 'computed', 'watch', code + '; return setup')(
  ref,
  computed,
  watch,
)
const record = (id = 'case-one') => ({
  id,
  crop: 'maize',
  status: 'identified',
  images: [{ id: 'photo-one' }],
  versions: [{ request_id: 'confirmation-one' }],
  recognition: { image_results: [{ image_id: 'photo-one', routing: { crop_id: 'maize' } }] },
})
function harness() {
  const calls = [],
    errors = [],
    opened = [],
    cleanup = []
  const state = {
    current: ref(record()),
    mode: ref('live'),
    user: ref({ id: 'owner' }),
    viewPath: ref({ page: 'identify', caseId: 'case-one', layers: ['result'] }),
    busy: ref(false),
    error: ref(''),
    request: (url, method, body) =>
      new Promise((resolve, reject) => calls.push({ url, method, body, resolve, reject })),
    showError: (error) => errors.push(error),
    openChat: () => opened.push(true),
    onUnmounted: (callback) => cleanup.push(callback),
  }
  return { ...setup(state), state, calls, errors, opened, cleanup }
}
const changes = {
  page: (h) => {
    h.state.viewPath.value = { page: 'history', caseId: null, layers: [] }
  },
  image: (h) => {
    h.state.current.value.images = [{ id: 'photo-two' }]
  },
  withdrawal: (h) => {
    h.state.current.value.recognition.image_results[0].routing.crop_id = null
  },
  confirmation: (h) => {
    h.state.current.value.versions.push({ request_id: 'confirmation-two' })
  },
  reentry: (h) => {
    h.state.current.value = record('other')
    h.state.current.value = record()
  },
  logout: (h) => {
    h.state.user.value = null
  },
  unmount: (h) => h.cleanup.forEach((callback) => callback()),
}
for (const [name, change] of Object.entries(changes)) {
  for (const outcome of ['success', 'failure']) {
    test(`late vision ${outcome} after ${name} cannot reload, report errors or release another lock`, async () => {
      const h = harness(),
        task = h.requestVision('photo-one')
      assert.equal(h.calls.length, 1)
      change(h)
      assert.equal(h.visionBusy.value, false)
      h.state.busy.value = true // An unrelated new recognition owns this lock.
      outcome === 'failure' ? h.calls[0].reject(new Error('late failure')) : h.calls[0].resolve({})
      await task
      assert.equal(h.calls.length, 1)
      assert.deepEqual(h.errors, [])
      assert.deepEqual(h.opened, [])
      assert.equal(h.state.busy.value, true)
    })
  }
}
test('old finally cannot release the lock of a newer vision request in the same case', async () => {
  const h = harness(),
    first = h.requestVision('photo-one')
  changes.reentry(h)
  const second = h.requestVision('photo-one')
  assert.equal(h.calls.length, 2)
  h.calls[0].reject(new Error('old provider failed'))
  await first
  assert.equal(h.visionBusy.value, true)
  assert.deepEqual(h.errors, [])
  h.calls[1].resolve({})
  await Promise.resolve()
  assert.equal(h.calls.length, 3)
  h.calls[2].resolve({ ...record(), messages: ['new answer'] })
  await second
  assert.equal(h.visionBusy.value, false)
  assert.deepEqual(h.state.current.value.messages, ['new answer'])
  assert.deepEqual(h.opened, [true])
})
test('a late record reload after withdrawal cannot overwrite the newer record', async () => {
  const h = harness(),
    task = h.requestVision('photo-one')
  h.calls[0].resolve({})
  await Promise.resolve()
  assert.equal(h.calls.length, 2)
  changes.withdrawal(h)
  h.calls[1].resolve({ ...record(), messages: ['old answer'] })
  await task
  assert.equal(h.state.current.value.recognition.image_results[0].routing.crop_id, null)
  assert.equal(h.state.current.value.messages, undefined)
  assert.deepEqual(h.opened, [])
})
test('active failure shows one error, releases only its own lock and never resends', async () => {
  const h = harness(),
    task = h.requestVision('photo-one')
  h.calls[0].reject(new Error('provider failure'))
  await task
  assert.equal(h.errors.length, 1)
  assert.equal(h.visionBusy.value, false)
  assert.equal(h.state.busy.value, false)
  assert.equal(h.calls.length, 1)
})

test('late reload failure after leaving the page cannot show an error or release a new lock', async () => {
  const h = harness(),
    task = h.requestVision('photo-one')
  h.calls[0].resolve({})
  await Promise.resolve()
  changes.page(h)
  h.state.busy.value = true
  h.calls[1].reject(new Error('old reload failed'))
  await task
  assert.deepEqual(h.errors, [])
  assert.equal(h.state.busy.value, true)
  assert.equal(h.calls.length, 2)
})
