import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { createRequire } from 'node:module'

const bundle = await build({
  entryPoints: ['apps/client/src/lib/transport.ts'],
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'import.meta.env': JSON.stringify({ VITE_DATA_MODE: 'live', VITE_API_BASE_URL: 'https://gateway.test' }) },
})

function transport(fail = false) {
  const requests = []
  const uni = {
    getStorageSync: () => null,
    setStorageSync() {},
    request(options) {
      requests.push(options)
      options.success({ statusCode: fail ? 503 : 200, data: fail
        ? { detail: { code: 'inference_unavailable', message: '本次未提交，请重试' } }
        : { status: 'saved' } })
    },
  }
  const module = { exports: {} }
  new Function('require', 'module', 'exports', 'uni', bundle.outputFiles[0].text)(
    createRequire(import.meta.url), module, module.exports, uni,
  )
  return { api: module.exports, requests }
}

test('each explicit POST has an independent intent key; GET has none and credentials stay in headers', async () => {
  const { api, requests } = transport()
  for (let index = 0; index < 2; index++)
    await api.serverRequest('/api/cases/example/retry', 'POST', {}, { token: 'synthetic-session' })
  await api.serverRequest('/api/meta', 'GET')
  const keys = requests.slice(0, 2).map((request) => request.header['Idempotency-Key'])
  assert.notEqual(keys[0], keys[1])
  assert.ok(keys.every((key) => /^[A-Za-z0-9_-]{16,80}$/.test(key)))
  assert.equal(requests[2].header['Idempotency-Key'], undefined)
  assert.equal(requests[0].header.Authorization, 'Bearer synthetic-session')
  assert.ok(requests.every((request) => !request.url.includes('synthetic-session')))
})

test('structured inference outage is surfaced once without automatic replay or provider fallback', async () => {
  const { api, requests } = transport(true)
  await assert.rejects(api.serverRequest('/api/cases/example/retry', 'POST', {}),
    (error) => error.code === 'inference_unavailable' && error.message === '本次未提交，请重试')
  assert.equal(requests.length, 1)
  assert.equal(new URL(requests[0].url).host, 'gateway.test')
})
