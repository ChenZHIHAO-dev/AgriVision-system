import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { createRequire } from 'node:module'

const bundle = await build({
  stdin: {
    contents:
      "export * from './apps/client/src/lib/auth.ts';export * from './apps/client/src/lib/transport.ts'",
    resolveDir: process.cwd(),
    loader: 'ts',
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: {
    'import.meta.env': JSON.stringify({
      VITE_DATA_MODE: 'live',
      VITE_API_BASE_URL: 'https://api.example.test',
    }),
    'process.env.NODE_ENV': '"test"',
  },
})
function fresh({ bound = false, status = 200 } = {}) {
  const storage = new Map(),
    temporary = new Map(),
    requests = [],
    uploads = [],
    pending = []
  const state = {
    bound,
    status,
    hold: '',
    fileSize: 1024,
    codeCount: 0,
    user: {
      id: 'test-wechat-user',
      username: 'test-member',
      role: 'member',
      name: '用户000001',
      phone_masked: '***',
      avatar_url: null,
    },
  }
  const reply = (options, statusCode, data) =>
    options.success({ statusCode, data: structuredClone(data) })
  const response = () => ({
    user: state.user,
    access_token: 'test-account-session',
    expires_at: Date.now() / 1000 + 3600,
  })
  const uni = {
    getStorageSync: (key) => structuredClone(storage.get(key)),
    setStorageSync: (key, value) => storage.set(key, structuredClone(value)),
    removeStorageSync: (key) => storage.delete(key),
    login(options) {
      state.codeCount++
      options.success({ code: 'test-login-code-' + state.codeCount })
    },
    request(options) {
      const path = new URL(options.url).pathname
      requests.push({ path, method: options.method, data: options.data, headers: options.header })
      if (state.hold === options.method + ' ' + path) {
        pending.push(options)
        return
      }
      if (path === '/api/auth/wechat/status')
        return reply(
          options,
          state.status,
          state.status === 200 ? { ready: true, phone_required: true } : { detail: 'not found' },
        )
      if (path === '/api/auth/wechat') {
        if (!state.bound && !options.data.phone_code)
          return reply(options, 409, {
            detail: { code: 'phone_required', message: '请授权手机号后继续登录' },
          })
        state.bound = true
        return reply(options, 200, response())
      }
      if (path === '/api/auth/logout') return reply(options, 204, null)
      if (path === '/api/auth/me') {
        if (options.method === 'POST') state.user = { ...state.user, name: options.data.name }
        return reply(options, 200, { user: state.user })
      }
      throw Error('Unexpected test endpoint ' + path)
    },
    getFileInfo: (options) => options.success({ size: state.fileSize }),
    uploadFile(options) {
      uploads.push(options)
      state.user = {
        ...state.user,
        avatar_url: '/api/auth/me/avatar?access_token=test.signed.avatar',
      }
      options.success({ statusCode: 200, data: JSON.stringify({ user: state.user }) })
    },
  }
  const module = { exports: {} }
  new Function(
    'module',
    'exports',
    'require',
    'uni',
    'sessionStorage',
    'window',
    bundle.outputFiles[0].text,
  )(
    module,
    module.exports,
    createRequire(import.meta.url),
    uni,
    {
      getItem: (key) => temporary.get(key),
      setItem: (key, value) => temporary.set(key, value),
      removeItem: (key) => temporary.delete(key),
    },
    undefined,
  )
  return { ...module.exports, state, storage, requests, uploads, pending, reply, response }
}
test('new WeChat login requires phone and obtains a fresh login code after phone authorization', async () => {
  const app = fresh()
  await assert.rejects(
    app.auth.wechatLogin(false),
    (error) =>
      error.status === 409 && error.code === 'phone_required' && /授权手机号/.test(error.message),
  )
  assert.equal(app.user.value, null)
  assert.equal(app.storedSession(), null)
  await app.auth.wechatLogin(false, undefined, 'test-phone-code')
  const calls = app.requests.filter((x) => x.path === '/api/auth/wechat')
  assert.deepEqual(
    calls.map((x) => x.data.code),
    ['test-login-code-1', 'test-login-code-2'],
  )
  assert.equal(calls[0].data.phone_code, undefined)
  assert.equal(calls[1].data.phone_code, 'test-phone-code')
  assert.equal(app.user.value.id, 'test-wechat-user')
  assert.equal(app.user.value.name, '用户000001')
  assert.equal(
    app.requests.some((x) => x.path.includes('avatar')),
    false,
  )
})
test('a bound WeChat account returns without requesting phone again and status 404 stays unavailable', async () => {
  const app = fresh({ bound: true })
  await app.auth.wechatLogin(true)
  assert.equal(app.user.value.role, 'member')
  assert.equal(app.requests.at(-1).data.phone_code, undefined)
  const missing = fresh({ status: 404 })
  assert.deepEqual(await missing.auth.wechatStatus(), { ready: false, phone_required: true })
  assert.equal(missing.state.codeCount, 0)
})
test('cancelling pending WeChat authentication cannot create a late local session', async () => {
  const app = fresh({ bound: true })
  app.state.hold = 'POST /api/auth/wechat'
  const login = app.auth.wechatLogin(false)
  await Promise.resolve()
  app.auth.cancelPendingLogin()
  app.reply(app.pending.shift(), 200, app.response())
  await assert.rejects(login, /取消/)
  assert.equal(app.user.value, null)
  assert.equal(app.storedSession(), null)
})
test('profile updates retain session identity, expiry and persistence choice', async () => {
  for (const remember of [false, true]) {
    const app = fresh({ bound: true })
    await app.auth.wechatLogin(remember)
    const before = app.storedSession()
    await app.auth.updateProfile('  田间观察员🌱  ')
    const after = app.storedSession()
    assert.equal(app.user.value.name, '田间观察员🌱')
    assert.equal(after.accessToken, before.accessToken)
    assert.equal(after.expires, before.expires)
    assert.equal(app.storage.has('agrivision.session.v2'), remember)
    assert.equal(app.requests.at(-1).method, 'POST')
  }
})
test('blank or invalid optional nickname never replaces the numbered default', async () => {
  const app = fresh({ bound: true })
  await app.auth.wechatLogin(false)
  const count = app.requests.length
  for (const name of ['', '  ', 'a\nb', '🌱'.repeat(33)])
    await assert.rejects(app.auth.updateProfile(name), /昵称/)
  assert.equal(app.requests.length, count)
  assert.equal(app.user.value.name, '用户000001')
})
test('late profile response after logout cannot restore the old account', async () => {
  const app = fresh({ bound: true })
  await app.auth.wechatLogin(false)
  app.state.hold = 'POST /api/auth/me'
  const update = app.auth.updateProfile('旧账户昵称')
  await app.auth.logout()
  app.reply(app.pending.shift(), 200, { user: { ...app.state.user, name: '旧账户昵称' } })
  await assert.rejects(update, /账户状态/)
  assert.equal(app.user.value, null)
  assert.equal(app.storedSession(), null)
})
test('an old restore failure cannot expire a newer login', async () => {
  const app = fresh({ bound: true })
  await app.auth.wechatLogin(false)
  app.state.hold = 'GET /api/auth/me'
  const restore = app.auth.restore()
  await app.auth.logout()
  await app.auth.wechatLogin(false)
  app.reply(app.pending.shift(), 401, { detail: 'old session expired' })
  await restore
  assert.equal(app.user.value.id, 'test-wechat-user')
  assert.ok(app.accessToken())
})
test('avatar upload uses account headers, checks size and only accepts the fixed signed image endpoint', async () => {
  const app = fresh({ bound: true })
  await app.auth.wechatLogin(false)
  app.state.fileSize = 2 * 1024 * 1024 + 1
  await assert.rejects(app.auth.uploadAvatar('test-local-avatar'), /2 MiB/)
  assert.equal(app.uploads.length, 0)
  app.state.fileSize = 1024
  await app.auth.uploadAvatar('test-local-avatar')
  assert.equal(app.uploads[0].url, 'https://api.example.test/api/auth/me/avatar')
  assert.equal(app.uploads[0].name, 'file')
  assert.equal(app.uploads[0].header.Authorization, 'Bearer ' + app.accessToken())
  assert.equal(
    app.accountAvatarSource(app.user.value),
    'https://api.example.test/api/auth/me/avatar?access_token=test.signed.avatar',
  )
  for (const avatar_url of [
    'https://remote.example/avatar.jpg',
    '//remote.example/a',
    '/api/cases/private',
    '/api/auth/me/avatar?access_token=ok&redirect=bad',
  ])
    assert.equal(app.accountAvatarSource({ ...app.user.value, avatar_url }), '')
})
