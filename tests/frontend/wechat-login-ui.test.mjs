import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { build } from 'esbuild'
import { parse, compileScript } from '@vue/compiler-sfc'
import { Window } from 'happy-dom'
import { createRequire } from 'node:module'

const compiled = await build({
  stdin: {
    contents:
      "export {default as Login} from './apps/client/src/components/WechatLogin.vue';export {default as Profile} from './apps/client/src/components/ProfileEditor.vue';export {ApiError} from './apps/client/src/lib/transport.ts';export {createApp,h,nextTick} from 'vue'",
    resolveDir: process.cwd(),
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  define: { 'process.env.NODE_ENV': '"test"' },
  plugins: [
    {
      name: 'wechat-ui',
      setup(builder) {
        builder.onLoad({ filter: /[\\/]lib[\\/]auth\.ts$/ }, () => ({
          contents:
            "export const auth=globalThis.__wechatGateway;export const accountAvatarSource=user=>user?.avatar_url?'https://api.example.test'+user.avatar_url:''",
          loader: 'js',
        }))
        builder.onLoad({ filter: /[\\/]lib[\\/]transport\.ts$/ }, () => ({
          contents:
            'export class ApiError extends Error {constructor(message,status,code){super(message);this.status=status;this.code=code}}',
          loader: 'js',
        }))
        builder.onLoad({ filter: /\.vue$/ }, async ({ path: filename }) => {
          if (filename.endsWith('UiDialog.vue'))
            return {
              contents:
                "import {h} from 'vue';export default {props:['title','subtitle'],emits:['close'],setup(props,{slots,emit}){return()=>h('section',[h('h2',props.title),h('button',{'aria-label':'关闭',onClick:()=>emit('close')},'关闭'),slots.default?.(),h('footer',slots.footer?.())])}}",
              loader: 'js',
            }
          const { descriptor } = parse(await readFile(filename, 'utf8'))
          return {
            contents: compileScript(descriptor, {
              id: 'wechat-ui',
              inlineTemplate: true,
              templateOptions: {
                compilerOptions: {
                  isCustomElement: (tag) => ['view', 'text', 'image'].includes(tag),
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
const member = {
  id: 'test-member',
  username: 'test-number',
  role: 'member',
  name: '用户000001',
  avatar_url: null,
}
async function mounted(run, { profile = false, gateway = {} } = {}) {
  const window = new Window(),
    saved = new Map(),
    events = { success: [], maintenance: 0, close: 0 },
    calls = { login: [], cancel: 0, names: [], avatars: [] }
  const service = {
    wechatStatus: async () => ({ ready: true, phone_required: true }),
    wechatLogin: async (...args) => {
      calls.login.push(args)
      return member
    },
    cancelPendingLogin: () => calls.cancel++,
    updateProfile: async (name) => {
      calls.names.push(name)
      return { ...member, name }
    },
    uploadAvatar: async (file) => {
      calls.avatars.push(file)
      return member
    },
    ...gateway,
  }
  for (const key of [
    'window',
    'document',
    'Element',
    'HTMLElement',
    'Node',
    'SVGElement',
    '__wechatGateway',
  ]) {
    saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key))
    Object.defineProperty(globalThis, key, {
      value: key === 'window' ? window : key === '__wechatGateway' ? service : window[key],
      configurable: true,
    })
  }
  const module = { exports: {} }
  new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
    module,
    module.exports,
    createRequire(import.meta.url),
  )
  const api = module.exports,
    host = document.createElement('div')
  document.body.append(host)
  const app = api.createApp({
    render: () =>
      api.h(profile ? api.Profile : api.Login, {
        ...(profile ? { user: member } : {}),
        onSuccess: (value) => events.success.push(value),
        onMaintenance: () => events.maintenance++,
        onClose: () => events.close++,
      }),
  })
  let unmounted = false
  const settle = async () => {
    for (let n = 0; n < 6; n++) await api.nextTick()
  }
  try {
    app.mount(host)
    await settle()
    await run({
      ...api,
      window,
      host,
      events,
      calls,
      service,
      settle,
      unmount: () => {
        app.unmount()
        unmounted = true
      },
    })
  } finally {
    if (!unmounted) app.unmount()
    await window.happyDOM.close()
    for (const [key, value] of saved)
      value ? Object.defineProperty(globalThis, key, value) : delete globalThis[key]
  }
}
const button = (host, text) =>
  [...host.querySelectorAll('button')].find(
    (node) => node.textContent.replace(/\s+/g, ' ').trim() === text,
  )
test('unavailable WeChat service offers maintenance login without collecting phone or starting login', () =>
  mounted(
    async ({ host, calls, events, settle }) => {
      assert.match(host.textContent, /微信登录暂未开放/)
      assert.equal(host.querySelector('[open-type="getPhoneNumber"]'), null)
      assert.equal(button(host, '微信登录'), undefined)
      button(host, '维护人员账号登录').click()
      await settle()
      assert.equal(events.maintenance, 1)
      assert.deepEqual(calls.login, [])
    },
    { gateway: { wechatStatus: async () => ({ ready: false, phone_required: true }) } },
  ))
test('phone authorization appears only after a new-account response and denial keeps the guest', () =>
  mounted(async ({ host, window, calls, events, service, ApiError, settle }) => {
    service.wechatLogin = async (...args) => {
      calls.login.push(args)
      if (calls.login.length === 1)
        throw new ApiError('请授权手机号后继续登录', 409, 'phone_required')
      return member
    }
    assert.equal(host.querySelector('[open-type="getPhoneNumber"]'), null)
    button(host, '微信登录').click()
    await settle()
    const phone = host.querySelector('[open-type="getPhoneNumber"]')
    assert.ok(phone)
    phone.dispatchEvent(
      new window.CustomEvent('getphonenumber', {
        detail: { errMsg: 'getPhoneNumber:fail user deny' },
      }),
    )
    await settle()
    assert.equal(calls.login.length, 1)
    assert.equal(events.success.length, 0)
    assert.match(host.textContent, /仍可作为访客/)
    phone.dispatchEvent(
      new window.CustomEvent('getphonenumber', { detail: { code: 'test-phone-grant' } }),
    )
    await settle()
    assert.equal(calls.login.length, 2)
    assert.equal(calls.login[1][2], 'test-phone-grant')
    assert.equal(events.success[0].id, member.id)
  }))
test('bound user login does not ask for avatar or nickname and a cancelled pending view emits no success', () =>
  mounted(async ({ host, calls, events, service, settle, unmount }) => {
    let release
    service.wechatLogin = () =>
      new Promise((resolve) => {
        release = resolve
      })
    button(host, '微信登录').click()
    await settle()
    assert.equal(host.querySelector('[open-type="chooseAvatar"]'), null)
    assert.equal(host.querySelector('input[type="nickname"]'), null)
    unmount()
    assert.equal(calls.cancel, 1)
    release(member)
    await settle()
    assert.equal(events.success.length, 0)
  }))
test('profile defaults and cancelled avatar selection never issue a profile request', () =>
  mounted(
    async ({ host, window, calls, settle }) => {
      assert.equal(host.querySelector('input[type="nickname"]').value, '用户000001')
      assert.deepEqual(calls.names, [])
      assert.deepEqual(calls.avatars, [])
      const choose = host.querySelector('[open-type="chooseAvatar"]')
      choose.dispatchEvent(new window.CustomEvent('chooseavatar', { detail: {} }))
      await settle()
      assert.deepEqual(calls.avatars, [])
      choose.dispatchEvent(
        new window.CustomEvent('chooseavatar', { detail: { avatarUrl: 'test-local-choice' } }),
      )
      await settle()
      assert.ok(button(host, '保存头像'))
      assert.deepEqual(calls.avatars, [])
      button(host, '取消选择').click()
      await settle()
      assert.equal(button(host, '保存头像'), undefined)
      assert.deepEqual(calls.avatars, [])
    },
    { profile: true },
  ))
test('optional nickname and avatar are uploaded only after their explicit save action', () =>
  mounted(
    async ({ host, window, calls, settle }) => {
      const input = host.querySelector('input[type="nickname"]')
      input.value = ''
      input.dispatchEvent(new window.Event('input', { bubbles: true }))
      await settle()
      assert.equal(button(host, '保存昵称').disabled, true)
      input.value = '田间观察员'
      input.dispatchEvent(new window.Event('input', { bubbles: true }))
      await settle()
      button(host, '保存昵称').click()
      await settle()
      assert.deepEqual(calls.names, ['田间观察员'])
      host
        .querySelector('[open-type="chooseAvatar"]')
        .dispatchEvent(
          new window.CustomEvent('chooseavatar', { detail: { avatarUrl: 'test-local-choice' } }),
        )
      await settle()
      button(host, '保存头像').click()
      await settle()
      assert.deepEqual(calls.avatars, ['test-local-choice'])
    },
    { profile: true },
  ))
