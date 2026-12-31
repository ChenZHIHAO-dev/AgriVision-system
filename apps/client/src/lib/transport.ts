import { resolveConnection } from './bootstrap'
export type DataMode = 'preview' | 'live'
const SESSION = 'agrivision.session.v2'
type StoredSession = { user: unknown; expires: number; accessToken: string }
let inMemorySession: StoredSession | null = null
let href = ''
// #ifdef H5
href = typeof window !== 'undefined' ? window.location?.href || '' : ''
// #endif
const initial = resolveConnection({
  href,
  // #ifndef MP-WEIXIN
  savedMode: uni.getStorageSync('agrivision.connection.mode.v2'),
  savedBase: uni.getStorageSync('agrivision.connection.api.v2'),
  // #endif
  environmentMode: import.meta.env.VITE_DATA_MODE,
  environmentBase: import.meta.env.VITE_API_BASE_URL,
})
// #ifndef MP-WEIXIN
if (initial.explicit) {
  uni.setStorageSync('agrivision.connection.mode.v2', initial.mode)
  uni.setStorageSync('agrivision.connection.api.v2', initial.base)
}
// #endif
// #ifdef MP-WEIXIN
if (import.meta.env.VITE_WECHAT_PACKAGE && initial.mode === 'live') {
  const sessionOriginKey = 'agrivision.session.origin.v1'
  if (uni.getStorageSync(sessionOriginKey) !== initial.base) {
    uni.removeStorageSync(SESSION)
    uni.setStorageSync(sessionOriginKey, initial.base)
  }
}
// #endif
const temporaryClient =
  'av_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 16)
export function clientId() {
  return temporaryClient
}
export function dataMode(): DataMode {
  // #ifndef MP-WEIXIN
  const saved = uni.getStorageSync('agrivision.connection.mode.v2')
  if (saved === 'preview' || saved === 'live') return saved
  // #endif
  return initial.mode
}
export function setDataMode(mode: DataMode) {
  // #ifdef MP-WEIXIN
  if (mode !== initial.mode) throw new Error('小程序的连接模式由打包配置指定')
  // #endif
  // #ifndef MP-WEIXIN
  uni.setStorageSync('agrivision.connection.mode.v2', mode)
  // #endif
}
export function apiBase() {
  // #ifndef MP-WEIXIN
  const saved = uni.getStorageSync('agrivision.connection.api.v2')
  if (typeof saved === 'string' && saved) return saved.replace(/\/$/, '')
  // #endif
  return initial.base.replace(/\/$/, '')
}
export function setApiBase(url: string) {
  // #ifdef MP-WEIXIN
  if (url.replace(/\/$/, '') !== apiBase()) throw new Error('小程序的服务器地址由打包配置指定')
  // #endif
  // #ifndef MP-WEIXIN
  if (!/^https?:\/\/[^\s/?#]+(?::\d+)?(?:\/[^?#]*)?$/.test(url))
    throw new Error('请输入有效的 http 或 https 服务地址')
  uni.setStorageSync('agrivision.connection.api.v2', url.replace(/\/$/, ''))
  // #endif
}
export function clearSession() {
  inMemorySession = null
  uni.removeStorageSync(SESSION)
  // #ifdef H5
  sessionStorage.removeItem(SESSION)
  // #endif
}
export function saveSession(session: StoredSession, remember: boolean) {
  clearSession()
  if (remember) {
    uni.setStorageSync(SESSION, session)
    return
  }
  // #ifdef H5
  sessionStorage.setItem(SESSION, JSON.stringify(session))
  // #endif
  // #ifndef H5
  inMemorySession = session
  // #endif
}
export function storedSession(): StoredSession | null {
  try {
    let value = inMemorySession || uni.getStorageSync(SESSION)
    // #ifdef H5
    value = value || JSON.parse(sessionStorage.getItem(SESSION) || 'null')
    // #endif
    return value && value.expires > Date.now() && typeof value.accessToken === 'string'
      ? value
      : null
  } catch {
    return null
  }
}
export function accessToken() {
  return storedSession()?.accessToken || ''
}
/** 更新资料时保留原会话的期限与“保持登录”选择；晚到响应不能写入另一个账户。 */
export function updateSessionUser(user: unknown, expectedToken: string) {
  const current = storedSession()
  if (!current || current.accessToken !== expectedToken) return false
  const updated = { ...current, user }
  if (inMemorySession?.accessToken === expectedToken) inMemorySession = updated
  if (uni.getStorageSync(SESSION)?.accessToken === expectedToken)
    uni.setStorageSync(SESSION, updated)
  // #ifdef H5
  try {
    if (JSON.parse(sessionStorage.getItem(SESSION) || 'null')?.accessToken === expectedToken)
      sessionStorage.setItem(SESSION, JSON.stringify(updated))
  } catch {}
  // #endif
  return true
}
export function sessionHeaders(token = accessToken()): Record<string, string> {
  return { 'X-Client-ID': clientId(), ...(token ? { Authorization: 'Bearer ' + token } : {}) }
}
// One user intent, one key; the transport never automatically replays a POST.
export function inferenceHeaders(token = accessToken()): Record<string, string> {
  return { ...sessionHeaders(token), 'Idempotency-Key':
    'inference_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 16) }
}
export function errorText(data: unknown, fallback: string) {
  if (typeof data !== 'object' || !data || !('detail' in data)) return fallback
  const detail = data.detail
  if (typeof detail === 'string') return detail
  return typeof detail === 'object' &&
    detail &&
    'message' in detail &&
    typeof detail.message === 'string'
    ? detail.message
    : fallback
}
function errorCode(data: unknown) {
  if (typeof data !== 'object' || !data || !('detail' in data)) return undefined
  const detail = data.detail
  return typeof detail === 'object' && detail && 'code' in detail && typeof detail.code === 'string'
    ? detail.code
    : undefined
}
export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly code?: string,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}
export function serverRequest<T>(
  path: string,
  method: 'GET' | 'POST' | 'DELETE',
  data?: unknown,
  {
    token = accessToken(),
    timeout = 20000,
    fallback = '服务暂不可用，请稍后重试',
    networkError = '暂时无法连接账户服务，请稍后重试',
  }: { token?: string; timeout?: number; fallback?: string; networkError?: string } = {},
): Promise<T> {
  return new Promise((resolve, reject) =>
    uni.request({
      url: apiBase() + path,
      method,
      data: data as Record<string, unknown>,
      header: { ...(method === 'POST' ? inferenceHeaders(token) : sessionHeaders(token)), 'Content-Type': 'application/json' },
      timeout,
      success: ({ statusCode, data }) =>
        statusCode >= 200 && statusCode < 300
          ? resolve(data as T)
          : reject(new ApiError(errorText(data, fallback), statusCode, errorCode(data))),
      fail: () => reject(new Error(networkError)),
    }),
  )
}
