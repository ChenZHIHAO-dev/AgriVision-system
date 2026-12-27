import { ref } from 'vue'
import {
  clearSession,
  saveSession,
  storedSession,
  accessToken,
  dataMode,
  serverRequest,
  updateSessionUser,
  apiBase,
  sessionHeaders,
  ApiError,
  errorText,
} from './transport'
import { beginPreviewAccount, endPreviewAccount, currentPreviewUser } from './preview'
export interface User {
  id: string
  username: string
  name: string
  role: 'member' | 'admin' | 'tester'
  preview?: boolean
  phone_masked?: string | null
  avatar_url?: string | null
}
interface AuthResponse {
  user: User
  access_token: string
  expires_at: number
  continued_case_id?: string
}
export interface AuthSuccess extends User {
  continuedCaseId?: string
}
export interface AuthGateway {
  wechatStatus?(): Promise<{ ready: boolean; phone_required: true }>
  wechatLogin?(remember: boolean, continueCaseId?: string, phoneCode?: string): Promise<AuthSuccess>
  cancelPendingLogin?(): void
  updateProfile?(name: string): Promise<User>
  uploadAvatar?(filePath: string): Promise<User>
  login(
    username: string,
    password: string,
    remember: boolean,
    continueCaseId?: string,
  ): Promise<AuthSuccess>
  register(
    name: string,
    username: string,
    password: string,
    continueCaseId?: string,
  ): Promise<AuthSuccess>
  previewLogin(continueCaseId?: string): Promise<AuthSuccess>
  logout(): Promise<void>
  restore(): Promise<void>
  expire(): void
}
const previous = storedSession()
let revision = 0
export const user = ref<User | null>(previous?.accessToken ? (previous.user as User) : null)
function clear() {
  revision++
  clearSession()
  user.value = null
}
function save(result: AuthResponse, remember: boolean) {
  revision++
  endPreviewAccount()
  saveSession(
    {
      user: result.user,
      expires: result.expires_at * 1000,
      accessToken: result.access_token,
    },
    remember,
  )
  user.value = result.user
}
function requireService() {
  if (dataMode() !== 'live')
    throw new Error('当前为离线预览，请使用演示账号体验；真实账户需连接服务器')
}
function finish(result: AuthResponse, remember: boolean, selected?: string): AuthSuccess {
  if (selected && result.continued_case_id !== selected)
    throw new Error('本次识别未能接续，请重试登录或重新上传照片')
  save(result, remember)
  return { ...result.user, continuedCaseId: result.continued_case_id }
}
export function accountAvatarSource(account: User | null) {
  const path = account?.avatar_url
  // 仅接受服务端返回的固定头像端点；不把任意头像URL交给客户端请求。
  return typeof path === 'string' &&
    /^\/api\/auth\/me\/avatar\?access_token=[A-Za-z0-9._~%=-]+$/.test(path)
    ? apiBase().replace(/\/$/, '') + path
    : ''
}
function requireCurrentLogin(started: number) {
  if (started !== revision) throw new Error('登录操作已取消，请重新登录')
}
function applyProfile(account: User, token: string, id: string, started: number) {
  if (
    started !== revision ||
    user.value?.id !== id ||
    account.id !== id ||
    !updateSessionUser(account, token)
  )
    throw new Error('账户状态已变化，请重新打开个人资料')
  user.value = account
  return account
}
export const auth: AuthGateway = {
  expire: clear,
  cancelPendingLogin() {
    revision++
  },
  async wechatStatus() {
    requireService()
    try {
      return await serverRequest<{ ready: boolean; phone_required: true }>(
        '/api/auth/wechat/status',
        'GET',
        undefined,
        { token: '' },
      )
    } catch (error) {
      if (error instanceof ApiError && error.status === 404)
        return { ready: false, phone_required: true }
      throw error
    }
  },
  async wechatLogin(remember, continueCaseId, phoneCode) {
    requireService()
    const started = ++revision
    const code = await new Promise<string>((resolve, reject) =>
      uni.login({
        provider: 'weixin',
        success: (result) =>
          typeof result.code === 'string' && result.code
            ? resolve(result.code)
            : reject(new Error('微信登录未完成，请重试')),
        fail: () => reject(new Error('未能取得微信登录凭证，请重试')),
      }),
    )
    requireCurrentLogin(started)
    const result = await serverRequest<AuthResponse>(
      '/api/auth/wechat',
      'POST',
      {
        code,
        remember,
        ...(phoneCode ? { phone_code: phoneCode } : {}),
        ...(continueCaseId ? { continue_case_id: continueCaseId } : {}),
      },
      { token: '' },
    )
    requireCurrentLogin(started)
    return finish(result, remember, continueCaseId)
  },
  async updateProfile(rawName) {
    requireService()
    const name = rawName.trim()
    if (!name || Array.from(name).length > 32 || /[\u0000-\u001f\u007f]/.test(name))
      throw new Error('昵称应为1–32个字符，不能包含换行或控制字符')
    const token = accessToken(),
      id = user.value?.id,
      started = revision
    if (!token || !id) throw new Error('请先登录')
    // 微信原生request不支持PATCH，使用服务端同语义的POST更新入口。
    const result = await serverRequest<{ user: User }>('/api/auth/me', 'POST', { name }, { token })
    return applyProfile(result.user, token, id, started)
  },
  async uploadAvatar(filePath) {
    requireService()
    const token = accessToken(),
      id = user.value?.id,
      started = revision
    if (!token || !id) throw new Error('请先登录')
    if (!filePath) throw new Error('请先选择头像')
    await new Promise<void>((resolve, reject) =>
      uni.getFileInfo({
        filePath,
        success: (result) =>
          result.size <= 2 * 1024 * 1024
            ? resolve()
            : reject(new Error('头像不能超过2 MiB，请选择较小的图片')),
        fail: () => reject(new Error('无法读取所选头像，请重新选择')),
      }),
    )
    if (started !== revision || token !== accessToken())
      throw new Error('账户状态已变化，请重新打开个人资料')
    const result = await new Promise<{ user: User }>((resolve, reject) =>
      uni.uploadFile({
        url: apiBase() + '/api/auth/me/avatar',
        filePath,
        name: 'file',
        header: sessionHeaders(token),
        success: ({ statusCode, data }) => {
          let payload: unknown
          try {
            payload = JSON.parse(data)
          } catch {
            reject(new Error('头像服务返回了无法识别的响应'))
            return
          }
          if (statusCode >= 200 && statusCode < 300) resolve(payload as { user: User })
          else
            reject(
              new ApiError(errorText(payload, '头像保存失败，请使用2MiB以内的图片'), statusCode),
            )
        },
        fail: () => reject(new Error('头像上传失败，请稍后重试')),
      }),
    )
    return applyProfile(result.user, token, id, started)
  },
  async login(raw, password, remember, continueCaseId) {
    const username = raw.trim().toLowerCase()
    if (!username || !password) throw new Error('请填写账号和密码')
    requireService()
    const started = ++revision
    const result = await serverRequest<AuthResponse>(
      '/api/auth/login',
      'POST',
      {
        username,
        password,
        remember,
        ...(continueCaseId ? { continue_case_id: continueCaseId } : {}),
      },
      { token: '' },
    )
    requireCurrentLogin(started)
    return finish(result, remember, continueCaseId)
  },
  async register() {
    throw new Error('当前仅开放管理员登录，暂不开放注册')
  },
  async previewLogin(continueCaseId) {
    if (dataMode() !== 'preview') throw new Error('演示账号仅用于离线预览')
    const result = beginPreviewAccount(continueCaseId)
    clear()
    user.value = result.user
    return { ...result.user, continuedCaseId: result.continued_case_id }
  },
  async logout() {
    const token = accessToken()
    clear()
    endPreviewAccount()
    if (dataMode() === 'live' && token)
      try {
        await serverRequest('/api/auth/logout', 'POST', undefined, { token })
      } catch {}
  },
  async restore() {
    if (dataMode() !== 'live') {
      clear()
      user.value = currentPreviewUser()
      return
    }
    endPreviewAccount()
    if (!accessToken()) {
      clear()
      return
    }
    const started = revision,
      token = accessToken()
    try {
      const result = await serverRequest<{ user: User }>('/api/auth/me', 'GET')
      if (started !== revision || token !== accessToken()) return
      user.value = result.user
    } catch {
      if (started === revision && token === accessToken()) clear()
    }
  },
}
