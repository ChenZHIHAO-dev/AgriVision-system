<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import UiDialog from './UiDialog.vue'
import { auth, type AuthSuccess } from '../lib/auth'
import { ApiError } from '../lib/transport'
const props = withDefaults(defineProps<{ reason?: string; continueCaseId?: string }>(), {
  reason: '',
  continueCaseId: '',
})
const emit = defineEmits<{ close: []; success: [result: AuthSuccess]; maintenance: [] }>()
const checking = ref(true),
  ready = ref(false),
  busy = ref(false),
  phoneRequired = ref(false),
  remember = ref(false),
  error = ref('')
let alive = true
async function checkStatus() {
  checking.value = true
  error.value = ''
  try {
    ready.value = (await auth.wechatStatus?.())?.ready === true
  } catch {
    ready.value = false
    error.value = '暂时无法确认微信登录状态，请稍后重试。'
  } finally {
    checking.value = false
  }
}
async function login(phoneCode?: string) {
  if (busy.value || !ready.value || !auth.wechatLogin) return
  busy.value = true
  error.value = ''
  try {
    const result = await auth.wechatLogin(
      remember.value,
      props.continueCaseId || undefined,
      phoneCode,
    )
    if (alive) emit('success', result)
  } catch (value) {
    if (!alive) return
    if (value instanceof ApiError && value.status === 409 && value.code === 'phone_required')
      phoneRequired.value = true
    else error.value = value instanceof Error ? value.message : '微信登录未完成，请重试。'
  } finally {
    busy.value = false
  }
}
function phoneNumber(event: { detail?: { code?: string; errMsg?: string } }) {
  if (busy.value) return
  const code = event.detail?.code
  if (!code) {
    error.value = '未授权手机号，您仍可作为访客浏览资料。'
    return
  }
  // 上一次wx.login code已消耗；gateway每次调用都会重新uni.login。
  void login(code)
}
function close() {
  if (!busy.value) emit('close')
}
onMounted(checkStatus)
onUnmounted(() => {
  alive = false
  if (busy.value) auth.cancelPendingLogin?.()
})
</script>
<template>
  <UiDialog title="微信登录" :subtitle="reason || '登录后保存识别、对话和历史记录'" @close="close">
    <text v-if="checking" class="wechat-login-note" role="status">正在检查微信登录服务…</text>
    <view v-else-if="!ready" class="inline-alert" role="status"
      >微信登录暂未开放，请联系维护人员。您仍可先浏览资料。</view
    >
    <template v-else>
      <text class="wechat-login-note"
        >首次登录需授权手机号，用于建立您的账户。头像与昵称可稍后在「我的」中选填。</text
      >
      <text v-if="phoneRequired" class="wechat-login-note"
        >请点击下方按钮授权手机号；拒绝授权不会建立账户。</text
      >
      <button
        class="check-button wechat-remember"
        :disabled="busy"
        :aria-pressed="remember"
        @click="remember = !remember"
      >
        <text class="check-box" :class="{ checked: remember }">{{ remember ? '✓' : '' }}</text
        ><text>保持登录</text>
      </button>
    </template>
    <view v-if="error" class="inline-alert danger-alert" role="alert">{{ error }}</view>
    <template #footer>
      <button
        v-if="ready && phoneRequired"
        class="button primary full-width"
        open-type="getPhoneNumber"
        :disabled="busy"
        @getphonenumber="phoneNumber"
      >
        {{ busy ? '正在登录…' : '授权手机号并登录' }}
      </button>
      <button v-else-if="ready" class="button primary full-width" :disabled="busy" @click="login()">
        {{ busy ? '正在登录…' : '微信登录' }}
      </button>
      <button v-else-if="!checking" class="button secondary full-width" @click="checkStatus">
        重新检查
      </button>
      <button class="text-button guest-link" :disabled="busy" @click="close">
        暂不登录，继续浏览
      </button>
      <button class="text-button guest-link" :disabled="busy" @click="emit('maintenance')">
        维护人员账号登录
      </button>
    </template>
  </UiDialog>
</template>
<style scoped>
.wechat-login-note {
  display: block;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.8;
  margin-bottom: 14px;
}
.wechat-remember {
  margin-top: 10px;
  min-height: 44px;
}
.guest-link {
  margin-top: 8px;
}
</style>
