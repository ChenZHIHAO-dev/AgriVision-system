<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import UiDialog from './UiDialog.vue'
import { auth, accountAvatarSource, type User } from '../lib/auth'
const props = defineProps<{ user: User }>()
const emit = defineEmits<{ close: [] }>()
const name = ref(props.user.name),
  pendingAvatar = ref(''),
  busy = ref(false),
  error = ref(''),
  notice = ref('')
const avatar = computed(() => pendingAvatar.value || accountAvatarSource(props.user))
const avatarFailed = ref(false)
watch(avatar, () => {
  avatarFailed.value = false
})
const changedName = computed(() => name.value.trim() && name.value.trim() !== props.user.name)
const initial = computed(() => Array.from(props.user.name)[0] || '我')
function chooseAvatar(event: { detail?: { avatarUrl?: string } }) {
  if (busy.value) return
  if (event.detail?.avatarUrl) {
    pendingAvatar.value = event.detail.avatarUrl
    error.value = ''
    notice.value = '已选择头像，点击保存后更新。'
  }
}
function cancelAvatar() {
  pendingAvatar.value = ''
  notice.value = ''
}
async function saveName() {
  if (busy.value || !changedName.value || !auth.updateProfile) return
  busy.value = true
  error.value = ''
  notice.value = ''
  try {
    await auth.updateProfile(name.value)
    notice.value = '昵称已更新。'
  } catch (value) {
    error.value = value instanceof Error ? value.message : '昵称保存失败，请重试。'
  } finally {
    busy.value = false
  }
}
async function saveAvatar() {
  if (busy.value || !pendingAvatar.value || !auth.uploadAvatar) return
  busy.value = true
  error.value = ''
  notice.value = ''
  try {
    await auth.uploadAvatar(pendingAvatar.value)
    pendingAvatar.value = ''
    notice.value = '头像已更新。'
  } catch (value) {
    error.value = value instanceof Error ? value.message : '头像保存失败，请重试。'
  } finally {
    busy.value = false
  }
}
function close() {
  if (!busy.value) emit('close')
}
</script>
<template>
  <UiDialog title="个人资料" subtitle="头像与昵称均为选填，不修改也可继续使用。" @close="close">
    <view class="profile-editor-avatar-row">
      <button
        class="profile-editor-avatar"
        open-type="chooseAvatar"
        :disabled="busy"
        aria-label="选择头像"
        @chooseavatar="chooseAvatar"
      >
        <image
          v-if="avatar && !avatarFailed"
          :src="avatar"
          mode="aspectFill"
          @error="avatarFailed = true"
        /><text v-else>{{ initial }}</text>
      </button>
      <view
        ><text class="field-label">头像（选填）</text
        ><text class="muted">点击选择，图片不超过2 MiB。</text></view
      >
    </view>
    <view v-if="pendingAvatar" class="profile-editor-actions">
      <button class="button secondary" :disabled="busy" @click="saveAvatar">保存头像</button>
      <button class="text-button" :disabled="busy" @click="cancelAvatar">取消选择</button>
    </view>
    <view class="form-field">
      <text class="field-label">昵称（选填）</text>
      <input
        v-model="name"
        type="nickname"
        aria-label="昵称"
        placeholder="填写昵称，或保留编号名称"
        :maxlength="64"
        :adjust-position="false"
        :disabled="busy"
      />
      <text class="profile-editor-help">最多32个字符；留空不会替换当前名称。</text>
    </view>
    <view v-if="error" class="inline-alert danger-alert" role="alert">{{ error }}</view>
    <text v-if="notice" class="profile-editor-help" role="status">{{ notice }}</text>
    <template #footer>
      <button class="button primary full-width" :disabled="busy || !changedName" @click="saveName">
        {{ busy ? '正在保存…' : '保存昵称' }}
      </button>
      <button class="text-button guest-link" :disabled="busy" @click="close">完成</button>
    </template>
  </UiDialog>
</template>
<style scoped>
.profile-editor-avatar-row {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-bottom: 18px;
}
.profile-editor-avatar {
  width: 64px;
  height: 64px;
  flex-shrink: 0;
  border-radius: 18px;
  background: var(--subtle);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 25px;
  overflow: hidden;
}
.profile-editor-avatar image {
  width: 100%;
  height: 100%;
}
.profile-editor-actions {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-bottom: 18px;
}
.profile-editor-help {
  display: block;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.7;
  margin-top: 10px;
}
.guest-link {
  margin-top: 8px;
}
</style>
