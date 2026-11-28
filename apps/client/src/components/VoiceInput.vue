<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import AppIcon from './AppIcon.vue'
import { transcribeVoice } from '../lib/api'
import { createVoiceRecorder } from '../lib/voiceRecorder'
const props = withDefaults(
  defineProps<{ disabled?: boolean; available?: boolean; unavailableReason?: string }>(),
  { available: true, unavailableReason: '当前服务尚未启用语音识别。' },
)
const emit = defineEmits<{ confirm: [text: string]; keyboard: []; resize: [] }>()
type State = 'idle' | 'starting' | 'recording' | 'transcribing' | 'review' | 'error'
const state = ref<State>('idle'),
  text = ref(''),
  error = ref(''),
  elapsed = ref(0),
  level = ref(0),
  cancelGesture = ref(false)
let recorder: ReturnType<typeof createVoiceRecorder> | undefined
let disposed = false,
  generation = 0,
  startedAt = 0,
  timer: ReturnType<typeof setInterval> | undefined
let pressed = false,
  startY = 0,
  lastTouch = 0
const busy = computed(() => state.value === 'starting' || state.value === 'transcribing')
const label = computed(() =>
  state.value === 'starting'
    ? '正在打开麦克风…'
    : state.value === 'recording'
      ? cancelGesture.value
        ? '松开取消'
        : '松开转成文字'
      : state.value === 'transcribing'
        ? '正在转成文字…'
        : state.value === 'review'
          ? '先确认文字，或重新录音'
          : '按住说话',
)
function clearTimer() {
  if (timer) clearInterval(timer)
  timer = undefined
}
function cancel() {
  generation++
  recorder?.cancel()
  recorder = undefined
  pressed = false
  clearTimer()
  state.value = 'idle'
  level.value = 0
  cancelGesture.value = false
  emit('resize')
}
function begin() {
  if (
    !props.available ||
    props.disabled ||
    busy.value ||
    state.value === 'recording' ||
    state.value === 'review'
  )
    return
  const token = ++generation
  pressed = true
  cancelGesture.value = false
  error.value = ''
  text.value = ''
  elapsed.value = 0
  state.value = 'starting'
  emit('resize')
  recorder = createVoiceRecorder({
    onStart: () => {
      if (disposed || token !== generation) return
      state.value = 'recording'
      startedAt = Date.now()
      timer = setInterval(() => {
        elapsed.value = Math.min(60, Math.floor((Date.now() - startedAt) / 1000))
      }, 200)
      emit('resize')
    },
    onLevel: (value) => {
      if (token === generation) level.value = value
    },
    onError: (message) => {
      if (disposed || token !== generation) return
      pressed = false
      clearTimer()
      state.value = 'error'
      error.value = message
      emit('resize')
    },
    onResult: async (audio) => {
      if (disposed || token !== generation) {
        audio.release()
        return
      }
      // The 60-second recorder limit may fire before touchend. A pending upward
      // cancel gesture must still discard this audio instead of starting an upload.
      if (cancelGesture.value) {
        audio.release()
        cancel()
        return
      }
      pressed = false
      clearTimer()
      state.value = 'transcribing'
      level.value = 0
      emit('resize')
      try {
        const result = await transcribeVoice(audio.path)
        if (disposed || token !== generation) return
        if (!result.text.trim()) throw new Error('没有听清楚，请靠近麦克风再说一次。')
        text.value = result.text.trim()
        state.value = 'review'
      } catch (value) {
        if (!disposed && token === generation) {
          error.value = value instanceof Error ? value.message : '语音识别失败，请重试。'
          state.value = 'error'
        }
      } finally {
        audio.release()
        if (!disposed) emit('resize')
      }
    },
  })
  recorder.start()
}
function finish() {
  if (!pressed) return
  pressed = false
  if (cancelGesture.value || state.value === 'starting') {
    cancel()
    return
  }
  if (state.value === 'recording') {
    state.value = 'transcribing'
    clearTimer()
    recorder?.stop()
    emit('resize')
  }
}
function touchStart(event: { touches?: ArrayLike<{ clientY: number }> }) {
  lastTouch = Date.now()
  startY = event.touches?.[0]?.clientY || 0
  begin()
}
function touchMove(event: { touches?: ArrayLike<{ clientY: number }> }) {
  if (pressed) cancelGesture.value = startY - (event.touches?.[0]?.clientY ?? startY) > 70
}
function mouseStart() {
  if (Date.now() - lastTouch > 800) begin()
}
function mouseEnd() {
  if (Date.now() - lastTouch > 800) finish()
}
function mouseLeave() {
  if (Date.now() - lastTouch > 800 && pressed) cancel()
}
function blurHold() {
  // Focus can move before a held keyboard key is released. A submitted
  // transcription must survive the button becoming disabled after stop.
  if (state.value === 'starting' || state.value === 'recording') cancel()
}
function edit(event: unknown) {
  const value = event as { detail?: { value?: string }; target?: { value?: string } }
  text.value = (value.detail?.value ?? value.target?.value ?? '').slice(0, 12000)
}
function confirm() {
  if (!text.value.trim()) return
  const value = text.value.trim()
  cancel()
  emit('confirm', value)
}
function keyboard() {
  cancel()
  emit('keyboard')
}
watch(
  () => props.disabled,
  (value) => {
    if (value) cancel()
  },
)
watch(
  () => props.available,
  (value) => {
    if (!value && ['starting', 'recording', 'transcribing'].includes(state.value)) cancel()
  },
)
watch(state, () => emit('resize'))
onUnmounted(() => {
  disposed = true
  generation++
  clearTimer()
  recorder?.cancel()
})
</script>
<template>
  <view class="voice-input">
    <view
      v-if="state !== 'idle'"
      class="voice-panel"
      :class="{ 'voice-cancelling': cancelGesture }"
      role="region"
      aria-label="语音转文字"
    >
      <view class="voice-panel-heading"
        ><text>{{
          state === 'review'
            ? '检查识别文字'
            : state === 'error'
              ? '暂时没能识别'
              : state === 'transcribing'
                ? '正在识别语音'
                : state === 'starting'
                  ? '准备录音'
                  : '正在聆听'
        }}</text
        ><button class="voice-cancel" aria-label="取消本次语音输入" @click="cancel">
          <AppIcon name="close" :size="18" /></button
      ></view>
      <template v-if="state === 'recording' || state === 'starting'">
        <view class="voice-listening" aria-hidden="true"
          ><view class="voice-listening-dot" :class="{ listening: state === 'recording' }" /><view
            class="voice-wave"
            ><view
              v-for="(factor, index) in [0.4, 0.7, 0.5, 1, 0.6, 0.9, 0.5, 0.8, 0.4]"
              :key="index"
              :style="{ height: 4 + Math.round(level * 36 * factor) + 'px' }" /></view
          ><text>{{ elapsed }}s / 60s</text></view
        >
        <text class="voice-hint">{{
          cancelGesture
            ? '松开手指，取消这次录音'
            : '请说出完整问题，松开后查看识别文字；上滑可取消。'
        }}</text>
      </template>
      <text v-else-if="state === 'transcribing'" class="voice-hint" role="status"
        >正在将整段语音转成文字，请稍候…</text
      >
      <text v-else-if="state === 'error'" class="voice-error" role="alert">{{ error }}</text>
      <template v-else-if="state === 'review'">
        <textarea
          class="voice-transcript"
          aria-label="编辑语音识别文字"
          :value="text"
          :maxlength="12000"
          :adjust-position="false"
          :show-confirm-bar="false"
          @input="edit"
        />
        <text class="voice-hint">可修改作物名称、病害名称和数字，再确认放入输入框。</text>
        <view class="voice-review-actions"
          ><button class="button secondary" @click="cancel">重新录音</button
          ><button class="button primary" :disabled="!text.trim()" @click="confirm">
            确认文字
          </button></view
        >
      </template>
    </view>
    <button
      class="voice-hold"
      :class="{ recording: state === 'recording', cancelling: cancelGesture }"
      :disabled="!available || disabled || state === 'transcribing' || state === 'review'"
      aria-label="按住说话，松开转成文字"
      hover-class="none"
      @touchstart.stop.prevent="touchStart"
      @touchmove.stop.prevent="touchMove"
      @touchend.stop.prevent="finish"
      @touchcancel="cancel"
      @mousedown.prevent="mouseStart"
      @mouseup.prevent="mouseEnd"
      @mouseleave="mouseLeave"
      @blur="blurHold"
      @keydown.space.prevent="begin"
      @keyup.space.prevent="finish"
      @keydown.enter.prevent="begin"
      @keyup.enter.prevent="finish"
      @contextmenu.prevent
    >
      <AppIcon name="mic" :size="21" /><text>{{ label }}</text>
    </button>
    <view class="voice-bottom"
      ><text>语音只用于转写，确认后可编辑发送</text
      ><button aria-label="切换为键盘输入" @click="keyboard">
        <AppIcon name="keyboard" :size="20" /><text>键盘输入</text>
      </button></view
    >
  </view>
</template>
<style scoped>
.voice-input {
  width: 100%;
  min-width: 0;
}
.voice-panel {
  padding: 14px 16px;
  margin-bottom: 12px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
}
.voice-panel-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  font-size: 14px;
  font-weight: 600;
}
.voice-cancel {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  margin: -6px -7px -6px 0;
}
.voice-listening {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 16px;
  min-height: 76px;
  font-size: 12px;
  color: var(--muted);
}
.voice-listening-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--navigation-ink);
}
.listening {
  animation: listen 1.4s ease-in-out infinite;
}
.voice-wave {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  height: 42px;
  min-width: 78px;
}
.voice-wave > view {
  width: 3px;
  min-height: 4px;
  border-radius: 2px;
  background: var(--navigation-ink);
  transition: height 0.08s ease;
}
.voice-hint {
  display: block;
  font-size: 12px;
  line-height: 1.7;
  color: var(--muted);
  margin: 8px 0;
}
.voice-error {
  display: block;
  color: var(--danger);
  font-size: 13px;
  line-height: 1.7;
  margin-top: 12px;
}
.voice-hold {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  width: 100%;
  min-height: 54px;
  border: 1px solid var(--control-line);
  border-radius: 12px;
  font-size: 16px;
  font-weight: 600;
  user-select: none;
  touch-action: none;
}
.voice-hold.recording {
  background: var(--subtle);
  border-color: var(--navigation-ink);
}
.voice-hold.cancelling {
  border-color: var(--danger);
  color: var(--danger);
}
.voice-transcript {
  width: 100%;
  height: 112px;
  line-height: 1.8;
  padding: 10px 0;
  margin-top: 8px;
  font-size: 15px;
  color: var(--ink);
  background: transparent;
}
.voice-review-actions {
  display: flex;
  gap: 10px;
  margin-top: 12px;
}
.voice-review-actions > .button {
  flex: 1;
  min-height: 44px;
  border-radius: 22px;
  font-size: 14px;
}
.voice-bottom {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 5px;
}
.voice-bottom > text {
  font-size: 10px;
  color: var(--muted);
}
.voice-bottom button {
  display: flex;
  align-items: center;
  gap: 5px;
  min-height: 38px;
  font-size: 12px;
  white-space: nowrap;
}
@keyframes listen {
  50% {
    opacity: 0.35;
  }
}
@media (prefers-reduced-motion: reduce) {
  .listening {
    animation: none;
  }
  .voice-wave > view {
    transition: none;
  }
}
</style>
