<script setup lang="ts">
import { getCurrentInstance, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { syncModalInert } from '../lib/modal'
defineProps<{ purpose: 'crop' | 'diagnosis'; retentionNotice?: string }>()
const emit = defineEmits<{ close: []; photo: [path: string]; album: []; system: [] }>()
const ready = ref(false),
  failed = ref(false),
  taking = ref(false),
  active = ref(true)
let disposed = false
const modalId = 'camera-' + Math.random().toString(36).slice(2, 9)
// #ifdef H5
let previousFocus: HTMLElement | null = null
function cameraKeyboard(event: KeyboardEvent) {
  if (disposed) return
  const root = document.querySelector<HTMLElement>('[data-modal-id="' + modalId + '"]')
  if (!root) return
  if (event.key === 'Escape') {
    event.preventDefault()
    event.stopImmediatePropagation()
    leave('close')
    return
  }
  if (event.key === 'Enter' || event.key === ' ') {
    const target = document.activeElement as HTMLElement | null
    if (target?.matches('[tabindex="0"][role="button"]') && root.contains(target)) {
      event.preventDefault()
      event.stopImmediatePropagation()
      target.click()
    }
    return
  }
  if (event.key !== 'Tab') return
  const controls = Array.from(
    root.querySelectorAll<HTMLElement>('button:not([disabled]),[tabindex="0"]'),
  ).filter((control) => control.getAttribute('aria-disabled') !== 'true')
  const first = controls[0],
    last = controls[controls.length - 1]
  if (!first) {
    event.preventDefault()
    root.focus()
    return
  }
  if (
    (event.shiftKey && document.activeElement === first) ||
    !root.contains(document.activeElement)
  ) {
    event.preventDefault()
    ;(event.shiftKey ? last : first).focus()
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault()
    first.focus()
  }
}
let stream: MediaStream | undefined
let video: HTMLVideoElement | undefined
function stopWebCamera() {
  stream?.getTracks().forEach((track) => track.stop())
  stream = undefined
  if (video) {
    video.pause()
    video.srcObject = null
    video.remove()
    video = undefined
  }
}
function handleVisibility() {
  if (document.hidden) cameraFailed()
}
function updateWebReady() {
  if (!disposed && video && video.videoWidth > 0 && video.videoHeight > 0) ready.value = true
}
async function startWebCamera() {
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('camera unavailable')
    // The uni H5 <video> is a component host. Create a native video for MediaStream.
    const host = document.getElementById('guided-camera-host')
    if (!host) throw new Error('camera host unavailable')
    const nativeVideo = document.createElement('video')
    nativeVideo.id = 'guided-camera-video'
    nativeVideo.autoplay = true
    nativeVideo.muted = true
    nativeVideo.playsInline = true
    nativeVideo.setAttribute('webkit-playsinline', 'true')
    nativeVideo.setAttribute('aria-hidden', 'true')
    nativeVideo.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;object-fit:cover;'
    nativeVideo.addEventListener('loadeddata', updateWebReady)
    nativeVideo.addEventListener('resize', updateWebReady)
    host.appendChild(nativeVideo)
    video = nativeVideo
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1600 },
        height: { ideal: 1200 },
      },
    })
    if (disposed || failed.value) {
      media.getTracks().forEach((track) => track.stop())
      return
    }
    stream = media
    media
      .getTracks()
      .forEach((track) => track.addEventListener?.('ended', cameraFailed, { once: true }))
    nativeVideo.srcObject = media
    await nativeVideo.play()
    if (!disposed) updateWebReady()
  } catch {
    stopWebCamera()
    if (!disposed) cameraFailed()
  }
}
// #endif
// #ifdef MP-WEIXIN
const component = getCurrentInstance()?.proxy as { $scope?: unknown } | undefined
// wx camera in a custom component needs that native component's scope.
const cameraContext = () =>
  (uni.createCameraContext as (scope?: unknown) => ReturnType<typeof uni.createCameraContext>)(
    component?.$scope,
  )
// #endif
function release() {
  ready.value = false
  active.value = false
  // #ifdef H5
  stopWebCamera()
  // #endif
}
function leave(action: 'close' | 'album' | 'system') {
  if (disposed) return
  disposed = true
  release()
  if (action === 'close') emit('close')
  else if (action === 'album') emit('album')
  else emit('system')
}
function cameraReady() {
  if (!disposed && !failed.value) ready.value = true
}
function cameraFailed() {
  if (disposed) return
  release()
  taking.value = false
  failed.value = true
}
function deliverPhoto(path: string) {
  if (disposed) return
  disposed = true
  taking.value = false
  release()
  // H5 object URL ownership passes to the recipient; releasing it here would cancel upload.
  emit('photo', path)
}
function take() {
  if (disposed || !ready.value || taking.value) return
  taking.value = true
  // #ifdef H5
  try {
    if (!video?.videoWidth || !video.videoHeight) {
      taking.value = false
      return
    }
    const canvas = document.createElement('canvas')
    const scale = Math.min(1, 1800 / Math.max(video.videoWidth, video.videoHeight))
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    const context = canvas.getContext('2d')
    if (!context) throw new Error('camera frame unavailable')
    context.drawImage(video, 0, 0, canvas.width, canvas.height)
    canvas.toBlob(
      (blob) => {
        if (disposed) return
        taking.value = false
        if (blob) deliverPhoto(URL.createObjectURL(blob))
        else cameraFailed()
      },
      'image/jpeg',
      0.92,
    )
  } catch {
    cameraFailed()
  }
  // #endif
  // #ifdef MP-WEIXIN
  try {
    cameraContext().takePhoto({
      quality: 'high',
      success: (result) => {
        if (result.tempImagePath) deliverPhoto(result.tempImagePath)
        else cameraFailed()
      },
      fail: cameraFailed,
      complete: () => {
        if (!disposed) taking.value = false
      },
    })
  } catch {
    cameraFailed()
  }
  // #endif
}
onMounted(() => {
  // #ifdef H5
  previousFocus = document.activeElement as HTMLElement | null
  document.addEventListener('keydown', cameraKeyboard, true)
  syncModalInert()
  nextTick(() => {
    if (!disposed)
      document
        .querySelector<HTMLElement>('[data-modal-id="' + modalId + '"] [aria-label="关闭相机"]')
        ?.focus()
  })
  document.addEventListener('visibilitychange', handleVisibility)
  startWebCamera()
  // #endif
  // #ifdef APP-PLUS
  cameraFailed()
  // #endif
})
onUnmounted(() => {
  // #ifdef H5
  document.removeEventListener('visibilitychange', handleVisibility)
  document.removeEventListener('keydown', cameraKeyboard, true)
  nextTick(() => {
    syncModalInert()
    if (previousFocus?.isConnected && !previousFocus.closest('[inert]'))
      previousFocus.focus({ preventScroll: true })
  })
  // #endif
  disposed = true
  release()
})
</script>
<template>
  <view
    class="guided-camera"
    :data-modal-id="modalId"
    tabindex="-1"
    role="dialog"
    aria-modal="true"
    :aria-label="purpose === 'crop' ? '拍照识别作物' : '拍照诊断'"
  >
    <!-- #ifdef H5 -->
    <view id="guided-camera-host" class="live-camera" />
    <!-- #endif -->
    <!-- #ifdef MP-WEIXIN -->
    <camera
      v-if="active"
      class="live-camera"
      resolution="high"
      device-position="back"
      flash="off"
      @initdone="cameraReady"
      @error="cameraFailed"
      @stop="cameraFailed"
    />
    <!-- #endif -->
    <cover-view class="camera-top"
      ><cover-view
        class="camera-close"
        role="button"
        aria-role="button"
        tabindex="0"
        aria-label="关闭相机"
        @click="leave('close')"
        >×</cover-view
      ><cover-view>{{ purpose === 'crop' ? '识别作物' : '拍照诊断' }}</cover-view
      ><cover-view class="camera-close"
    /></cover-view>
    <cover-view v-if="!failed" class="camera-frame"
      ><cover-view class="frame-corner tl"
        ><cover-view class="corner-horizontal" /><cover-view class="corner-vertical" /></cover-view
      ><cover-view class="frame-corner tr"
        ><cover-view class="corner-horizontal" /><cover-view class="corner-vertical" /></cover-view
      ><cover-view class="frame-corner bl"
        ><cover-view class="corner-horizontal" /><cover-view class="corner-vertical" /></cover-view
      ><cover-view class="frame-corner br"
        ><cover-view class="corner-horizontal" /><cover-view class="corner-vertical" /></cover-view
    ></cover-view>
    <cover-view v-if="!failed" class="camera-instruction">{{
      purpose === 'crop'
        ? '叶片也可拍：保留完整主体，每张只拍一种作物'
        : '将异常叶片放入框内，靠近病斑拍清楚'
    }}</cover-view>
    <view v-if="failed" class="camera-unavailable"
      ><text>可使用系统相机拍摄</text
      ><text>{{
        purpose === 'crop'
          ? '拍清完整叶形或整株特征，每张只拍一种；必要时补拍叶背'
          : '先拍清病斑，再补充整株或叶背照片'
      }}</text
      ><button class="system-camera-action" @click="leave('system')">打开系统相机</button></view
    >
    <cover-view v-if="retentionNotice" class="camera-retention-notice">{{ retentionNotice }}</cover-view>
    <cover-view class="camera-controls"
      ><cover-view
        class="camera-album"
        role="button"
        aria-role="button"
        tabindex="0"
        aria-label="从相册选照片"
        @click="leave('album')"
        >相册</cover-view
      ><cover-view
        class="camera-shutter"
        aria-role="button"
        :class="{ disabled: !ready || taking }"
        role="button"
        :tabindex="ready && !taking ? 0 : -1"
        :aria-disabled="!ready || taking"
        aria-label="拍摄照片"
        @click="take"
        ><cover-view class="shutter-inner" /></cover-view
      ><cover-view class="camera-album"
    /></cover-view>
  </view>
</template>
<style scoped>
.camera-retention-notice { position: absolute; top: calc(80px + env(safe-area-inset-top)); left: 16px; right: 16px; padding: 12px; white-space: normal; background: #111e; color: #fff; border-radius: 12px; font-size: 13px; line-height: 1.7; z-index: 4; }
</style>
<style scoped>
.guided-camera {
  position: fixed;
  inset: 0;
  background: #171717;
  color: white;
  z-index: 5000;
  display: flex;
  flex-direction: column;
  align-items: center;
}
.live-camera {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.camera-top {
  position: absolute;
  top: env(safe-area-inset-top, 0px);
  left: 0;
  right: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  background: #00000028;
  font-size: 16px;
}
.camera-close:focus-visible,
.camera-album:focus-visible,
.camera-shutter:focus-visible {
  outline: 2px solid white;
  outline-offset: 3px;
}
.camera-close {
  width: 44px;
  height: 44px;
  font-size: 36px;
  line-height: 40px;
  text-align: center;
}
.camera-frame {
  position: absolute;
  top: 24%;
  left: 12%;
  width: 76%;
  height: 40%;
}
.frame-corner {
  position: absolute;
  width: 36px;
  height: 36px;
}
.corner-horizontal {
  position: absolute;
  height: 4px;
  width: 36px;
  background: white;
}
.corner-vertical {
  position: absolute;
  width: 4px;
  height: 36px;
  background: white;
}
.tl {
  left: 0;
  top: 0;
}
.tr {
  right: 0;
  top: 0;
}
.bl {
  left: 0;
  bottom: 0;
}
.br {
  right: 0;
  bottom: 0;
}
.tr .corner-vertical,
.br .corner-vertical {
  right: 0;
}
.bl .corner-horizontal,
.br .corner-horizontal {
  bottom: 0;
}
.camera-instruction {
  position: absolute;
  top: 67%;
  left: 10%;
  right: 10%;
  text-align: center;
  font-size: 16px;
  line-height: 26px;
  white-space: normal;
}
.camera-controls {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  padding: 28px 24px calc(28px + env(safe-area-inset-bottom, 0px));
  background: #141414e8;
  display: flex;
  align-items: center;
  justify-content: space-around;
}
.camera-album {
  width: 64px;
  text-align: center;
  font-size: 14px;
  line-height: 48px;
}
.camera-shutter {
  width: 76px;
  height: 76px;
  border: 3px solid white;
  border-radius: 50%;
  padding: 5px;
}
.shutter-inner {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  background: #f5f5f5;
}
.disabled {
  opacity: 0.4;
}
.camera-unavailable {
  z-index: 2;
  position: absolute;
  top: 32%;
  left: 15%;
  right: 15%;
  padding: 22px;
  background: #222;
  border-radius: 16px;
  display: flex;
  align-items: center;
  flex-direction: column;
  gap: 12px;
  text-align: center;
}
.camera-unavailable text {
  display: block;
  font-size: 14px;
}
.camera-unavailable text + text {
  color: #bbb;
  font-size: 12px;
}
.system-camera-action {
  color: #202020;
  background: white;
  border-radius: 24px;
  padding: 10px 20px;
  font-size: 14px;
}
</style>
