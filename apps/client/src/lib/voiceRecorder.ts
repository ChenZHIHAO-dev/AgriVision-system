import { asset } from './assets'
import { encodeMonoWav, resampleMonoPcm } from './audioWav'

export type RecordedVoice = { path: string; durationSeconds: number; release: () => void }
type Callbacks = {
  onStart: () => void
  onLevel: (value: number) => void
  onResult: (audio: RecordedVoice) => void
  onError: (message: string) => void
}
type Recorder = { start: () => void; stop: () => void; cancel: () => void }
const MAX_SECONDS = 60
const MIN_SECONDS = 0.5

function recordingError(error: unknown): string {
  const value = error as { name?: string; message?: string; errMsg?: string }
  const detail = [value?.name, value?.message, value?.errMsg].join(' ').toLowerCase()
  if (/notallowed|permission|authorize|auth deny|denied|scope.record|securityerror/.test(detail))
    return '未获得麦克风权限，请在浏览器或系统设置中允许录音后重试。'
  if (/notfound|no device|not supported|unsupported/.test(detail))
    return '当前设备没有可用麦克风，或暂不支持录音。可以继续输入文字。'
  if (/notreadable|busy|occupied|in use/.test(detail))
    return '麦克风可能正被其他应用占用，请关闭后重试。'
  return '录音未能完成，请检查麦克风后重试。'
}

// #ifdef H5
type BrowserSession = {
  phase: 'starting' | 'recording' | 'stopping'
  cancelled: boolean
  stopRequested: boolean
  stream?: MediaStream
  context?: AudioContext
  source?: MediaStreamAudioSourceNode
  processor?: AudioWorkletNode | ScriptProcessorNode
  mute?: GainNode
  chunks: Float32Array[]
  samples: number
  timer?: ReturnType<typeof setTimeout>
  flushTimer?: ReturnType<typeof setTimeout>
  flushResolve?: () => void
  visibility?: () => void
  pagehide?: () => void
}

function createBrowserRecorder(callbacks: Callbacks): Recorder {
  let current: BrowserSession | null = null
  const owns = (session: BrowserSession) => current === session && !session.cancelled
  function cleanup(session: BrowserSession) {
    if (session.timer) clearTimeout(session.timer)
    if (session.flushTimer) clearTimeout(session.flushTimer)
    session.flushResolve?.()
    session.flushResolve = undefined
    if (session.visibility) document.removeEventListener('visibilitychange', session.visibility)
    if (session.pagehide) window.removeEventListener('pagehide', session.pagehide)
    if (session.processor) {
      if ('port' in session.processor) {
        session.processor.port.onmessage = null
        session.processor.port.close()
      } else session.processor.onaudioprocess = null
      session.processor.disconnect()
    }
    session.source?.disconnect()
    session.mute?.disconnect()
    session.stream?.getTracks().forEach((track) => track.stop())
    if (session.context && session.context.state !== 'closed')
      void session.context.close().catch(() => {})
    session.chunks = []
  }
  function fail(session: BrowserSession, message: string) {
    if (!owns(session)) return
    session.cancelled = true
    current = null
    cleanup(session)
    callbacks.onLevel(0)
    callbacks.onError(message)
  }
  function cancel() {
    const session = current
    if (!session) return
    session.cancelled = true
    current = null
    cleanup(session)
  }
  function append(session: BrowserSession, chunk: Float32Array) {
    if (!owns(session) || session.phase === 'starting') return
    const limit = Math.floor((session.context?.sampleRate || 16000) * MAX_SECONDS)
    const take = Math.min(chunk.length, limit - session.samples)
    if (take <= 0) return
    const copy = chunk.slice(0, take)
    session.chunks.push(copy)
    session.samples += copy.length
    if (session.phase === 'recording') {
      let energy = 0
      for (const value of copy) energy += value * value
      callbacks.onLevel(Math.min(1, Math.sqrt(energy / copy.length) * 6))
      if (session.samples >= limit) stop()
    }
  }
  async function finish(session: BrowserSession) {
    if (session.processor && 'port' in session.processor) {
      await new Promise<void>((resolve) => {
        session.flushResolve = resolve
        session.flushTimer = setTimeout(resolve, 250)
        session.processor &&
          'port' in session.processor &&
          session.processor.port.postMessage({ type: 'flush' })
      })
    }
    if (!owns(session)) return
    const rate = session.context?.sampleRate || 16000
    const duration = session.samples / rate
    if (duration < MIN_SECONDS) {
      fail(session, '录音太短，请说完一句话后再松开。')
      return
    }
    const pcm = new Float32Array(session.samples)
    let offset = 0
    for (const chunk of session.chunks) {
      pcm.set(chunk, offset)
      offset += chunk.length
    }
    const wav = encodeMonoWav(resampleMonoPcm(pcm, rate, 16000))
    const url = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }))
    let released = false
    current = null
    cleanup(session)
    callbacks.onLevel(0)
    callbacks.onResult({
      path: url,
      durationSeconds: Math.min(MAX_SECONDS, duration),
      release: () => {
        if (!released) {
          released = true
          URL.revokeObjectURL(url)
        }
      },
    })
  }
  function stop() {
    const session = current
    if (!session || session.cancelled || session.phase === 'stopping') return
    if (session.phase === 'starting') {
      session.stopRequested = true
      return
    }
    session.phase = 'stopping'
    if (session.timer) clearTimeout(session.timer)
    void finish(session).catch(() => fail(session, '录音文件未能保存，请重新录制。'))
  }
  async function begin(session: BrowserSession) {
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.isSecureContext)
        throw new Error('not supported')
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      })
      if (!owns(session)) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      session.stream = stream
      const AudioContextClass =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      if (!AudioContextClass) throw new Error('not supported')
      try {
        session.context = new AudioContextClass({ sampleRate: 16000, latencyHint: 'interactive' })
      } catch {
        session.context = new AudioContextClass()
      }
      const context = session.context
      // A recording graph needs no playback device. Chrome can render it through a silent sink,
      // including on machines without speakers; other browsers retain the silent gain output.
      const silentContext = context as AudioContext & {
        setSinkId?: (sink: { type: 'none' }) => Promise<void>
      }
      if (silentContext.setSinkId) await silentContext.setSinkId({ type: 'none' }).catch(() => {})
      if (!owns(session)) return
      await context.resume()
      if (!owns(session)) return
      session.source = context.createMediaStreamSource(stream)
      session.mute = context.createGain()
      session.mute.gain.value = 0
      if (context.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
        try {
          await context.audioWorklet.addModule(asset('audio/recorder-worklet.js'))
          if (!owns(session)) return
          const processor = new AudioWorkletNode(context, 'agrivision-recorder', {
            numberOfInputs: 1,
            numberOfOutputs: 1,
            outputChannelCount: [1],
          })
          processor.port.onmessage = ({ data }: MessageEvent) => {
            if (!owns(session)) return
            if (data?.type === 'pcm' && data.samples instanceof Float32Array)
              append(session, data.samples)
            if (data?.type === 'flushed') session.flushResolve?.()
          }
          processor.onprocessorerror = () => fail(session, '麦克风录音已中断，请重新录制。')
          session.processor = processor
        } catch {
          // Older embedded browsers can still capture PCM without switching to a WebM upload.
          if (!owns(session)) return
        }
      }
      if (!session.processor) {
        const processor = context.createScriptProcessor(4096, 1, 1)
        processor.onaudioprocess = (event) => append(session, event.inputBuffer.getChannelData(0))
        session.processor = processor
      }
      session.source.connect(session.processor)
      session.processor.connect(session.mute)
      session.mute.connect(context.destination)
      stream.getAudioTracks().forEach((track) =>
        track.addEventListener('ended', () => {
          if (owns(session) && session.phase !== 'stopping')
            fail(session, '麦克风连接已断开，请重新录制。')
        }),
      )
      session.phase = 'recording'
      session.timer = setTimeout(stop, MAX_SECONDS * 1000)
      callbacks.onStart()
      if (session.stopRequested) stop()
    } catch (error) {
      fail(session, recordingError(error))
    }
  }
  function start() {
    if (current) return
    const session: BrowserSession = {
      phase: 'starting',
      cancelled: false,
      stopRequested: false,
      chunks: [],
      samples: 0,
    }
    current = session
    const hidden = () => {
      if (owns(session)) fail(session, '已离开录音页面，本次录音已取消。')
    }
    session.visibility = () => {
      if (document.hidden) hidden()
    }
    session.pagehide = hidden
    document.addEventListener('visibilitychange', session.visibility)
    window.addEventListener('pagehide', hidden)
    void begin(session)
  }
  return { start, stop, cancel }
}
// #endif

// #ifndef H5
type NativeStop = { tempFilePath?: string }
type NativeManager = {
  start: (options: {
    duration: number
    sampleRate: number
    numberOfChannels: number
    format: string
  }) => void
  stop: () => void
  onStart: (callback: () => void) => void
  onStop: (callback: (result: NativeStop) => void) => void
  onError: (callback: (error: unknown) => void) => void
  onInterruptionBegin?: (callback: () => void) => void
}
type NativeSession = {
  phase: 'starting' | 'recording' | 'stopping'
  cancelled: boolean
  stopRequested: boolean
  started: number
  stopped?: number
  timer?: ReturnType<typeof setTimeout>
  callbacks: Callbacks
  owns: () => boolean
  clear: () => void
}
let nativeManager: NativeManager | null = null
let nativeSession: NativeSession | null = null

function releaseNativeFile(path: string) {
  const platform = uni as unknown as {
    getFileSystemManager?: () => {
      unlink: (options: { filePath: string; success: () => void; fail: () => void }) => void
    }
  }
  try {
    if (platform.getFileSystemManager) {
      platform.getFileSystemManager().unlink({ filePath: path, success: () => {}, fail: () => {} })
      return
    }
    // #ifdef APP-PLUS
    const runtime = globalThis as unknown as {
      plus?: {
        io: {
          resolveLocalFileSystemURL: (
            path: string,
            success: (entry: { remove: (success: () => void, fail: () => void) => void }) => void,
            fail: () => void,
          ) => void
        }
      }
    }
    runtime.plus?.io.resolveLocalFileSystemURL(
      path,
      (entry) =>
        entry.remove(
          () => {},
          () => {},
        ),
      () => {},
    )
    // #endif
  } catch {
    /* The platform also expires temporary recordings; release stays idempotent. */
  }
}
function nativeStop(session: NativeSession, discard: boolean) {
  if (nativeSession !== session) return
  if (discard) session.cancelled = true
  session.stopRequested = true
  if (session.timer) clearTimeout(session.timer)
  // Wait for the actual onStart callback before stopping a permission-pending recording.
  if (session.phase === 'starting' || session.phase === 'stopping') return
  session.phase = 'stopping'
  session.stopped = Date.now()
  try {
    nativeManager?.stop()
  } catch (error) {
    finishNativeError(error)
  }
}
function finishNativeError(error: unknown) {
  const session = nativeSession
  if (!session) return
  nativeSession = null
  if (session.timer) clearTimeout(session.timer)
  const notify = session.owns() && !session.cancelled
  session.clear()
  if (notify) {
    session.callbacks.onLevel(0)
    session.callbacks.onError(recordingError(error))
  }
}
function getNativeManager() {
  if (nativeManager) return nativeManager
  if (typeof uni.getRecorderManager !== 'function') throw new Error('not supported')
  const manager = uni.getRecorderManager() as unknown as NativeManager
  // One platform manager, one permanent listener set. Do not depend on offStop support.
  manager.onStart(() => {
    const session = nativeSession
    if (!session) {
      try {
        manager.stop()
      } catch {}
      return
    }
    session.phase = 'recording'
    session.started = Date.now()
    if (session.cancelled || !session.owns()) {
      nativeStop(session, true)
      return
    }
    session.timer = setTimeout(() => nativeStop(session, false), MAX_SECONDS * 1000)
    session.callbacks.onStart()
    // Native WAV does not expose PCM frames on all supported platforms; never fabricate energy.
    session.callbacks.onLevel(0)
    if (session.stopRequested) nativeStop(session, false)
  })
  manager.onStop((result) => {
    const session = nativeSession
    nativeSession = null
    if (!session) {
      if (result.tempFilePath) releaseNativeFile(result.tempFilePath)
      return
    }
    if (session.timer) clearTimeout(session.timer)
    const notify = session.owns() && !session.cancelled
    session.clear()
    const path = result.tempFilePath
    if (!notify) {
      if (path) releaseNativeFile(path)
      return
    }
    const duration = Math.min(
      MAX_SECONDS,
      Math.max(0, ((session.stopped || Date.now()) - session.started) / 1000),
    )
    session.callbacks.onLevel(0)
    if (!path || duration < MIN_SECONDS) {
      if (path) releaseNativeFile(path)
      session.callbacks.onError(
        path ? '录音太短，请说完一句话后再松开。' : '录音文件未能保存，请重新录制。',
      )
      return
    }
    let released = false
    session.callbacks.onResult({
      path,
      durationSeconds: duration,
      release: () => {
        if (!released) {
          released = true
          releaseNativeFile(path)
        }
      },
    })
  })
  manager.onError(finishNativeError)
  manager.onInterruptionBegin?.(() => {
    const session = nativeSession
    if (!session) return
    const notify = session.owns() && !session.cancelled
    nativeStop(session, true)
    session.clear()
    if (notify) session.callbacks.onError('录音被系统中断，请重新录制。')
  })
  const runtime = uni as unknown as { onAppHide?: (callback: () => void) => void }
  runtime.onAppHide?.(() => {
    const session = nativeSession
    if (!session) return
    const notify = session.owns() && !session.cancelled
    nativeStop(session, true)
    session.clear()
    if (notify) session.callbacks.onError('已离开录音页面，本次录音已取消。')
  })
  nativeManager = manager
  return manager
}
function createNativeRecorder(callbacks: Callbacks): Recorder {
  let current: NativeSession | null = null
  function start() {
    if (current) return
    if (nativeSession) {
      callbacks.onError('上一段录音正在结束，请稍后重试。')
      return
    }
    const session: NativeSession = {
      phase: 'starting',
      cancelled: false,
      stopRequested: false,
      started: 0,
      callbacks,
      owns: () => current === session,
      clear: () => {
        if (current === session) current = null
      },
    }
    try {
      const manager = getNativeManager()
      current = session
      nativeSession = session
      manager.start({
        duration: MAX_SECONDS * 1000,
        sampleRate: 16000,
        numberOfChannels: 1,
        format: 'wav',
      })
    } catch (error) {
      if (nativeSession === session) finishNativeError(error)
      else callbacks.onError(recordingError(error))
    }
  }
  function stop() {
    if (current) nativeStop(current, false)
  }
  function cancel() {
    const session = current
    if (!session) return
    nativeStop(session, true)
    current = null
  }
  return { start, stop, cancel }
}
// #endif

export function createVoiceRecorder(callbacks: Callbacks): Recorder {
  // #ifdef H5
  return createBrowserRecorder(callbacks)
  // #endif
  // #ifndef H5
  return createNativeRecorder(callbacks)
  // #endif
}
