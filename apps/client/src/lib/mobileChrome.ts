export function wechatHeaderFrame(
  width: number,
  statusHeight: number,
  capsule?: { left: number; top: number; width: number; height: number },
) {
  const top = Math.max(0, statusHeight || 0)
  const valid =
    !!capsule &&
    capsule.width > 0 &&
    capsule.height > 0 &&
    capsule.left > width / 2 &&
    capsule.left + capsule.width <= width &&
    capsule.top >= top &&
    capsule.top <= top + 24
  if (!valid) return { top, row: 44, side: 96 }

  const gap = capsule.top - top
  return {
    top,
    row: Math.max(44, capsule.height + gap * 2),
    side: Math.max(92, width - capsule.left + 8),
  }
}
export function viewportFrame(
  base: number,
  visible: number,
  top: number,
  editing: boolean,
  mobile: boolean,
) {
  const inset = Math.max(0, base - visible - top)
  const keyboard = mobile && editing && inset > 110
  return {
    height: mobile && editing ? base : visible + top,
    inset: keyboard ? inset : 0,
    visual: visible,
    top,
  }
}

/** 跟踪一次浏览器键盘会话：账号切到密码、blur 以及收键盘尾段都保留原画布。 */
export function createBrowserViewportTracker() {
  let baseline = 0
  let previousWidth = 0
  let keyboardSession = false
  return (width: number, visible: number, top: number, editing: boolean, mobile: boolean) => {
    const extent = visible + top
    if (width !== previousWidth) {
      baseline = extent
      keyboardSession = false
    } else if (!editing && !keyboardSession) {
      baseline = extent
    }
    previousWidth = width
    baseline = Math.max(baseline, extent)
    if (mobile && editing && baseline - extent > 110) keyboardSession = true
    if (!mobile || extent >= baseline - 1) keyboardSession = false
    const frame = viewportFrame(baseline, visible, top, editing || keyboardSession, mobile)
    // 110px 只用于识别键盘打开。已进入会话后跟完整关闭动画，
    // 不能在剩余遮挡小于阈值时提前放下输入层或重新居中登录弹窗。
    if (keyboardSession) frame.inset = Math.max(0, baseline - extent)
    return frame
  }
}

export interface NativeKeyboardEvent {
  height: number
  /** WeChat reports native keyboard animation time in seconds. */
  duration?: number
}

/** 原生输入层保留安全区占位，只移动超出该占位的键盘遮挡；开合时自身高度不变。 */
export function nativeComposerFrame(keyboardHeight: number, safeBottom: number) {
  const bottom = Math.max(0, safeBottom)
  return { inset: Math.max(0, keyboardHeight - bottom), safeBottom: bottom }
}

const KEYBOARD_FALLBACK_MS = 250
const KEYBOARD_FRAME_MS = 16

export function createKeyboardHeightTracker(update: (height: number, durationMs: number) => void) {
  let height = 0
  let pending: { height: number; durationMs?: number; receivedAt: number } | undefined
  let lastDurationMs = KEYBOARD_FALLBACK_MS
  let timer: ReturnType<typeof setTimeout> | undefined
  let disposed = false

  function clearPending() {
    clearTimeout(timer)
    pending = undefined
    timer = undefined
  }

  function commit() {
    if (!pending) return
    const next = pending.height
    const elapsed = Math.max(0, Date.now() - pending.receivedAt)
    const durationMs = Math.max(0, (pending.durationMs ?? lastDurationMs) - elapsed)
    clearPending()
    height = next
    update(next, durationMs)
  }

  return {
    receive(event: NativeKeyboardEvent) {
      const next = event.height
      if (disposed || !Number.isFinite(next) || next < 0) return
      const milliseconds = typeof event.duration === 'number' ? event.duration * 1000 : NaN
      // 部分原生 focus/关闭事件给出0或省略时长，不能把它当成“立即跳到终点”。
      const durationMs =
        Number.isFinite(milliseconds) && milliseconds > 0 ? Math.round(milliseconds) : undefined
      if (durationMs !== undefined) lastDurationMs = durationMs

      if (next === height) {
        clearPending()
        return
      }
      // focus、全局和textarea事件经常报告同一次变化。一个渲染帧只提交一对高度/时长，
      // 同高度重复事件不重置帧时钟；准确时长到达时替换无时长的预告。
      if (pending?.height === next) {
        if (pending.durationMs === undefined && durationMs !== undefined)
          pending = { height: next, durationMs, receivedAt: Date.now() }
        return
      }
      pending = { height: next, durationMs, receivedAt: Date.now() }
      if (!timer) timer = setTimeout(commit, KEYBOARD_FRAME_MS)
    },
    dispose() {
      disposed = true
      clearPending()
    },
  }
}

/** 弹窗只缩放自身。背景沿用打开前的画布，补偿 iOS 原生视口平移而不缩放内容。 */
export function createDialogViewportTracker() {
  let lockedHeight = 0
  let lockedWidth = 0
  let lastHeight = 0
  let active = false
  return (
    frame: ReturnType<typeof viewportFrame>,
    width: number,
    modal: boolean,
    mobile: boolean,
  ) => {
    if (mobile && modal && (!active || width !== lockedWidth)) {
      lockedHeight = width === lockedWidth && lastHeight ? lastHeight : frame.height
      lockedWidth = width
      active = true
    }
    // 关闭弹窗时，键盘动画可能尚未结束；到视口恢复后才释放背景。
    if (active && (!mobile || (!modal && frame.visual + frame.top >= lockedHeight - 1)))
      active = false
    const value = active
      ? { ...frame, height: lockedHeight, inset: 0, backgroundTop: frame.top }
      : {
          ...frame,
          // 背景抵消浏览器为输入框做的平移后，输入层需包含这段位移，避免少避让一次。
          inset: mobile && frame.inset ? frame.height - frame.visual : frame.inset,
          backgroundTop: mobile && frame.inset ? frame.top : 0,
        }
    lastHeight = value.height
    lockedWidth = width
    return value
  }
}
