import type { CaseRecord } from './api'

export interface CorrectionInput {
  caseId: string
  imageId: string
  cropId: string
  manualTrial?: boolean
  leafConfirmed?: boolean
  // 这次操作基于的那一次识别结果；服务端据此拒绝覆盖更新的结果。
  expectedRequestId?: string
}

export type CorrectionOutcome = 'applied' | 'stale' | 'conflict' | 'uncertain' | 'rejected'

export const CORRECTION_ERRORS = {
  conflict: '这张照片的结果已更新，已载入最新结果。请查看后再次确认，没有自动重新提交。',
  uncertain:
    '没有收到服务器的明确回应，这次更正可能已经提交。已载入最新记录，请核对后再决定是否重试。',
  reloadFailed:
    '没有收到服务器的明确回应，也未能读取最新记录。请刷新记录后再操作，没有自动重新提交。',
} as const

type FailureKind = 'conflict' | 'uncertain' | 'rejected'

// 记录正在处理时服务端返回的 409 代码：这次请求没有被处理，结果也没有变化。
const BUSY_CODE = 'case_busy'

/** 409（记录正在处理的除外）：结果已被更新；网络中断、超时或服务端错误：不知道是否已提交；
 *  记录正在处理和其余 4xx：服务端明确拒绝。 */
function failureKind(error: unknown): FailureKind {
  if (error && typeof error === 'object' && 'status' in error && typeof error.status === 'number') {
    if (error.status === 409) {
      return 'code' in error && error.code === BUSY_CODE ? 'rejected' : 'conflict'
    }
    return error.status >= 500 ? 'uncertain' : 'rejected'
  }
  return 'uncertain'
}

// 读取最新记录时的 401：登录已过期，交给页面按登录过期处理。
function isSessionLost(error: unknown): error is Error & { status: 401 } {
  return error instanceof Error && 'status' in error && error.status === 401
}

export interface CorrectionHandlers {
  send: (input: CorrectionInput) => Promise<CaseRecord>
  reload: (caseId: string) => Promise<CaseRecord>
  currentCaseId: () => string | null
  // 提交后立即隐藏旧结果，显示处理中。
  onPending: (caseId: string, text: string) => void
  // 更正没有完成，旧结果照常显示。
  onRestored: () => void
  // 服务端明确拒绝，或读取最新记录时登录已过期时，是那个错误本身（保留 ApiError，页面据此处理 401）；其余情况是说明文字。
  onError: (error: Error | string) => void
  onApplied: (record: CaseRecord) => void
  onBusy: (busy: boolean) => void
}

/**
 * 作物确认与纠正的请求顺序。只有最新、且仍属于当前记录的请求才会更新页面、
 * 解除“处理中”或报告错误；遇到结果已更新的 409 或没有回应时只读取最新记录，不自动重放。
 */
export function createCropCorrection(handlers: CorrectionHandlers) {
  let latest = 0
  let held = false
  const isCurrent = (ticket: number, caseId: string) =>
    ticket === latest && handlers.currentCaseId() === caseId
  async function run(input: CorrectionInput, text: string): Promise<CorrectionOutcome> {
    const ticket = ++latest
    held = true
    handlers.onBusy(true)
    handlers.onPending(input.caseId, text)
    try {
      let record: CaseRecord
      try {
        record = await handlers.send(input)
      } catch (error) {
        if (!isCurrent(ticket, input.caseId)) return 'stale'
        const kind = failureKind(error)
        if (kind === 'rejected') {
          handlers.onRestored()
          // The error itself goes to the page, so an ApiError (for example a 401)
          // keeps its identity there; only a refusal without a message gets the fallback.
          handlers.onError(error instanceof Error && error.message ? error : '更正未完成，请重试')
          return kind
        }
        // 结果可能已经提交：读取最新记录交给用户核对，不重放这次请求。
        try {
          record = await handlers.reload(input.caseId)
        } catch (error) {
          if (!isCurrent(ticket, input.caseId)) return 'stale'
          handlers.onRestored()
          // A reload refused because the session ended is reported as that, not as a failed reload.
          handlers.onError(isSessionLost(error) ? error : CORRECTION_ERRORS.reloadFailed)
          return kind
        }
        if (!isCurrent(ticket, input.caseId)) return 'stale'
        handlers.onApplied(record)
        handlers.onError(
          kind === 'conflict' ? CORRECTION_ERRORS.conflict : CORRECTION_ERRORS.uncertain,
        )
        return kind
      }
      if (!isCurrent(ticket, input.caseId)) return 'stale'
      handlers.onApplied(record)
      return 'applied'
    } finally {
      // 较早的请求结束时不能解除仍在进行的请求的“处理中”状态。
      if (ticket === latest && held) {
        held = false
        handlers.onBusy(false)
      }
    }
  }
  return {
    run,
    // 离开当前记录时调用：迟到的旧响应和它的错误都不会再影响页面。
    invalidate() {
      latest++
      held = false
    },
  }
}
