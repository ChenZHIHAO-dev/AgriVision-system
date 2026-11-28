/** Mono PCM helpers shared by browser capture and regression checks. */
export function resampleMonoPcm(input: Float32Array, sourceRate: number, targetRate = 16000) {
  if (
    !Number.isFinite(sourceRate) ||
    sourceRate <= 0 ||
    !Number.isFinite(targetRate) ||
    targetRate <= 0
  )
    throw new Error('无效的录音采样率')
  if (sourceRate === targetRate) return input.slice()
  const length = Math.floor((input.length * targetRate) / sourceRate)
  const output = new Float32Array(length)
  const ratio = sourceRate / targetRate
  for (let i = 0; i < length; i++) {
    const start = i * ratio
    const end = (i + 1) * ratio
    if (ratio < 1) {
      const at = Math.floor(start)
      const weight = start - at
      output[i] =
        input[at] * (1 - weight) + (input[Math.min(at + 1, input.length - 1)] || 0) * weight
    } else {
      // Average the source sample cells overlapping this output cell before decimation.
      let total = 0
      for (let j = Math.floor(start); j < Math.ceil(end) && j < input.length; j++)
        total += input[j] * (Math.min(j + 1, end) - Math.max(j, start))
      output[i] = total / ratio
    }
  }
  return output
}

/** PCM16, little-endian, uncompressed WAV. The server receives WAV rather than browser WebM. */
export function encodeMonoWav(samples: Float32Array, sampleRate = 16000): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const text = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i))
  }
  text(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  text(8, 'WAVE')
  text(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  text(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const value = Number.isFinite(samples[i]) ? Math.max(-1, Math.min(1, samples[i])) : 0
    view.setInt16(44 + i * 2, Math.round(value * (value < 0 ? 32768 : 32767)), true)
  }
  return buffer
}
