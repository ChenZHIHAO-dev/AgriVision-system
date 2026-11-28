// Original local PCM capture processor. It produces silence at its audio output to avoid feedback.
class AgriVisionRecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    this.chunk = new Float32Array(2048)
    this.used = 0
    this.capturing = true
    this.port.onmessage = ({ data }) => {
      if (data?.type === 'flush') {
        this.capturing = false
        this.sendChunk()
        this.port.postMessage({ type: 'flushed' })
      }
    }
  }
  sendChunk() {
    if (!this.used) return
    const chunk = this.chunk.slice(0, this.used)
    this.port.postMessage({ type: 'pcm', samples: chunk }, [chunk.buffer])
    this.used = 0
  }
  process(inputs) {
    if (!this.capturing) return false
    const channels = inputs[0]
    if (!channels?.length || !channels[0]?.length) return true
    const frames = channels[0].length
    for (let i = 0; i < frames; i++) {
      let value = 0
      for (const channel of channels) value += channel[i] || 0
      this.chunk[this.used++] = value / channels.length
      if (this.used === this.chunk.length) this.sendChunk()
    }
    return true
  }
}
registerProcessor('agrivision-recorder', AgriVisionRecorderProcessor)
