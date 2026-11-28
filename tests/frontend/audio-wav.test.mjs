import { test } from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const compiled = await build({
  entryPoints: [path.join(root, 'apps/client/src/lib/audioWav.ts')],
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
})
const module = { exports: {} }
new Function('module', 'exports', 'require', compiled.outputFiles[0].text)(
  module,
  module.exports,
  createRequire(import.meta.url),
)
const { encodeMonoWav, resampleMonoPcm } = module.exports

test('WAV is a valid mono 16k PCM16 payload and clips invalid amplitudes', () => {
  const buffer = encodeMonoWav(new Float32Array([-2, -1, 0, 1, 2, NaN]))
  const v = new DataView(buffer)
  assert.equal(new TextDecoder().decode(new Uint8Array(buffer, 0, 4)), 'RIFF')
  assert.equal(new TextDecoder().decode(new Uint8Array(buffer, 8, 4)), 'WAVE')
  assert.equal(v.getUint32(4, true), 48)
  assert.equal(v.getUint16(20, true), 1)
  assert.equal(v.getUint16(22, true), 1)
  assert.equal(v.getUint32(24, true), 16000)
  assert.equal(v.getUint32(28, true), 32000)
  assert.equal(v.getUint16(34, true), 16)
  assert.equal(v.getUint32(40, true), 12)
  assert.deepEqual(
    Array.from({ length: 6 }, (_, i) => v.getInt16(44 + i * 2, true)),
    [-32768, -32768, 0, 32767, 32767, 0],
  )
})
test('PCM resampling preserves duration and DC level across browser sample rates', () => {
  for (const rate of [44100, 48000]) {
    const result = resampleMonoPcm(new Float32Array(rate).fill(0.25), rate)
    assert.equal(result.length, 16000)
    assert.ok(result.every((x) => Math.abs(x - 0.25) < 1e-6))
  }
  assert.throws(() => resampleMonoPcm(new Float32Array(1), 0))
  assert.equal(resampleMonoPcm(new Float32Array(0), 48000).length, 0)
})
