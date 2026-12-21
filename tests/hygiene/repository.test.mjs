import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { audit, localLinks } from '../../scripts/check-repository.mjs'

function fixture(run) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'agrivision-hygiene-'))
  try {
    const git = args => execFileSync('git', args, { cwd: root, stdio: 'pipe' })
    const write = (name, text) => {
      fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true })
      fs.writeFileSync(path.join(root, name), text)
    }
    git(['init', '--quiet'])
    write('configs/hygiene.json', JSON.stringify({ retired_sources: ['scripts/retired.py'] }))
    git(['add', 'configs/hygiene.json'])
    run({ root, git, write })
  } finally {
    assert.equal(path.dirname(path.resolve(root)), path.resolve(os.tmpdir()))
    assert(path.basename(root).startsWith('agrivision-hygiene-'))
    fs.rmSync(root, { recursive: true, force: true })
  }
}

test('Markdown links include references and images but exclude fenced examples', () => {
  const text = '[guide][ref]\n\n[ref]: <docs/a b.md#section>\n\n![photo](image.png)\n\n```md\n[x](absent.md)\n```'
  assert.deepEqual(localLinks(text), ['docs/a%20b.md#section', 'image.png'])
})

test('iteration source names and retired entries fail while harmless documentation versions remain allowed', () => fixture(({ root, write }) => {
  write('scripts/helper_v2.py', '')
  write('scripts/retired.py', '')
  write('notes_v2.md', '')
  const errors = audit(root).errors
  assert.equal(errors.length, 2)
  assert(errors.some(e => e.includes('helper_v2.py')))
  assert(errors.some(e => e.includes('Retired source')))
}))

test('staged Markdown is checked against staged files, including a staged deletion', () => fixture(({ root, write, git }) => {
  write('README.md', '[target](target.md)')
  write('target.md', 'target')
  git(['add', 'README.md', 'target.md'])
  write('README.md', '[uncommitted](missing.md)')
  assert.equal(audit(root, { staged: true }).errors.length, 0)
  git(['rm', '--cached', '--force', 'target.md'])
  assert.equal(audit(root, { staged: true }).errors.length, 1)
}))

test('deleting a target also checks unchanged Markdown in the prospective index', () => fixture(({ root, write, git }) => {
  write('README.md', '[target](target.md)')
  write('target.md', 'target')
  git(['add', 'README.md', 'target.md'])
  git(['-c', 'user.name=Hygiene fixture', '-c', 'user.email=hygiene@example.invalid', 'commit', '--quiet', '--no-verify', '-m', 'fixture'])
  git(['rm', '--cached', '--force', 'target.md'])
  assert(audit(root, { staged: true }).errors.some(error => error.includes('missing local link target.md')))
}))

test('missing, malformed and escaping local paths fail; external URLs and anchors do not', () => fixture(({ root, write }) => {
  write('README.md', '[missing](none.md)\n[escape](../outside.md)\n[bad](bad%Q1.md)\n[web](https://example.org/a)\n[anchor](#x)')
  assert.equal(audit(root).errors.length, 3)
}))

test('only exact immutable snapshots bypass the old-version filename rule', () => fixture(({ root, write }) => {
  const sha = text => createHash('sha256').update(text).digest('hex')
  const bytes = 'pass\n'
  const manifest = JSON.stringify({ files: [{ snapshot: 'tool_v2.py', sha256: sha(bytes) }] })
  write('snapshots/tool_v2.py', bytes)
  write('snapshots/manifest.json', manifest)
  write('configs/hygiene.json', JSON.stringify({ retired_sources: [], frozen_manifest: 'snapshots/manifest.json', frozen_manifest_sha256: sha(manifest) }))
  assert.equal(audit(root).errors.length, 0)
  write('snapshots/tool_v2.py', 'different\n')
  assert(audit(root).errors.some(error => error.includes('Frozen source changed')))
}))
