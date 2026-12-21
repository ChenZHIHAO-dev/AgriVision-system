/** Check source hygiene in the working tree, or the exact prospective Git index. */
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import MarkdownIt from 'markdown-it'

const source = /\.(?:py|ts|tsx|vue|js|mjs|cjs|ps1|sh|c|cc|cpp|h|hpp)$/i
const forbidden = /_(?:old|bak|copy|v[0-9])/i
const markdown = new MarkdownIt()
const sha = bytes => createHash('sha256').update(bytes).digest('hex')

function git(root, args, encoding = 'utf8') {
  return execFileSync('git', args, { cwd: root, encoding, maxBuffer: 32 * 1024 * 1024 })
}

export function localLinks(text) {
  const links = []
  function visit(tokens) {
    for (const token of tokens) {
      if (token.type === 'link_open') links.push(token.attrGet('href'))
      if (token.type === 'image') links.push(token.attrGet('src'))
      if (token.children) visit(token.children)
    }
  }
  visit(markdown.parse(text, {}))
  return links.filter(Boolean)
}

export function audit(root, { staged = false } = {}) {
  root = path.resolve(root)
  const indexed = git(root, ['ls-files', '--cached', '-z']).split('\0').filter(Boolean)
  const indexedSet = new Set(indexed)
  const candidates = staged
    ? indexed
    : [...new Set([...indexed, ...git(root, ['ls-files', '--others', '--exclude-standard', '-z']).split('\0').filter(Boolean)])]
      .filter(name => fs.existsSync(path.join(root, name)))
  const read = name => staged ? git(root, ['show', `:${name}`], null) : fs.readFileSync(path.join(root, name))
  const config = JSON.parse(read('configs/hygiene.json').toString('utf8'))
  const errors = []
  const frozen = new Set()
  if (config.frozen_manifest) {
    const bytes = read(config.frozen_manifest)
    if (sha(bytes) !== config.frozen_manifest_sha256) errors.push('Frozen source manifest identity changed')
    else {
      const parent = path.posix.dirname(config.frozen_manifest)
      for (const entry of JSON.parse(bytes.toString('utf8')).files) {
        const name = path.posix.join(parent, entry.snapshot)
        try {
          if (sha(read(name)) !== entry.sha256) errors.push(`Frozen source changed: ${name}`)
          else frozen.add(name)
        } catch {
          errors.push(`Frozen source missing: ${name}`)
        }
      }
    }
  }
  for (const name of candidates) {
    if (config.retired_sources.includes(name)) errors.push(`Retired source reintroduced: ${name}`)
    if (source.test(name) && forbidden.test(path.basename(name, path.extname(name))) && !frozen.has(name)) {
      errors.push(`Iteration filename is forbidden: ${name}`)
    }
    if (!name.toLowerCase().endsWith('.md')) continue
    for (const target of localLinks(read(name).toString('utf8'))) {
      const fileUri = /^file:/i.test(target)
      const windowsPath = /^[a-z]:[\\/]/i.test(target)
      if (target.startsWith('#') || target.startsWith('//') || (!fileUri && !windowsPath && /^[a-z][a-z0-9+.-]*:/i.test(target))) continue
      let decoded
      try { decoded = fileUri ? fileURLToPath(target) : decodeURIComponent(target.split(/[?#]/, 1)[0]) }
      catch { errors.push(`${name}: malformed local link ${target}`); continue }
      if (!decoded) continue
      const resolved = fileUri || windowsPath ? path.resolve(decoded) : decoded.startsWith('/')
        ? path.resolve(root, `.${decoded}`) : path.resolve(root, path.dirname(name), decoded)
      const relative = path.relative(root, resolved).split(path.sep).join('/')
      if (path.isAbsolute(relative) || relative === '..' || relative.startsWith('../')) {
        errors.push(`${name}: local link escapes repository: ${target}`)
        continue
      }
      const exists = staged
        ? indexedSet.has(relative) || indexed.some(p => p.startsWith(`${relative}/`))
        : fs.existsSync(resolved)
      if (!exists) errors.push(`${name}: missing local link ${target}`)
    }
  }
  return { mode: staged ? 'index' : 'working-tree', checked: candidates.length, frozen: frozen.size, errors }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
    const pythonIndex = process.argv.indexOf('--python')
    if (process.argv.includes('--install-hook')) {
      const configured = spawnSync('git', ['config', '--get', 'core.hooksPath'], { cwd: root, encoding: 'utf8' })
      if (configured.stdout.trim()) throw new Error('Existing core.hooksPath preserved; integrate the staged check there manually')
      const hook = path.resolve(root, git(root, ['rev-parse', '--git-path', 'hooks/pre-commit']).trim())
      const contents = '#!/bin/sh\nexec node scripts/check-repository.mjs --staged\n'
      if (fs.existsSync(hook) && fs.readFileSync(hook, 'utf8') !== contents) throw new Error('Existing pre-commit hook preserved; integrate the staged check manually')
      fs.mkdirSync(path.dirname(hook), { recursive: true })
      fs.writeFileSync(hook, contents, { mode: 0o755 })
      fs.chmodSync(hook, 0o755)
      console.log('Installed the repository-only staged hygiene hook')
    } else if (pythonIndex >= 0) {
      const tool = process.argv[pythonIndex + 1]
      if (!['ruff', 'vulture'].includes(tool)) throw new Error('Use --python ruff or --python vulture')
      const python = ['.venv/Scripts/python.exe', '.venv/bin/python'].map(p => path.join(root, p)).find(p => fs.existsSync(p)) ?? 'python'
      const args = tool === 'ruff' ? ['-m', 'ruff', 'check', 'ml', 'services', 'scripts', 'tests', '--no-cache'] : ['-m', 'vulture']
      const result = spawnSync(python, args, { cwd: root, stdio: 'inherit' })
      if (result.error) throw result.error
      process.exitCode = result.status ?? 1
    } else {
      const result = audit(root, { staged: process.argv.includes('--staged') })
      for (const error of result.errors) console.error(error)
      console.log(`Repository hygiene: ${result.checked} files, ${result.frozen} frozen sources, ${result.errors.length} errors (${result.mode})`)
      process.exitCode = result.errors.length ? 1 : 0
    }
  } catch (error) {
    console.error(error.message)
    process.exitCode = 1
  }
}
