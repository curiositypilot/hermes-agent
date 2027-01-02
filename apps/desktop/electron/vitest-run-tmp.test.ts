import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, test } from 'vitest'

import setup from '../vitest.run-tmp'

import { ensureGitRepo, listBranches, switchBranch } from './git-worktree-ops'

const KEYS = ['TMPDIR', 'TEMP', 'TMP', 'GIT_CEILING_DIRECTORIES'] as const
const IDENT = ['-c', 'user.email=hermes@localhost', '-c', 'user.name=Hermes']

let saved: Record<string, string | undefined>
let outer: string

const git = (cwd: string, ...args: string[]) => execFileSync('git', args, { cwd }).toString().trim()

beforeEach(() => {
  saved = Object.fromEntries(KEYS.map(key => [key, process.env[key]]))
  outer = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-outer-')))
  git(outer, 'init', '-q', '-b', 'trunk')
  git(outer, ...IDENT, 'commit', '-q', '--allow-empty', '-m', 'root')

  // The caller's environment: temp files go inside `outer`, with no ceiling.
  for (const key of ['TMPDIR', 'TEMP', 'TMP']) {
    process.env[key] = outer
  }

  delete process.env.GIT_CEILING_DIRECTORIES
})

afterEach(() => {
  for (const key of KEYS) {
    if (saved[key] === undefined) {
      delete process.env[key]
    } else {
      process.env[key] = saved[key]
    }
  }

  fs.rmSync(outer, { recursive: true, force: true })
})

test('run temp root: git in a temp dir never reaches a repo that encloses TMPDIR', async () => {
  const teardown = setup()

  try {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'plain-'))
    assert.ok(dir.startsWith(outer + path.sep))
    assert.deepEqual(await listBranches(dir, 'git'), [])

    await ensureGitRepo('git', dir)
    git(dir, 'branch', 'feature')
    await switchBranch(dir, 'feature', 'git')

    assert.equal(git(dir, 'branch', '--show-current'), 'feature')
    assert.equal(git(outer, 'branch', '--show-current'), 'trunk')
    assert.equal(git(outer, 'for-each-ref', '--format=%(refname:short)', 'refs/heads'), 'trunk')
  } finally {
    teardown()
  }
})

test('run temp root: a ceiling the caller already set is kept', () => {
  process.env.GIT_CEILING_DIRECTORIES = path.join(outer, 'caller')
  const teardown = setup()

  try {
    assert.deepEqual(process.env.GIT_CEILING_DIRECTORIES!.split(path.delimiter), [
      process.env.TMPDIR,
      path.join(outer, 'caller')
    ])
  } finally {
    teardown()
  }
})
