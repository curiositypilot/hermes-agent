/**
 * One temp root per vitest run, removed at teardown.
 *
 * Tests mkdtemp under os.tmpdir() and not all of them remove what they make:
 * one run of the `electron` project left 54 dirs behind. Workers inherit
 * TMPDIR from this process, so everything a test creates lands here instead.
 *
 * TMPDIR can lie inside a git repo (agent terminals put it under ~/.hermes).
 * A bare temp dir would then resolve to that repo, and the worktree tests
 * switched its branch. The ceiling stops git's search for a repo at the root.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export default function setup(): () => void {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'vitest-'))
  process.env.TMPDIR = root
  process.env.TEMP = root
  process.env.TMP = root
  process.env.GIT_CEILING_DIRECTORIES = [fs.realpathSync(root), process.env.GIT_CEILING_DIRECTORIES]
    .filter(Boolean)
    .join(path.delimiter)

  return () => fs.rmSync(root, { recursive: true, force: true })
}
