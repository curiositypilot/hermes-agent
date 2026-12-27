/**
 * Temp homes for the local-gateway suites that bind real AF_UNIX control sockets.
 *
 * sun_path is 104 bytes on macOS (108 on Linux). There os.tmpdir() is
 * /var/folders/xx/<28 chars>/T (~49 chars, /private/var/... once realpath'd),
 * and vitest.run-tmp.ts nests a vitest-XXXXXX root under it, so
 * `<home>/gateway.sock` and `<runtime>/hermes-gw-<16 hex>/control.sock` overflow.
 * On darwin the base is /tmp (/private/tmp); never the user's home. On Linux it is
 * /tmp only when TMPDIR is too deep for the longer of the two (Hermes agent
 * terminals export TMPDIR=~/.hermes/cache/scratch).
 */

import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

/** sun_path on Linux, less the trailing NUL. */
const LINUX_SOCKET_PATH_MAX = 107

/** Whether the longest socket path a suite binds under `<base>/<prefix>XXXXXX` fits on Linux. */
function fitsLinuxSocketPath(base: string, prefix: string): boolean {
  const longest = path.join(base, `${prefix}XXXXXX`, `hermes-gw-${'0'.repeat(16)}`, 'control.sock')

  return Buffer.byteLength(longest) <= LINUX_SOCKET_PATH_MAX
}

/** Canonical (realpath'd: the gateway canonicalises profile_id) temp dir with a short prefix. */
export async function shortSocketTmpDir(prefix: string): Promise<string> {
  const platform = os.platform()
  const tmpdir = await fs.realpath(os.tmpdir())
  const tooLong = platform === 'darwin' || (platform === 'linux' && !fitsLinuxSocketPath(tmpdir, prefix))
  // no-tmp: ok — AF_UNIX sun_path is 104 bytes (macOS) / 108 (Linux); os.tmpdir() is too long for the socket.
  const base = tooLong ? '/tmp' : tmpdir

  return fs.realpath(await fs.mkdtemp(path.join(base, prefix)))
}
