import { STATUSBAR_AREAS } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { getApiRequestConnection } from '@/api/client'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { invalidateProfileScopedQueries, queryClient } from '@/lib/query-client'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { setConnection } from '@/store/session'

import { $boardSlug, boardKey, statsKey } from '../plugins/kanban/api'
import plugin from '../plugins/kanban/plugin'

import { createPluginContext } from './plugin'
import { registry } from './registry'

// The notifier makes its own REST reads; these cases isolate the badge.
vi.mock('../plugins/kanban/completion-notify', () => ({
  bindCompletionNotify: vi.fn(),
  onKanbanEventsFrame: vi.fn(async () => false)
}))

const disposers: Array<() => void> = []
const defaults = queryClient.getDefaultOptions()
const opsPath = '/api/plugins/kanban/stats?board=ops'
const shipPath = '/api/plugins/kanban/stats?board=ship'

function publishDescriptor(connectionId: string) {
  const connection: HermesConnection = {
    connectionId,
    mode: 'remote',
    baseUrl: 'http://fixture.invalid',
    wsUrl: 'ws://fixture.invalid',
    token: '',
    logs: [],
    isFullscreen: false,
    nativeOverlayWidth: 0,
    windowButtonPosition: null
  }

  setConnection(connection)
}

function mountBadge(failFirst = false) {
  setPrimaryGatewayConnectionId('A', 'remote')
  publishDescriptor('A')

  // Seed the socket's resume cursors so it doesn't need a board snapshot.
  for (const [connectionId, slug] of [['A', 'ops'], ['A', 'ship'], ['B', 'ops']]) {
    queryClient.setQueryData(boardKey(connectionId, slug, false), { latest_event_id: 1 })
  }

  const calls: Array<[HermesApiRequest['connectionId'], string]> = []
  vi.stubGlobal('hermesDesktop', {
    api: async ({ connectionId, path }: HermesApiRequest) => {
      calls.push([connectionId, path])

      if (failFirst && calls.length === 1) {
        throw new Error('offline')
      }

      return { by_status: { ready: connectionId === 'B' || path === shipPath ? 7 : 2 } }
    }
  })

  const ctx = createPluginContext('kanban', dispose => disposers.push(dispose))

  for (const key of ['boardSlug.A', 'boardSlug.B']) {
    ctx.storage.set(key, 'ops')
    disposers.push(() => ctx.storage.remove(key))
  }

  plugin.register({ ...ctx, socket: vi.fn(() => vi.fn()) })
  const Badge = registry.getArea(STATUSBAR_AREAS.right).find(c => c.id === 'kanban:count')?.render

  if (!Badge) {
    throw new Error('Kanban badge not registered')
  }

  render(
    <QueryClientProvider client={queryClient}>
      <Badge />
    </QueryClientProvider>
  )

  return calls
}

afterEach(() => {
  cleanup()
  disposers.splice(0).reverse().forEach(dispose => dispose())
  queryClient.clear()
  queryClient.setDefaultOptions(defaults)
  setPrimaryGatewayConnectionId(null)
  setConnection(null)
  $boardSlug.set('')
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it('keeps an outgoing badge refetch on its own board until React switches keys', async () => {
  const calls = mountBadge()
  await screen.findByRole('button', { name: '2' })
  expect(calls).toEqual([['A', opsPath]])

  // The selection changes before React can replace the old query observer.
  act(() => {
    $boardSlug.set('ship')
    invalidateProfileScopedQueries()
  })

  await screen.findByRole('button', { name: '7' })
  expect(calls).toEqual([['A', opsPath], ['A', opsPath], ['A', shipPath]])
  expect(queryClient.getQueryData(statsKey('A', 'ops'))).toEqual({ by_status: { ready: 2 } })
})

it('does not dispatch an old badge retry after the gateway route changes', async () => {
  vi.useFakeTimers()
  queryClient.setDefaultOptions({ queries: { ...defaults.queries, retry: 1, retryDelay: 100 } })
  const calls = mountBadge(true)
  const oldKey = statsKey('A', 'ops')
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
  expect(queryClient.getQueryState(oldKey)?.fetchFailureCount).toBe(1)

  // Publish the request route first; the mounted observer still belongs to A.
  setPrimaryGatewayConnectionId('B', 'remote')
  expect(getApiRequestConnection()).toBe('B')
  invalidateProfileScopedQueries()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(100)
  })
  expect(calls).toEqual([['A', opsPath]])
  expect(queryClient.getQueryData(oldKey)).toBeUndefined()

  await act(async () => {
    publishDescriptor('B')
    await vi.advanceTimersByTimeAsync(0)
  })
  expect(calls).toEqual([['A', opsPath], ['B', opsPath]])
  expect(queryClient.getQueryData(statsKey('B', 'ops'))).toEqual({ by_status: { ready: 7 } })
})
