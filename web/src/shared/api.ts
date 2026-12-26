import createClient from 'openapi-fetch'
import type { components, paths } from './schema'
import type { Mode, RecommendFilters, RecommendRequest } from './types'

const client = createClient<paths>()
type Schemas = components['schemas']

export class UnavailableBeatmapError extends Error {
  readonly beatmapId: number

  constructor(beatmapId: number) {
    super(`Beatmap ${beatmapId} is unavailable`)
    this.beatmapId = beatmapId
  }
}

export async function recommendBeatmaps(body: RecommendRequest, signal?: AbortSignal): Promise<Schemas['RecommendResponse']> {
  const { data, error, response } = await client.POST('/api/recommend', {
    body: { ...body, mode: undefined },
    signal,
  })
  const unavailable = String((error as { detail?: unknown } | undefined)?.detail ?? '').match(/^beatmap (\d+) is unavailable$/)
  if (response.status === 404 && unavailable) {
    throw new UnavailableBeatmapError(Number(unavailable[1]))
  }
  if (!data) {
    throw new Error(typeof (error as { detail?: unknown })?.detail === 'string' ? String((error as { detail?: unknown })?.detail) : `Request failed with ${response.status}`)
  }

  return data
}

/** The server answers from memory and keeps nothing of the file. */
export async function recommendFile(content: string, topK: number, filters: RecommendFilters, signal?: AbortSignal): Promise<Schemas['FileRecommendResponse']> {
  const { data, error, response } = await client.POST('/api/recommend/file', {
    body: { content, top_k: topK, filters },
    signal,
  })
  if (data) return data
  if (response.status === 429) throw new Error('Too many searches in a row. Wait a moment and try again.')
  if (response.status === 413) throw new Error('This file is too large.')
  if (response.status === 422) {
    const detail = (error as { detail?: unknown } | undefined)?.detail
    throw new Error(detail === 'only std beatmaps are supported' ? 'Only osu!standard maps are supported.' : 'This file couldn’t be read as an osu! map.')
  }
  throw new Error(`Request failed with ${response.status}`)
}

export async function fetchDefaultRecommendations(mode: Mode, signal?: AbortSignal): Promise<Schemas['DefaultRecommendResponse']> {
  const { data, response } = await client.GET('/api/recommend', { signal, params: { query: { mode } } })
  if (!data) {
    throw new Error(`Request failed with ${response.status}`)
  }

  return data
}

/** A random mix of popular maps that pass the filters, for when there is no map to search from. */
export async function fetchRandomRecommendations(mode: Mode, topK: number, filters: RecommendFilters, signal?: AbortSignal): Promise<Schemas['DefaultRecommendResponse']> {
  const { data, response } = await client.POST('/api/recommend/random', { signal, body: { mode, top_k: topK, filters } })
  if (data) return data
  if (response.status === 429) throw new Error('Too many searches in a row. Wait a moment and try again.')
  throw new Error(`Request failed with ${response.status}`)
}

/** The server is catching up with osu!, so the same request can work shortly. */
export class StarsBusyError extends Error {}

export async function fetchModStars(mode: Mode, beatmapId: number, mods: string, signal?: AbortSignal): Promise<number> {
  const { data, response } = await client.GET('/api/stars/{mode}/{beatmap_id}', {
    signal,
    params: { path: { mode, beatmap_id: beatmapId }, query: { mods } },
  })
  if (response.status === 429 || response.status === 503) throw new StarsBusyError('Star ratings are busy')
  if (!data) throw new Error(`Request failed with ${response.status}`)
  return data.stars
}

const SESSION_HINT_COOKIE = 'bobert_logged_in'

function hasSessionHint(): boolean {
  return document.cookie.split('; ').some((cookie) => cookie.startsWith(`${SESSION_HINT_COOKIE}=`))
}

export async function fetchSession(): Promise<Schemas['Session'] | null> {
  if (!hasSessionHint()) return null
  const { data, response } = await client.GET('/api/me')
  if (response.status === 401) {
    document.cookie = `${SESSION_HINT_COOKIE}=; Path=/; Max-Age=0; SameSite=Lax`
    return null
  }
  if (!data) throw new Error(`Request failed with ${response.status}`)
  return data
}

export async function fetchMyGroups(mode: Mode, signal?: AbortSignal): Promise<Schemas['GroupResponse']> {
  const { data, response } = await client.GET('/api/me/groups', { signal, params: { query: { mode } } })
  if (!data) {
    throw new Error(`Request failed with ${response.status}`)
  }

  return data
}

export async function logout(): Promise<void> {
  const { response } = await client.POST('/api/auth/logout')
  if (!response.ok) {
    throw new Error(`Request failed with ${response.status}`)
  }
}
