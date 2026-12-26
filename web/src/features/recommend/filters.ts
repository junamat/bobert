import { z } from 'zod'
import { modes, offeredModes } from '../../shared/types'
import type { RecommendFilters, RecommendRequest } from '../../shared/types'
import { rangeFilters } from './rangeFilters'
import type { RangeParam } from './rangeFilters'
import { genres, languages } from './songs'

export const maxBeatmaps = 10
export const topK = 100
export const maxText = 100
export const statuses = ['ranked', 'loved', 'unranked'] as const

const monthSchema = z.string().regex(/^\d{4}-(0[1-9]|1[0-2])$/).optional().catch(undefined)
const flagSchema = z.literal(true).optional().catch(undefined)
/** Words to look for. The router reads the ones made of digits as a number. */
const textSchema = z.preprocess((value) => typeof value === 'number' ? String(value) : value, z.string().trim().min(1).max(maxText).optional()).catch(undefined)
const numberSchema = z.number().finite().nonnegative().optional().catch(undefined)

/** Ids chosen among some options, in the order of these. */
function idsSchema(options: { value: number }[]) {
  return z.array(z.number())
    .transform((ids) => options.map(({ value }) => value).filter((value) => ids.includes(value)))
    .transform((ids) => ids.length ? ids : undefined)
    .optional()
    .catch(undefined)
}

export const recommendSearchSchema = z.object({
  mode: z.enum(modes).refine((mode) => offeredModes.includes(mode)).catch('std'),
  beatmap: z.preprocess((value) => value === undefined || value === null ? '' : String(value), z.string()).catch(''),
  ...Object.fromEntries(rangeFilters.flatMap((filter) => filter.params.map((param) => [param, numberSchema]))) as Record<RangeParam, typeof numberSchema>,
  status: z.enum(statuses).optional().catch(undefined),
  rankedMapper: flagSchema,
  lovedMapper: flagSchema,
  featuredArtist: flagSchema,
  hideExplicit: flagSchema,
  hideDmca: flagSchema,
  hideDisallowed: flagSchema,
  genres: idsSchema(genres),
  languages: idsSchema(languages),
  title: textSchema,
  artist: textSchema,
  source: textSchema,
  tags: textSchema,
  mods: z.string().regex(/^(EZ|HR|HD|DT|HT|FL)+$/).optional().catch(undefined),
  minDate: monthSchema,
  maxDate: monthSchema,
  // The top plays to start from. 'none' leaves them out.
  group: z.union([z.number().int().nonnegative(), z.literal('none')]).catch(0),
})

export type RecommendSearch = z.infer<typeof recommendSearchSchema>

export const defaultSearch: RecommendSearch = { beatmap: '', mode: 'std', group: 0 }

export function clearFilters(search: RecommendSearch): RecommendSearch {
  return { beatmap: search.beatmap, mode: search.mode, group: search.group }
}

const notFilters = ['beatmap', 'mode', 'group', 'mods']

/** Whether anything narrows the maps down. Mods alone do not. */
export function hasFilters(search: RecommendSearch): boolean {
  return Object.entries(search).some(([name, value]) => value !== undefined && !notFilters.includes(name))
}

/** Mods matter to the search only if there is a stat to filter by. */
export function searchedMods(search: RecommendSearch): string | undefined {
  return rangeFilters.some(({ params }) => params.some((param) => search[param] !== undefined)) ? search.mods : undefined
}

export function buildFilters(search: RecommendSearch): RecommendFilters {
  const filters: RecommendFilters = {
    status: search.status ?? null,
    min_date: search.minDate ?? null,
    max_date: search.maxDate ?? null,
    exclude_same_set: true,
    ranked_mapper: search.rankedMapper ?? false,
    loved_mapper: search.lovedMapper ?? false,
    featured_artist: search.featuredArtist ?? false,
    hide_explicit: search.hideExplicit ?? false,
    hide_unavailable: search.hideDmca ?? false,
    hide_disallowed: search.hideDisallowed ?? false,
    genres: search.genres ?? [],
    languages: search.languages ?? [],
    title: search.title ?? null,
    artist: search.artist ?? null,
    source: search.source ?? null,
    tags: search.tags ?? null,
    mods: searchedMods(search) ?? null,
  }
  for (const { params, api } of rangeFilters) {
    filters[api[0]] = search[params[0]] ?? null
    filters[api[1]] = search[params[1]] ?? null
  }
  return filters
}

export function buildRecommendRequest(search: RecommendSearch, beatmapIds: number[]): RecommendRequest {
  return {
    mode: search.mode,
    beatmap_ids: beatmapIds,
    top_k: topK,
    filters: buildFilters(search),
    distinct: false,
  }
}
