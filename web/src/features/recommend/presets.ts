import { recommendSearchSchema } from './filters'
import type { RecommendSearch } from './filters'
import type { Mode } from '../../shared/types'

export type FilterPreset = { name: string; mode: Mode; filters: Partial<RecommendSearch> }

const storageKey = 'bobert_filter_presets'
export const maxPresetName = 40

/** The filters of a search, without the maps, mode or play group it is applied to. */
function pickFilters(search: Partial<RecommendSearch>): Partial<RecommendSearch> {
  const context = ['beatmap', 'mode', 'group']
  return Object.fromEntries(Object.entries(search)
    .filter(([key, value]) => value !== undefined && !context.includes(key))
    .sort(([a], [b]) => a.localeCompare(b)))
}

export function hasFilters(search: RecommendSearch): boolean {
  return Object.keys(pickFilters(search)).length > 0
}

export function matchesPreset(search: RecommendSearch, preset: FilterPreset): boolean {
  return preset.mode === search.mode && JSON.stringify(pickFilters(search)) === JSON.stringify(pickFilters(preset.filters))
}

export function applyPreset(search: RecommendSearch, preset: FilterPreset): RecommendSearch {
  return recommendSearchSchema.parse({ ...preset.filters, beatmap: search.beatmap, mode: search.mode, group: search.group })
}

export function loadPresets(): FilterPreset[] {
  try {
    const stored: unknown = JSON.parse(window.localStorage.getItem(storageKey) ?? '[]')
    if (!Array.isArray(stored)) return []
    return stored.flatMap((entry: Partial<FilterPreset> | null) => {
      if (typeof entry?.name !== 'string' || typeof entry.filters !== 'object' || entry.filters === null) return []
      const parsed = recommendSearchSchema.parse({ ...entry.filters, mode: entry.mode })
      return [{ name: entry.name, mode: parsed.mode, filters: pickFilters(parsed) }]
    })
  } catch {
    return []
  }
}

/** Returns false when the browser refuses to store them, such as in private mode. */
function storePresets(presets: FilterPreset[]): boolean {
  try {
    window.localStorage.setItem(storageKey, JSON.stringify(presets))
    return true
  } catch {
    return false
  }
}

export function savePreset(name: string, search: RecommendSearch): boolean {
  const preset = { name, mode: search.mode, filters: pickFilters(search) }
  const presets = loadPresets()
  const index = presets.findIndex((other) => other.mode === preset.mode && other.name === name)
  return storePresets(index === -1 ? [...presets, preset] : presets.with(index, preset))
}

export function deletePreset(preset: FilterPreset): boolean {
  return storePresets(loadPresets().filter((other) => other.mode !== preset.mode || other.name !== preset.name))
}
