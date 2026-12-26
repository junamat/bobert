import type { components } from './schema'

export type BeatmapMetadata = components['schemas']['BeatmapSummary'] | components['schemas']['ScoredBeatmapSummary']

export type FileSource = components['schemas']['FileSource']

export type RecommendRequest = components['schemas']['RecommendRequest']
export type RecommendFilters = components['schemas']['RecommendFilters']

export const modes = ['std', 'taiko', 'catch', 'mania'] as const
export type Mode = typeof modes[number]
// Modes the site offers; keep in step with BOBERT_MODES on the server.
export const offeredModes: readonly Mode[] = ['std']
export const modeLabels: Record<Mode, string> = { std: 'osu!', taiko: 'taiko', catch: 'catch', mania: 'mania' }
