import type { BeatmapMetadata, Mode } from './types'

export const mods = ['EZ', 'HR', 'HD', 'DT', 'HT', 'FL'] as const
export type Mod = typeof mods[number]

export const modNames: Record<Mod, string> = {
  EZ: 'Easy',
  HR: 'Hard Rock',
  HD: 'Hidden',
  DT: 'Double Time / Nightcore',
  HT: 'Half Time',
  FL: 'Flashlight',
}

const exclusive: Partial<Record<Mod, Mod>> = { EZ: 'HR', HR: 'EZ', DT: 'HT', HT: 'DT' }

export function parseMods(value: string | undefined): Mod[] {
  const selected = new Set(value?.match(/../g))
  return mods.filter((mod) => selected.has(mod) && !(exclusive[mod] && selected.has(exclusive[mod]) && mods.indexOf(mod) > mods.indexOf(exclusive[mod])))
}

export function toggleMod(value: string | undefined, mod: Mod): string | undefined {
  const selected = parseMods(value)
  const next = selected.includes(mod)
    ? selected.filter((other) => other !== mod)
    : mods.filter((other) => other === mod || (selected.includes(other) && other !== exclusive[mod]))
  return next.join('') || undefined
}

function scaleWindow(value: number, rate: number, base: number, step: number) {
  return (base - (base - step * value) / rate) / step
}

function scaleApproachRate(value: number, rate: number) {
  const preempt = (value < 5 ? 1200 + 120 * (5 - value) : 1200 - 150 * (value - 5)) / rate
  return preempt > 1200 ? 5 - (preempt - 1200) / 120 : 5 + (1200 - preempt) / 150
}

function scaleOverallDifficulty(value: number, rate: number, mode: Mode) {
  if (mode === 'std') return scaleWindow(value, rate, 80, 6)
  if (mode === 'taiko') return scaleWindow(value, rate, 50, 3)
  return value
}

/** Everything but the star rating, which only osu! can recalculate. */
export function applyMods<T extends BeatmapMetadata>(beatmap: T, selected: readonly Mod[]): T {
  if (!selected.length) return beatmap
  const rate = selected.includes('DT') ? 1.5 : selected.includes('HT') ? 0.75 : 1
  const scale = (value: number | null, hardRock: number) => {
    if (value === null) return null
    if (selected.includes('HR')) return Math.min(value * hardRock, 10)
    return selected.includes('EZ') ? value * 0.5 : value
  }
  const ar = scale(beatmap.ar, 1.4)
  const od = scale(beatmap.accuracy, 1.4)
  return {
    ...beatmap,
    ar: ar === null || rate === 1 ? ar : scaleApproachRate(ar, rate),
    cs: beatmap.mode === 'mania' ? beatmap.cs : scale(beatmap.cs, 1.3),
    accuracy: od === null || rate === 1 ? od : scaleOverallDifficulty(od, rate, beatmap.mode),
    drain: scale(beatmap.drain, 1.4),
    bpm: beatmap.bpm === null ? null : beatmap.bpm * rate,
    total_length: beatmap.total_length === null ? null : beatmap.total_length / rate,
  }
}
