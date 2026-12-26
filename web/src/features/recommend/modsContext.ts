import { createContext } from 'react'
import type { Mod } from '../../shared/mods'

/** Mods applied to the stats shown on every card. Stat filters apply to them too. */
export const ModsContext = createContext<readonly Mod[]>([])
