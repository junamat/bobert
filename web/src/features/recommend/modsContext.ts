import { createContext } from 'react'
import type { Mod } from '../../shared/mods'

/** Mods applied to the stats shown on every card. They never change the search. */
export const ModsContext = createContext<readonly Mod[]>([])
