import { useContext, useEffect, useState } from 'react'
import type { RefObject } from 'react'
import { useQuery } from '@tanstack/react-query'
import { fetchModStars, StarsBusyError } from '../../shared/api'
import type { BeatmapMetadata } from '../../shared/types'
import { ModsContext } from './modsContext'

const settleDelay = 300

/** True once the element has stayed on screen, so scrolling past asks for nothing. */
function useSettled(ref: RefObject<HTMLElement | null>, enabled: boolean) {
  const [settled, setSettled] = useState(false)

  useEffect(() => {
    const element = ref.current
    if (!enabled || !element) return
    let timer: number | undefined
    const observer = new IntersectionObserver(([entry]) => {
      window.clearTimeout(timer)
      if (entry.isIntersecting) timer = window.setTimeout(() => setSettled(true), settleDelay)
      else setSettled(false)
    })
    observer.observe(element)
    return () => {
      window.clearTimeout(timer)
      observer.disconnect()
    }
  }, [ref, enabled])

  return enabled && settled
}

export function useModStars(beatmap: BeatmapMetadata, ref: RefObject<HTMLElement | null>) {
  const mods = useContext(ModsContext).join('')
  const visible = useSettled(ref, mods !== '')
  const { data, isError } = useQuery({
    queryKey: ['mod-stars', beatmap.mode, beatmap.beatmap_id, mods],
    queryFn: ({ signal }) => fetchModStars(beatmap.mode, beatmap.beatmap_id, mods, signal),
    enabled: visible,
    staleTime: Infinity,
    gcTime: 60 * 60_000,
    retry: (failures, error) => error instanceof StarsBusyError && failures < 10,
    retryDelay: (attempt) => 1500 + attempt * 500 + Math.random() * 1000,
  })
  return { mods, stars: mods === '' ? beatmap.stars : data ?? null, isError }
}
