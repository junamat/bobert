import { useState } from 'react'
import type { ReactNode } from 'react'
import { Hash, MusicNotes, Translate, VinylRecord } from '@phosphor-icons/react'
import { FilterPopover } from './FilterPopover'
import { maxTags } from './filters'
import type { RecommendSearch } from './filters'
import { genres, languages, songFlags } from './songs'
import formStyles from './RecommendForm.module.css'
import extraStyles from './ExtraControls.module.css'
import styles from './SongFilters.module.css'

type SongFiltersProps = {
  search: RecommendSearch
  onFiltersChange: (search: RecommendSearch) => void
}

export function SongFilters({ search, onFiltersChange }: SongFiltersProps) {
  const flags = songFlags.filter(({ key }) => search[key])

  return (
    <div className={styles['song-filters']}>
      <OptionsFilter
        filterKey="song"
        label="Song"
        mark={<MusicNotes />}
        options={songFlags.map(({ key, ...option }) => ({ value: key, ...option }))}
        selected={flags.map(({ key }) => key)}
        onSelect={(keys) => onFiltersChange({
          ...search,
          ...Object.fromEntries(songFlags.map(({ key }) => [key, keys.includes(key) || undefined])),
        })}
      />
      <OptionsFilter
        filterKey="genre"
        label="Genre"
        mark={<VinylRecord />}
        options={genres}
        selected={search.genres ?? []}
        onSelect={(selected) => onFiltersChange({ ...search, genres: selected.length ? selected : undefined })}
      />
      <OptionsFilter
        filterKey="language"
        label="Language"
        mark={<Translate />}
        options={languages}
        selected={search.languages ?? []}
        onSelect={(selected) => onFiltersChange({ ...search, languages: selected.length ? selected : undefined })}
      />
      <TagsFilter key={search.tags} value={search.tags} onValueCommit={(tags) => onFiltersChange({ ...search, tags })} />
    </div>
  )
}

type OptionsFilterProps<Value> = {
  filterKey: string
  label: string
  mark: ReactNode
  options: readonly { value: Value; label: string; short?: string; hint?: string }[]
  selected: Value[]
  onSelect: (selected: Value[]) => void
}

function OptionsFilter<Value extends string | number>({ filterKey, label, mark, options, selected, onSelect }: OptionsFilterProps<Value>) {
  const [open, setOpen] = useState(false)
  const active = options.filter(({ value }) => selected.includes(value))
  const first = active[0]?.short ?? active[0]?.label ?? label
  const wide = options.length > 6

  return (
    <div className={extraStyles['control']}>
      <FilterPopover
        filterKey={filterKey}
        label={label}
        mark={mark}
        display={active.length > 1 ? `${first} +${active.length - 1}` : first}
        active={active.length > 0}
        open={open}
        onOpenChange={setOpen}
        onClear={() => onSelect([])}
        popupClassName={styles[wide ? 'wide-popover' : 'popover']}
      >
        <div className={styles['options']} data-wide={wide || undefined} role="group" aria-label={label}>
          {options.map(({ value, label: name, hint }) => (
            <button
              key={value}
              className={formStyles['status-option']}
              type="button"
              aria-pressed={selected.includes(value)}
              title={hint}
              onClick={() => onSelect(options
                .map((option) => option.value)
                .filter((other) => (other === value) !== selected.includes(other)))}
            >
              {name}
            </button>
          ))}
        </div>
      </FilterPopover>
    </div>
  )
}

function TagsFilter({ value, onValueCommit }: { value: string | undefined; onValueCommit: (tags: string | undefined) => void }) {
  const [open, setOpen] = useState(false)
  const [draft, setDraft] = useState(value ?? '')

  function commit() {
    const tags = draft.trim() || undefined
    if (tags !== value) onValueCommit(tags)
  }

  return (
    <div className={extraStyles['control']}>
      <FilterPopover
        filterKey="tags"
        label="Tags"
        mark={<Hash />}
        display={value ?? 'Tags'}
        active={value !== undefined}
        open={open}
        onOpenChange={(next) => {
          setOpen(next)
          if (!next) commit()
        }}
        onClear={() => onValueCommit(undefined)}
        popupClassName={styles['wide-popover']}
      >
        <input
          className={`${formStyles['range-input']} ${styles['tags-input']}`}
          value={draft}
          maxLength={maxTags}
          placeholder="touhou instrumental"
          aria-label="Tags"
          autoFocus
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              event.preventDefault()
              commit()
              setOpen(false)
            }
          }}
        />
        <p className={extraStyles['preset-hint']}>
          Maps with all of these tags. Use quotes for phrases, “drum and bass”, and a minus to leave tags out, -remix.
        </p>
      </FilterPopover>
    </div>
  )
}
