import { useState } from 'react'
import type { ReactNode } from 'react'
import { FilmSlate, Hash, MicrophoneStage, MusicNotes, TextT, Translate, VinylRecord } from '@phosphor-icons/react'
import { FilterPopover } from './FilterPopover'
import { maxText } from './filters'
import type { RecommendSearch } from './filters'
import { genres, languages, songFlags } from './songs'
import formStyles from './RecommendForm.module.css'
import extraStyles from './ExtraControls.module.css'
import styles from './SongFilters.module.css'

const textFilters = [
  {
    key: 'title',
    label: 'Title',
    mark: <TextT />,
    placeholder: 'night of nights',
    hint: 'Songs with all of these words in the title, romanised or original. Use quotes for phrases, “tv size”, and a minus to leave words out, -remix.',
  },
  {
    key: 'artist',
    label: 'Artist',
    mark: <MicrophoneStage />,
    placeholder: 'camellia',
    hint: 'Songs with all of these words in the artist, romanised or original. Use quotes for phrases, “hatsune miku”, and a minus to leave words out, -cover.',
  },
  {
    key: 'source',
    label: 'Source',
    mark: <FilmSlate />,
    placeholder: 'blue archive',
    hint: 'Songs from this game, anime or other work. Use quotes for phrases, “blue archive”, and a minus to leave words out, -movie.',
  },
  {
    key: 'tags',
    label: 'Tags',
    mark: <Hash />,
    placeholder: 'touhou instrumental',
    hint: 'Maps with all of these tags. Use quotes for phrases, “drum and bass”, and a minus to leave tags out, -remix.',
  },
] as const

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
      {textFilters.map(({ key, ...filter }) => (
        <TextFilter
          key={`${key}:${search[key] ?? ''}`}
          filterKey={key}
          {...filter}
          value={search[key]}
          onValueCommit={(value) => onFiltersChange({ ...search, [key]: value })}
        />
      ))}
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

type TextFilterProps = {
  filterKey: string
  label: string
  mark: ReactNode
  placeholder: string
  hint: string
  value: string | undefined
  onValueCommit: (value: string | undefined) => void
}

function TextFilter({ filterKey, label, mark, placeholder, hint, value, onValueCommit }: TextFilterProps) {
  const [open, setOpen] = useState(false)
  const [draft, setDraft] = useState(value ?? '')

  function commit() {
    const text = draft.trim() || undefined
    if (text !== value) onValueCommit(text)
  }

  return (
    <div className={extraStyles['control']}>
      <FilterPopover
        filterKey={filterKey}
        label={label}
        mark={mark}
        display={value ?? label}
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
          className={`${formStyles['range-input']} ${styles['text-input']}`}
          value={draft}
          maxLength={maxText}
          placeholder={placeholder}
          aria-label={label}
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
          {hint}
        </p>
      </FilterPopover>
    </div>
  )
}
