import { useRef, useState } from 'react'
import { BookmarkSimple, FileArrowUp, Trash, UserCircle } from '@phosphor-icons/react'
import { modNames, mods, parseMods, toggleMod } from '../../shared/mods'
import { FilterPopover } from './FilterPopover'
import type { RecommendSearch } from './filters'
import { applyPreset, deletePreset, hasFilters, loadPresets, matchesPreset, maxPresetName, savePreset } from './presets'
import type { FilterPreset } from './presets'
import formStyles from './RecommendForm.module.css'
import styles from './ExtraControls.module.css'

type ExtraControlsProps = {
  search: RecommendSearch
  onFiltersChange: (search: RecommendSearch) => void
  onModsChange: (mods: string | undefined) => void
  onReset: () => void
  onFile: (file: File) => void
}

export function ExtraControls({ search, onFiltersChange, onModsChange, onReset, onFile }: ExtraControlsProps) {
  return (
    <div className={styles['extra-controls']}>
      <PresetMenu search={search} onApply={onFiltersChange} onClear={onReset} />
      <MapperFilter search={search} onFiltersChange={onFiltersChange} />
      <FileButton onFile={onFile} />
      <ModToggles value={search.mods} onValueCommit={onModsChange} />
    </div>
  )
}

function FileButton({ onFile }: { onFile: (file: File) => void }) {
  const input = useRef<HTMLInputElement>(null)

  return (
    <>
      <button className={styles['file-button']} type="button" title="Search from a .osu file. It isn’t saved." onClick={() => input.current?.click()}>
        <FileArrowUp aria-hidden="true" />
        Open .osu
      </button>
      <input
        ref={input}
        type="file"
        accept=".osu"
        hidden
        aria-label="Search from a .osu file"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (file) onFile(file)
        }}
      />
    </>
  )
}

function ModToggles({ value, onValueCommit }: { value: string | undefined; onValueCommit: (mods: string | undefined) => void }) {
  const selected = parseMods(value)

  return (
    <div className={styles['mods']} role="group" aria-label="Mods" title="Shows the stats of the maps with these mods, and filters by them">
      <span className={styles['mods-label']} aria-hidden="true">Mods</span>
      {mods.map((mod) => (
        <button
          key={mod}
          className={styles['mod']}
          type="button"
          aria-pressed={selected.includes(mod)}
          aria-label={modNames[mod]}
          onClick={() => onValueCommit(toggleMod(value, mod))}
        >
          {mod}
        </button>
      ))}
    </div>
  )
}

const mapperOptions = [
  { key: 'rankedMapper', status: 'ranked', label: 'Ranked mapper', hint: 'Mappers with at least one ranked map' },
  { key: 'lovedMapper', status: 'loved', label: 'Loved mapper', hint: 'Mappers with at least one loved map' },
] as const

function MapperFilter({ search, onFiltersChange }: Pick<ExtraControlsProps, 'search' | 'onFiltersChange'>) {
  const [open, setOpen] = useState(false)
  const active = mapperOptions.filter(({ key }) => search[key])

  return (
    <div className={styles['control']}>
      <FilterPopover
        filterKey="mapper"
        label="Mapper"
        mark={<UserCircle />}
        display={active.length === 2 ? 'Ranked + loved' : active[0]?.label ?? 'Mapper'}
        active={active.length > 0}
        open={open}
        onOpenChange={setOpen}
        onClear={() => onFiltersChange({ ...search, rankedMapper: undefined, lovedMapper: undefined })}
        popupClassName={formStyles['status-popover']}
      >
        <div className={formStyles['status-options']} role="group" aria-label="Mapper">
          {mapperOptions.map(({ key, status, label, hint }) => (
            <button
              key={key}
              className={formStyles['status-option']}
              type="button"
              data-status={status}
              aria-pressed={Boolean(search[key])}
              title={hint}
              onClick={() => onFiltersChange({ ...search, [key]: search[key] ? undefined : true })}
            >
              {label}
            </button>
          ))}
        </div>
      </FilterPopover>
    </div>
  )
}

type PresetMenuProps = {
  search: RecommendSearch
  onApply: (search: RecommendSearch) => void
  onClear: () => void
}

function PresetMenu({ search, onApply, onClear }: PresetMenuProps) {
  const [open, setOpen] = useState(false)
  const [presets, setPresets] = useState(loadPresets)
  const [name, setName] = useState('')
  const [failed, setFailed] = useState(false)
  const own = presets.filter((preset) => preset.mode === search.mode)
  const current = own.find((preset) => matchesPreset(search, preset))
  const trimmed = name.trim()
  const canSave = trimmed !== '' && hasFilters(search)

  function store(change: () => boolean) {
    setFailed(!change())
    setPresets(loadPresets())
  }

  function save() {
    if (!canSave) return
    store(() => savePreset(trimmed, search))
    setName('')
  }

  function apply(preset: FilterPreset) {
    onApply(applyPreset(search, preset))
    setOpen(false)
  }

  return (
    <div className={styles['control']}>
      <FilterPopover
        filterKey="presets"
        label="Saved filters"
        mark={<BookmarkSimple weight={current ? 'fill' : 'regular'} />}
        display={current?.name ?? 'Saved filters'}
        active={current !== undefined}
        open={open}
        onOpenChange={(next) => {
          setOpen(next)
          if (next) {
            setFailed(false)
            setPresets(loadPresets())
          }
        }}
        onClear={onClear}
        popupClassName={styles['preset-popover']}
      >
        {own.length ? (
          <ul className={styles['preset-list']}>
            {own.map((preset) => (
              <li key={preset.name}>
                <button className={styles['preset']} type="button" aria-pressed={preset === current} onClick={() => apply(preset)}>
                  {preset.name}
                </button>
                <button className={styles['preset-delete']} type="button" aria-label={`Delete ${preset.name}`} title="Delete" onClick={() => store(() => deletePreset(preset))}>
                  <Trash />
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className={styles['preset-hint']}>No saved filters for this mode yet.</p>
        )}
        <div className={styles['preset-save']}>
          <input
            className={formStyles['range-input']}
            value={name}
            maxLength={maxPresetName}
            placeholder="Name"
            aria-label="Name for the current filters"
            onChange={(event) => setName(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                save()
              }
            }}
          />
          <button className={styles['preset-submit']} type="button" disabled={!canSave} onClick={save}>
            {own.some((preset) => preset.name === trimmed) ? 'Overwrite' : 'Save'}
          </button>
        </div>
        {failed ? (
          <p className={styles['preset-hint']} role="alert">Your browser didn’t allow saving.</p>
        ) : hasFilters(search) ? null : (
          <p className={styles['preset-hint']}>Set some filters to save them.</p>
        )}
      </FilterPopover>
    </div>
  )
}
