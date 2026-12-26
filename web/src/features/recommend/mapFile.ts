/** A .osu file to search from. It lives in this tab only, never in the URL or storage. */
export type MapFile = {
  key: string
  name: string
  read: () => Promise<string>
}

const maxBytes = 2 * 1024 * 1024
let count = 0

export function openMapFile(file: File): MapFile {
  const problem = /\.osz$/i.test(file.name)
    ? 'This is a full .osz mapset. Extract it and use the .osu file of one difficulty.'
    : !/\.osu$/i.test(file.name)
      ? 'Only .osu files can be searched.'
      : file.size > maxBytes ? 'This file is too large.' : null
  // Read now, so saving the map in the editor later doesn't break the search.
  const content = problem === null ? file.text() : null
  content?.catch(() => undefined)
  count += 1
  return {
    key: `${count}`,
    name: file.name,
    read: async () => {
      if (content === null) throw new Error(problem!)
      return content
    },
  }
}
