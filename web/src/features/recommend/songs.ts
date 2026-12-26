/** Same ids as in `server/songs.py`, which are those of osu!. */
export const genres = [
  { value: 3, label: 'Anime' },
  { value: 12, label: 'Classical' },
  { value: 10, label: 'Electronic' },
  { value: 13, label: 'Folk' },
  { value: 9, label: 'Hip Hop' },
  { value: 14, label: 'Jazz' },
  { value: 11, label: 'Metal' },
  { value: 7, label: 'Novelty' },
  { value: 5, label: 'Pop' },
  { value: 4, label: 'Rock' },
  { value: 2, label: 'Video Game' },
  { value: 6, label: 'Other' },
  { value: 1, label: 'Unspecified' },
]

export const languages = [
  { value: 4, label: 'Chinese' },
  { value: 2, label: 'English' },
  { value: 7, label: 'French' },
  { value: 8, label: 'German' },
  { value: 11, label: 'Italian' },
  { value: 3, label: 'Japanese' },
  { value: 6, label: 'Korean' },
  { value: 13, label: 'Polish' },
  { value: 12, label: 'Russian' },
  { value: 10, label: 'Spanish' },
  { value: 9, label: 'Swedish' },
  { value: 5, label: 'Instrumental' },
  { value: 14, label: 'Other' },
  { value: 1, label: 'Unspecified' },
]

export const songFlags = [
  { key: 'featuredArtist', label: 'Featured Artist only', short: 'Featured', hint: 'Songs licensed by osu! from its Featured Artists' },
  { key: 'hideExplicit', label: 'Hide explicit', short: 'No explicit', hint: 'Maps marked as explicit' },
  { key: 'hideDmca', label: 'Hide DMCA', short: 'No DMCA', hint: 'Maps that can’t be downloaded from osu! or lost some of their files' },
  { key: 'hideDisallowed', label: 'Hide disallowed', short: 'No disallowed', hint: 'Artists who don’t allow their music in osu!, according to its wiki' },
] as const
