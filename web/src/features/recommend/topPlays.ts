const storageKey = 'bobert_without_top_plays'

/** Whether the visitor left their top plays out the last time they chose. */
export function leavesTopPlaysOut(): boolean {
  try {
    return window.localStorage.getItem(storageKey) !== null
  } catch {
    return false
  }
}

/** Does nothing when the browser refuses to store it, such as in private mode. */
export function rememberTopPlays(leftOut: boolean): void {
  try {
    if (leftOut) window.localStorage.setItem(storageKey, '1')
    else window.localStorage.removeItem(storageKey)
  } catch {
    // The choice still lasts while the page is open.
  }
}
