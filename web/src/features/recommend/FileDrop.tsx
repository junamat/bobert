import { useEffect, useEffectEvent, useState } from 'react'
import { FileArrowDown } from '@phosphor-icons/react'
import styles from './FileDrop.module.css'

const hasFiles = (event: DragEvent) => event.dataTransfer?.types.includes('Files') ?? false

/** Takes a file dropped anywhere in the page. */
export function FileDrop({ onFile }: { onFile: (file: File) => void }) {
  const [dragging, setDragging] = useState(false)
  const handleFile = useEffectEvent(onFile)

  useEffect(() => {
    function dragOver(event: DragEvent) {
      if (!hasFiles(event)) return
      event.preventDefault()
      setDragging(true)
    }
    function dragLeave(event: DragEvent) {
      // Without a related element, the pointer has left the window.
      if (event.relatedTarget === null) setDragging(false)
    }
    function drop(event: DragEvent) {
      if (!hasFiles(event)) return
      event.preventDefault()
      setDragging(false)
      const file = event.dataTransfer?.files[0]
      if (file) handleFile(file)
    }

    window.addEventListener('dragover', dragOver)
    window.addEventListener('dragleave', dragLeave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragover', dragOver)
      window.removeEventListener('dragleave', dragLeave)
      window.removeEventListener('drop', drop)
    }
  }, [])

  if (!dragging) return null
  return (
    <div className={styles['file-drop']} role="status">
      <span><FileArrowDown aria-hidden="true" /> Drop the .osu file to find similar maps</span>
    </div>
  )
}
