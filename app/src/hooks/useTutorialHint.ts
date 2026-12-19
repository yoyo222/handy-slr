import { useEffect, useState } from 'react';

/** The on-screen hint shown when a camera view opens: visible for `showMs`, then fades out. */
export function useTutorialHint(showMs = 8000, fadeMs = 500) {
  const [visible, setVisible] = useState(true);
  const [fading, setFading] = useState(false);

  useEffect(() => {
    let fadeTimer: ReturnType<typeof setTimeout>;
    const showTimer = setTimeout(() => {
      setFading(true);
      fadeTimer = setTimeout(() => setVisible(false), fadeMs);
    }, showMs);
    return () => {
      clearTimeout(showTimer);
      clearTimeout(fadeTimer);
    };
  }, [showMs, fadeMs]);

  return { visible, fading, dismiss: () => setVisible(false) };
}
