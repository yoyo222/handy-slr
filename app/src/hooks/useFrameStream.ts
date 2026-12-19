import { RefObject, useEffect, useRef } from 'react';
import Webcam from 'react-webcam';

/** While `active`, grabs a JPEG frame from the webcam every `intervalMs` and hands it to `onFrame`. */
export function useFrameStream(
  webcamRef: RefObject<Webcam>,
  active: boolean,
  onFrame: (dataUrl: string) => void,
  intervalMs = 50,
): void {
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

  useEffect(() => {
    if (!active) return;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');

    const timer = setInterval(() => {
      const video = webcamRef.current?.video;
      if (!ctx || !video || !video.videoWidth) return;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      onFrameRef.current(canvas.toDataURL('image/jpeg'));
    }, intervalMs);

    return () => clearInterval(timer);
  }, [active, webcamRef, intervalMs]);
}
