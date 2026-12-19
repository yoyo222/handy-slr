import { useCallback, useRef, useState } from 'react';
import { SignFolder, VideoChunk, useServerMessage, useSocket } from '../socket';

const isChunk = (value: unknown): value is VideoChunk =>
  typeof value === 'object' && value !== null && 'folder' in value && 'filename' in value;

/**
 * The user's registered signs. On request the server sends the descriptions,
 * then the number of videos, then every video as base64 chunks ending in a null chunk.
 */
export function useSignLibrary() {
  const { send } = useSocket();
  const [folders, setFolders] = useState<SignFolder[]>([]);
  const [isReady, setIsReady] = useState(false);
  const pending = useRef(new Map<string, string[]>());
  const remaining = useRef(-1);

  const request = useCallback(() => send('send_descriptions'), [send]);

  const addVideo = (folder: string, name: string, video: string) =>
    setFolders((prev) => {
      const existing = prev.find((f) => f.name === folder);
      if (!existing) return [...prev, { name: folder, description: '', files: [{ name, video }] }];
      const files = existing.files.some((f) => f.name === name)
        ? existing.files.map((f) => (f.name === name ? { name, video } : f))
        : [...existing.files, { name, video }];
      return prev.map((f) => (f === existing ? { ...f, files } : f));
    });

  useServerMessage('send_descriptions', (result) => {
    const descriptions = result as Record<string, string>;
    setFolders((prev) =>
      Object.entries(descriptions).map(([name, description]) => ({
        name,
        description,
        files: prev.find((f) => f.name === name)?.files ?? [],
      })),
    );
    send('send_files');
  });

  const onVideoMessage = (result: unknown) => {
    if (result === 'NONE') {
      setIsReady(true);
    } else if (typeof result === 'number') {
      remaining.current = result;
    } else if (isChunk(result)) {
      const key = `${result.folder}/${result.filename}`;
      if (result.chunk !== null) {
        pending.current.set(key, [...(pending.current.get(key) ?? []), result.chunk]);
        return;
      }
      addVideo(result.folder, result.filename, (pending.current.get(key) ?? []).join(''));
      pending.current.delete(key);
      if (remaining.current > 0) remaining.current -= 1;
      if (remaining.current <= 0) setIsReady(true);
    }
  };
  useServerMessage('send_files', onVideoMessage);
  useServerMessage('stop_recording', onVideoMessage);

  return { folders, setFolders, isReady, request };
}
