import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';

export const SERVER_URL = 'ws://localhost:8765';
const RECONNECT_MS = 5000;

export interface ServerMessage {
  function?: string;
  result?: unknown;
  error?: string;
}

export interface VideoFile {
  name: string;
  video: string;
}

export interface SignFolder {
  name: string;
  description: string;
  files: VideoFile[];
}

export interface VideoChunk {
  folder: string;
  filename: string;
  chunk: string | null;
}

export interface TranslateResult {
  hands: [boolean, boolean];
  sentence?: string;
}

interface Payload {
  args?: unknown[];
  kwargs?: Record<string, unknown>;
}

type Listener = (message: ServerMessage) => void;

interface SocketApi {
  isConnected: boolean;
  send: (fn: string, payload?: Payload) => void;
  subscribe: (listener: Listener) => () => void;
}

const SocketContext = createContext<SocketApi | null>(null);

/**
 * Owns the websocket connection and reconnects every few seconds when it drops.
 * Messages are pushed to subscribers one by one instead of through React state,
 * so bursts (e.g. streamed video chunks) are never coalesced into one render.
 */
export const SocketProvider: React.FC<{ url?: string; children: React.ReactNode }> = ({
  url = SERVER_URL,
  children,
}) => {
  const socketRef = useRef<WebSocket | null>(null);
  const listeners = useRef(new Set<Listener>());
  const [isConnected, setIsConnected] = useState(false);

  useEffect(() => {
    const connect = () => {
      const socket = new WebSocket(url);
      socketRef.current = socket;
      socket.onopen = () => setIsConnected(true);
      socket.onclose = () => setIsConnected(false);
      socket.onerror = () => setIsConnected(false);
      socket.onmessage = (event) => {
        let message: ServerMessage;
        try {
          message = JSON.parse(event.data);
        } catch {
          console.error('Invalid JSON from server');
          return;
        }
        if (message.error) console.warn(`Server error (${message.function ?? 'unknown'}): ${message.error}`);
        listeners.current.forEach((listener) => listener(message));
      };
    };

    connect();
    const timer = setInterval(() => {
      if (socketRef.current?.readyState !== WebSocket.OPEN && socketRef.current?.readyState !== WebSocket.CONNECTING) {
        connect();
      }
    }, RECONNECT_MS);

    return () => {
      clearInterval(timer);
      socketRef.current?.close();
    };
  }, [url]);

  const send = useCallback((fn: string, payload: Payload = {}) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ function: fn, ...payload }));
    }
  }, []);

  const subscribe = useCallback((listener: Listener) => {
    listeners.current.add(listener);
    return () => {
      listeners.current.delete(listener);
    };
  }, []);

  const api = useMemo(() => ({ isConnected, send, subscribe }), [isConnected, send, subscribe]);
  return <SocketContext.Provider value={api}>{children}</SocketContext.Provider>;
};

export function useSocket(): SocketApi {
  const api = useContext(SocketContext);
  if (!api) throw new Error('useSocket must be used inside <SocketProvider>');
  return api;
}

/** Calls `handler` for every server reply to `fn`. */
export function useServerMessage(fn: string, handler: (result: unknown, message: ServerMessage) => void): void {
  const { subscribe } = useSocket();
  const handlerRef = useRef(handler);
  handlerRef.current = handler;

  useEffect(
    () =>
      subscribe((message) => {
        if (message.function === fn && !message.error) handlerRef.current(message.result, message);
      }),
    [subscribe, fn],
  );
}
