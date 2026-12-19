# Architecture

A React client talks to a Python server over a websocket. The client owns the camera and the UI. The server owns MediaPipe, the encoder and the sign database. Everything runs locally and binds to `127.0.0.1`, so nothing leaves the machine.

```
app/ (React, :3000)  ←── websocket ──→  server/ (asyncio, :8765)
                                            ├── handy/landmarks.py    MediaPipe Hands + FaceMesh
                                            ├── handy/encoder.py      CNN + TCN embedding (PyTorch)
                                            ├── handy/matching.py     partial DTW
                                            ├── handy/calibration.py  per-user threshold
                                            ├── handy/decoder.py      debounced subtitles
                                            └── handy/storage.py      sign database on disk
```

## Server modules

| Module | Role |
|---|---|
| `server.py` | Websocket entry point: authentication gate, dispatch, per-user session cache |
| `auth.py` | Accounts (bcrypt hashes in `server/data/users.json`) and per-connection login state |
| `handy/session.py` | `Session`: one per user, the handlers behind the protocol |
| `handy/landmarks.py` | Frame decoding, hand tracking with pose hold, mouth-open detection |
| `handy/encoder.py` | `TCNSignEmbedding` and `load_encoder` |
| `handy/matching.py` | `partial_dtw` (numba) and `classify` |
| `handy/calibration.py` | Leave-one-out threshold and blank-span trimming |
| `handy/decoder.py` | `SubtitleDecoder`: chunk winners → debounced word line |
| `handy/storage.py` | `SignStore`: load, add, delete, describe; validates every user-supplied name |

The research code in `research/experiments/` imports `handy.matching` and `handy.encoder`, so the app and the evaluation share the same matching path.

## Websocket protocol

Every message is JSON. A request names a function and its arguments. A reply echoes the function name, so the client can route it.

```jsonc
// request
{ "function": "update_description", "kwargs": { "folder": "hello", "description": "a greeting" } }
// reply
{ "result": null, "function": "update_description" }
// failure
{ "error": "Invalid name: '../x'", "function": "stop_recording" }
```

| Function | Arguments | Result |
|---|---|---|
| `onOpen` | pushed by the server on connect | `true` if a remembered user was restored |
| `login`, `signup` | `username`, `password`, `rememberMe` | `true` / `false` |
| `logout` | | closes the connection |
| `receive` | base64 JPEG frame | `{ hands: [left, right], sentence? }` |
| `record` | base64 JPEG frame | `true` once the user opens their mouth |
| `reset_data` | | clears buffers and the subtitle line |
| `stop_recording` | `name`, `video_data` (base64 webm) | streams the saved video back as chunks |
| `send_descriptions` | | `{ sign: description }` |
| `send_files` | | the video count, then every video as chunks; `"NONE"` if empty |
| `delete_files` | `folder`, `files` (timestamps) | |
| `delete_folders` | `folders` | |
| `update_description` | `folder`, `description` | |

Until `login` or `signup` succeeds, only those two calls and `onOpen` are accepted. Anything else gets `Not authenticated`.

**Streaming.** Videos are too large for one message, so they are split into 256 KB base64 chunks `{ folder, filename, chunk }`. A `null` chunk marks the end of a file. On the client, `useSignLibrary` reassembles them and the loading screen stays up until every video has arrived.

**Client side.** `SocketProvider` (`app/src/socket.tsx`) owns the connection and reconnects every 5 s. It delivers each message to subscribers synchronously (`useServerMessage`) instead of through React state, so a burst of chunks is never merged into a single render.

## Sessions

A `Session` loads MediaPipe, the encoder and the user's signs, which takes a few seconds. Sessions are therefore cached per user and kept across reconnects; React StrictMode alone opens two connections in development. Because the server is single-user and local, "remember me" is a variable in process memory, not a token.

## Recognition

1. The client sends a webcam frame every 50 ms.
2. `HandTracker` extracts 42 landmarks (two hands × 21) and whether each hand was detected. A lost hand keeps its last pose for 5 frames and is then reset. Zero-filling instead would create a "ghost pose" at the origin that matches anything.
3. If both hands stay missing for more than 8 frames, the partial window is dropped.
4. Every 30 frames are encoded into a `(30, 256)` embedding and matched against every stored prototype with partial DTW. The prototype may sit anywhere inside the window, which tolerates signing speed. A small penalty applies when the query and prototype differ in which hands are visible.
5. Costs are reduced to three 10-frame chunks. A final no-match row holds the threshold.
6. `SubtitleDecoder` emits a sign after it wins 3 consecutive chunks. The line keeps the last 15 words and clears after 8 windows without a new one.

## Threshold calibration

Each registered recording is scored against the other recordings of the same sign (leave-one-out). The threshold is the 0.8 quantile of those genuine scores. It needs at least four scores, i.e. two signs with two recordings each; below that it falls back to 0.35. The threshold is recomputed whenever a sign is added or deleted, and logged as `[calibration] threshold = ...`.

The quantile is an operating point. At 0.5 half of all genuine signs are rejected by construction, which hurts signs with variable timing the most. On a 7-class self-recorded set, 0.5 / 0.8 / 0.9 recognized 3 / 5 / 6 of 8 signs. The research benchmark uses 0.5 because it also measures insertions.

## Recording a sign

1. After a 3-second countdown the client starts a `MediaRecorder` and streams frames to `record`. The server buffers landmarks only while recording, so the stored sign and its preview video cover the same frames.
2. Opening the mouth (lip gap detected by FaceMesh) stops the recording.
3. `stop_recording` trims leading and trailing frames with no hand, embeds the rest and saves it.

## Sign database

```
server/data/
├── users.json
└── signs/
    ├── _shared/{sign}/          optional, loaded for every user
    └── {user}/{sign}/
        ├── 20260730_125224.npy            (T, 256) embedding
        ├── 20260730_125224.presence.npy   (T, 2) detection mask
        ├── 20260730_125224.webm           preview video
        └── description.txt
```

`server/data/` is gitignored: it holds credentials and video of whoever used the app. Sign and user names are validated before they become paths, so a name like `../x` is rejected.

## Client

| Path | Role |
|---|---|
| `app/src/App.tsx` | Providers, auth gate, view switching |
| `app/src/socket.tsx` | Connection, protocol types, `useSocket`, `useServerMessage` |
| `app/src/hooks/` | `useSignLibrary` (video reassembly), `useFrameStream` (webcam capture), `useTutorialHint` |
| `app/src/pages/` | `Translate`, `Record`, `Saved`, `Settings`, `Auth` |
| `app/src/components/` | Sidebar, loading screen, modal, camera overlays |
| `app/src/contexts/` | Theme and language (English / Japanese, strings in `translation.ts`) |
