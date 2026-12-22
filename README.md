# Handy

[![CI](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml/badge.svg)](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![TypeScript](https://img.shields.io/badge/client-React%20%2B%20TypeScript-3178c6.svg)

**Sign language subtitles from your webcam, with signs you teach it yourself.** Record a sign twice and Handy recognizes it from then on.

![Registering a new sign in Handy, then recognizing it live](docs/demo.gif)

Most sign recognition apps come with a fixed vocabulary. Handy lets you build your own: the signs you use, the way you sign them. It runs entirely on your computer, so your video is never uploaded, and it doesn't need a GPU.

*Runner-up (AI Development) and Monster Lab Prize, App Koshien 2024.*

## Features

- **Live subtitles.** Sign to the camera and the words appear under your video. Copy them as text with one click.
- **Your own signs.** Add a word by recording it twice. There is nothing to retrain.
- **Hands-free recording.** Open your mouth to end a recording, so your hands stay free for the sign.
- **Sign library.** Watch, search, describe and delete the signs you have saved.
- **Adapts to you.** Handy sets how strict its matching is from your own recordings, and updates it whenever your library changes.
- **English and Japanese**, in light and dark mode, with a separate account for each user.

## How it works

```
webcam ─► hand tracking ─► motion encoder ─► match against your signs ─► subtitles
            MediaPipe         PyTorch          dynamic time warping
```

The React client streams webcam frames to a local Python server. The server tracks both hands, turns their motion into a compact embedding, and compares it with the signs you recorded. Dynamic time warping lets a sign match even when you make it faster or slower than in the recording.

Protocol, modules and data layout: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.11 (the version the pinned dependencies are tested with), Node.js 20+ with Yarn, and a webcam.

```bash
# server
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r server/requirements.txt
python server/server.py              # ws://127.0.0.1:8765

# client, in a second terminal
cd app
yarn
yarn start                           # http://localhost:3000
```

Create an account, open **Record**, and register **two signs with two recordings each**. Handy needs that many to adjust to you, and recognition is unreliable before then. Then switch to **Translate** and sign.

<details>
<summary>Troubleshooting</summary>

| Symptom | Cause |
|---|---|
| `No matching distribution found` for `torch` or `mediapipe` | The virtualenv is not Python 3.11. |
| `No module named 'bcrypt'` | The system Python is running instead of the virtualenv's. |
| `address already in use` | A server is already on :8765. Stop it, or find it with `lsof -i :8765` (Windows: `netstat -ano \| findstr :8765`). |
| Stuck on the loading screen | Check the server terminal for an exception. |
| Errors after moving the repository | `.venv` stores absolute paths. Recreate it. |

</details>

## Use it in video calls

Handy can appear in Zoom, Google Meet or Teams through the virtual camera in [OBS Studio](https://obsproject.com/):

1. Open Handy in its own browser window and start **Translate**.
2. In OBS, add a **Window Capture** of that window and crop it to the video and subtitles.
3. Click **Start Virtual Camera**, then choose **OBS Virtual Camera** as your camera in the call.

## Development

```bash
pip install pytest ruff==0.17.8
pytest                                # server unit tests
ruff check server && ruff format --check server
cd app && yarn typecheck && yarn format:check && yarn build
```

CI runs the same checks on every push.

## Repository layout

```
app/        React + TypeScript client
server/     Websocket server; handy/ holds tracking, encoder, matching, calibration
docs/       Architecture notes and demo
```

## Credits

Handy was built by Yota Taue and Allen Lee ([@P0PCAT-012345](https://github.com/P0PCAT-012345)). The client and server were developed together. Allen trained the embedding model that the app ships with. The 2026 refactor is by Yota Taue.

## License

[Apache 2.0](LICENSE). Favicon: [Flaticon](https://www.flaticon.com/free-icons/sign-language).

To cite this work, use [CITATION.cff](CITATION.cff).
