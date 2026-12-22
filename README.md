# Handy

[![CI](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml/badge.svg)](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![TypeScript](https://img.shields.io/badge/client-React%20%2B%20TypeScript-3178c6.svg)

A web app that turns signs into subtitles from your webcam. You teach it a sign by recording it twice, and it recognizes that sign from then on.

![Teaching Handy a new sign, then using it live](docs/demo.gif)

I built Handy with [Allen Lee](https://github.com/P0PCAT-012345) for App Koshien 2024, where we were runner-up in AI development and won the Monster Lab Prize. Most sign recognition apps only know a fixed list of words. With Handy, you add your own.

## How it works

The React app sends webcam frames to a Python server on your computer. The server finds your hands with MediaPipe, turns their motion into feature vectors with a small PyTorch model, and compares those with your recordings using dynamic time warping. That's why a new sign needs no retraining, and why you can sign faster or slower than you recorded.

Everything runs locally: no video is uploaded, and you don't need a GPU. To end a recording you just open your mouth, so your hands stay free for the sign.

The model uses meta-learning: instead of memorizing a fixed set of words, it learns how to compare signs, so two recordings are enough for a new one. The details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Try it

You need Python 3.11, Node.js 20+ with Yarn, and a webcam.

```bash
# server
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r server/requirements.txt
python server/server.py

# app, in a second terminal
cd app
yarn
yarn start                           # http://localhost:3000
```

Create an account, open **Record**, and record at least two signs, twice each. Then switch to **Translate** and start signing.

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

## In video calls

You can use Handy in Zoom, Google Meet or Teams through [OBS Studio](https://obsproject.com/): capture the Handy window, click **Start Virtual Camera**, and pick **OBS Virtual Camera** in the call.

## License

[Apache 2.0](LICENSE). Favicon from [Flaticon](https://www.flaticon.com/free-icons/sign-language).
