# Handy

[![CI](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml/badge.svg)](https://github.com/yoyo222/handy-slr/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![TypeScript](https://img.shields.io/badge/client-React%20%2B%20TypeScript-3178c6.svg)

**Real-time sign language recognition from a webcam, with signs you teach it yourself.** Record a sign twice and Handy recognizes it from then on, with no retraining.

![Handy recognizing a newly registered sign](docs/demo.gif)

Most sign recognition models have a fixed vocabulary, so adding a word means collecting data and training again. Handy instead embeds hand motion with a small CNN + TCN encoder and matches it against your own recordings with dynamic time warping. A new sign is just two more prototypes. Everything runs locally, and no GPU is needed.

*Runner-up (AI Development) and Monster Lab Prize, App Koshien 2024.*

## Results

I evaluated the pipeline as a few-shot problem on WLASL, using classes the model never saw in training, and fixed it one measured change at a time:

| Change | Effect |
|---|---|
| Pose hold for failed hand detections | 5-way 1-shot accuracy **44.1% → 52.7%** |
| One DBA prototype per sign | **4.6× faster** matching at 80 signs |
| Batched Soft-DTW training loss | **197× faster** than the per-pair loss |
| L2-normalized embeddings + Soft-DTW fine-tuning | 10-way 5-shot on unseen signs **67.1% → 76.1%** |
| Per-user threshold calibration | Continuous-signing WER **279.8% → 83.1%** |

The full write-up, with figures and limitations, is in **[research/](research/README.md)**.

## How it works

```
webcam ─► MediaPipe Hands ─► 42 landmarks/frame ─► CNN + TCN encoder ─► partial DTW vs. your prototypes ─► debounced subtitles
  20 fps      (server)        pose hold on misses     30-frame windows      threshold fitted to your recordings
```

- **Few-shot by design.** Signs are stored as embeddings and matched with partial DTW, which tolerates differences in signing speed.
- **Calibrated rejection.** The no-match threshold is fitted from leave-one-out distances over your own recordings and refits whenever you add or delete a sign.
- **Robust to tracking drops.** A lost hand keeps its last pose briefly instead of collapsing to a "ghost pose" at the origin.
- **Hands-free recording.** Opening your mouth ends a recording, so you can register signs without touching the keyboard.

Protocol, modules and data layout: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.11 (the pinned `torch` and `mediapipe` have no 3.12 wheels), Node.js 20+ with Yarn, and a webcam.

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

Create an account, open **Record**, and register **two signs with two recordings each**. Calibration needs at least four leave-one-out scores; until then it uses a fixed 0.35 and recognition is unreliable. Then switch to **Translate** and sign.

<details>
<summary>Troubleshooting</summary>

| Symptom | Cause |
|---|---|
| `No matching distribution found for mediapipe==0.10.9` | The virtualenv is not Python 3.11. |
| `No module named 'bcrypt'` | The system Python is running instead of the virtualenv's. |
| `address already in use` | A server is already on :8765. Stop it, or find it with `lsof -i :8765` (Windows: `netstat -ano \| findstr :8765`). |
| Stuck on the loading screen | Check the server terminal for an exception. |
| Errors after moving the repository | `.venv` stores absolute paths. Recreate it. |

</details>

## Development

```bash
pip install pytest ruff
pytest                                # server unit tests
ruff check server && ruff format --check server
cd app && yarn typecheck && yarn format:check && yarn build
```

CI runs the same checks on every push.

## Repository layout

```
app/        React + TypeScript client
server/     Websocket server; handy/ holds tracking, encoder, matching, calibration
research/   WLASL evaluation: report, experiment code, results, figures
docs/       Architecture notes and demo
```

## Ongoing work

The research shows that accuracy on isolated signs does not carry over to continuous signing, and why ([research/](research/README.md#what-does-not-work)). I am now working on recognition in continuous signing.

## Credits

Handy was built by Yota Taue and Allen Lee ([@P0PCAT-012345](https://github.com/P0PCAT-012345)). The client and server were developed together. Allen trained the original embedding model that the app ships with. The research in `research/` and the 2026 refactor are by Yota Taue.

## License

Code: [Apache 2.0](LICENSE). Research text and figures: [CC BY 4.0](research/LICENSE). WLASL is not redistributed; get it from its [maintainers](https://dxli94.github.io/WLASL/). Favicon: [Flaticon](https://www.flaticon.com/free-icons/sign-language).

To cite this work, use [CITATION.cff](CITATION.cff).
