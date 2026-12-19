# Server

Websocket server that tracks hands, embeds them and matches them against the user's registered signs. Protocol and design: [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

```bash
pip install -r requirements.txt
python server.py          # ws://127.0.0.1:8765
pytest                    # from the repository root
```

| Path | Contents |
|---|---|
| `server.py` | Entry point, dispatch, session cache |
| `auth.py` | Local accounts |
| `handy/` | Tracking, encoder (`weights.pt`), matching, calibration, decoding, storage |
| `tests/` | Unit tests; none need a webcam or MediaPipe |
| `data/` | Created at runtime: accounts and recorded signs (gitignored) |
