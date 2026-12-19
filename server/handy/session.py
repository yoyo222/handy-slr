"""Per-user recognition session: the handlers behind the websocket protocol."""

import base64
import logging
from collections.abc import AsyncIterator

import numpy as np
import torch

from .calibration import auto_threshold, trim_active_span
from .decoder import SubtitleDecoder
from .encoder import load_encoder
from .landmarks import HandTracker, decode_frame
from .matching import classify
from .storage import SignStore, safe_name, video_chunks

log = logging.getLogger("handy")

WINDOW = 30  # frames per embedding window (1.5 s at 20 fps)
CHUNK = 10  # frames per decoding chunk inside a window
DROP_AFTER = 8  # both hands missing this many frames -> discard the partial window


class Session:
    def __init__(self, user: str):
        self.user = user
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = load_encoder(device=self.device)
        self.tracker = HandTracker()
        self.decoder = SubtitleDecoder()
        self.store = SignStore(user)
        self.database, self.descriptions = self.store.load()
        self._clear_buffer()
        self.both_missing = 0
        self.recalibrate()

        self.functions = {
            "receive": self.receive,
            "record": self.record,
            "reset_data": self.reset_data,
            "stop_recording": self.stop_recording,
            "send_files": self.send_files,
            "send_descriptions": self.send_descriptions,
            "delete_files": self.delete_files,
            "delete_folders": self.delete_folders,
            "update_description": self.update_description,
        }
        self.async_functions = {"send_files", "stop_recording"}

    def recalibrate(self) -> None:
        self.threshold = auto_threshold(self.database)
        log.info("[calibration] threshold = %.3f (%d prototypes)", self.threshold, len(self.database))

    def _clear_buffer(self) -> None:
        self.frames: list[np.ndarray] = []
        self.presence: list[tuple[bool, bool]] = []

    def _embed(self, frames) -> np.ndarray:
        x = torch.tensor(np.asarray(frames), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.encoder(x).squeeze(0).cpu().numpy()

    # -- protocol handlers -------------------------------------------------

    def receive(self, frame: str) -> dict:
        """Translate mode: buffer one webcam frame, decode once a window is full."""
        landmarks, hands = self.tracker.track(decode_frame(frame))
        reply: dict = {"hands": list(hands)}

        if not any(hands):
            self.both_missing += 1
            if self.both_missing > DROP_AFTER and self.frames:
                self._clear_buffer()
                self.both_missing = 0
                return reply
        else:
            self.both_missing = 0

        self.frames.append(landmarks)
        self.presence.append(hands)
        if len(self.frames) < WINDOW:
            return reply

        embedding = self._embed(self.frames)
        query_presence = np.array(self.presence, dtype=np.uint8)
        self._clear_buffer()
        _, costs = classify(
            embedding, self.threshold, self.database, chunk=CHUNK, query_presence=query_presence
        )
        names = [p.name for p in self.database] + [None]
        reply["sentence"] = self.decoder.push(costs, names)
        return reply

    def record(self, frame: str) -> bool:
        """Record mode: buffer the frame; True once the user opens their mouth to stop."""
        image = decode_frame(frame)
        landmarks, hands = self.tracker.track(image)
        self.frames.append(landmarks)
        self.presence.append(hands)
        return self.tracker.mouth_open(image)

    def reset_data(self) -> None:
        self._clear_buffer()
        self.both_missing = 0
        self.tracker.reset()
        self.decoder.reset()

    async def stop_recording(self, name: str, video_data: str | None = None) -> AsyncIterator[dict]:
        name = safe_name(name)
        if not self.frames:
            raise ValueError("No frames recorded")
        landmarks, presence = trim_active_span(self.frames, np.array(self.presence, dtype=np.uint8))
        if len(landmarks) < 2:
            landmarks, presence = np.asarray(self.frames), np.array(self.presence, dtype=np.uint8)
        self._clear_buffer()

        video = base64.b64decode(video_data) if video_data else None
        proto = self.store.add(name, self._embed(landmarks), presence, video)
        self.database.append(proto)
        self.descriptions.setdefault(proto.name, "")
        self.recalibrate()

        if proto.video_path.exists():
            for chunk in video_chunks(proto):
                yield chunk

    async def send_files(self) -> AsyncIterator[dict | int | str]:
        """Stream every preview video: first the count, then chunks; "NONE" if empty."""
        with_video = [p for p in self.database if p.video_path.exists()]
        if not with_video:
            yield "NONE"
            return
        yield len(with_video)
        for proto in with_video:
            for chunk in video_chunks(proto):
                yield chunk

    def send_descriptions(self) -> dict[str, str]:
        return self.descriptions

    def delete_files(self, folder: str, files: list[str]) -> None:
        self.store.delete_recordings(folder, files)
        removed = set(files)
        self.database = [p for p in self.database if not (p.name == folder and p.npy_path.stem in removed)]
        self.recalibrate()

    def delete_folders(self, folders: list[str]) -> None:
        self.store.delete_signs(folders)
        removed = set(folders)
        self.database = [p for p in self.database if p.name not in removed]
        for name in folders:
            self.descriptions.pop(name, None)
        self.recalibrate()

    def update_description(self, folder: str, description: str) -> None:
        if self.store.set_description(folder, description):
            self.descriptions[folder] = description
