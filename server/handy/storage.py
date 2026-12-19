"""On-disk sign database.

server/data/signs/
├── _shared/              optional, loaded for every user
└── {user}/{sign}/
    ├── {timestamp}.npy             (T, 256) embedding
    ├── {timestamp}.presence.npy    (T, 2) per-hand detection mask
    ├── {timestamp}.webm            preview video
    └── description.txt
"""

import base64
import datetime
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SHARED = "_shared"
EMBEDDING_DIM = 256
CHUNK_CHARS = 256 * 1024

_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class Prototype(NamedTuple):
    name: str
    embedding: np.ndarray
    npy_path: Path
    video_path: Path
    presence: np.ndarray


def safe_name(name: str) -> str:
    """Validate a user-supplied sign or user name before it becomes a path segment."""
    name = (name or "").strip()
    if not name or name in {".", ".."} or name.startswith((".", "_")) or _UNSAFE.search(name):
        raise ValueError(f"Invalid name: {name!r}")
    return name


class SignStore:
    def __init__(self, user: str, root: Path = DATA_DIR / "signs"):
        self.root = root
        self.user_dir = root / safe_name(user)

    def load(self) -> tuple[list[Prototype], dict[str, str]]:
        prototypes: list[Prototype] = []
        descriptions: dict[str, str] = {}
        for base in (self.root / SHARED, self.user_dir):
            if not base.is_dir():
                continue
            for sign_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                description = sign_dir / "description.txt"
                descriptions[sign_dir.name] = description.read_text() if description.exists() else ""
                for npy in sorted(sign_dir.glob("*.npy")):
                    if npy.name.endswith(".presence.npy"):
                        continue
                    proto = self._load_recording(sign_dir.name, npy)
                    if proto is not None:
                        prototypes.append(proto)
        return prototypes, descriptions

    @staticmethod
    def _load_recording(sign: str, npy: Path) -> Prototype | None:
        embedding = np.load(npy)
        if embedding.ndim != 2 or embedding.shape[1] != EMBEDDING_DIM:
            return None
        presence_path = npy.with_suffix(".presence.npy")
        if presence_path.exists():
            presence = np.load(presence_path)
        else:
            presence = np.ones((len(embedding), 2), dtype=np.uint8)
        return Prototype(sign, embedding, npy, npy.with_suffix(".webm"), presence)

    def add(self, sign: str, embedding: np.ndarray, presence: np.ndarray, video: bytes | None) -> Prototype:
        sign_dir = self.user_dir / safe_name(sign)
        if not sign_dir.exists():
            sign_dir.mkdir(parents=True)
            (sign_dir / "description.txt").write_text("")
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        npy = sign_dir / f"{stamp}.npy"
        np.save(npy, embedding)
        np.save(sign_dir / f"{stamp}.presence.npy", presence)
        if video:
            npy.with_suffix(".webm").write_bytes(video)
        return Prototype(sign, embedding, npy, npy.with_suffix(".webm"), presence)

    def delete_recordings(self, sign: str, stamps: list[str]) -> None:
        sign_dir = self.user_dir / safe_name(sign)
        for stamp in stamps:
            stamp = safe_name(stamp)
            for suffix in (".npy", ".presence.npy", ".webm"):
                (sign_dir / f"{stamp}{suffix}").unlink(missing_ok=True)

    def delete_signs(self, signs: list[str]) -> None:
        for sign in signs:
            sign_dir = self.user_dir / safe_name(sign)
            if sign_dir.is_dir():
                shutil.rmtree(sign_dir)

    def set_description(self, sign: str, text: str) -> bool:
        path = self.user_dir / safe_name(sign) / "description.txt"
        if not path.exists():
            return False
        path.write_text(text)
        return True


def video_chunks(proto: Prototype) -> Iterator[dict]:
    """Base64 preview video split into websocket-sized chunks, ending with ``chunk: None``."""
    data = base64.b64encode(proto.video_path.read_bytes()).decode("ascii")
    stamp = proto.npy_path.stem
    for i in range(0, len(data), CHUNK_CHARS):
        yield {"folder": proto.name, "filename": stamp, "chunk": data[i : i + CHUNK_CHARS]}
    yield {"folder": proto.name, "filename": stamp, "chunk": None}
