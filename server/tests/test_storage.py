import numpy as np
import pytest

from handy.landmarks import PoseHold
from handy.storage import SignStore, safe_name


@pytest.mark.parametrize("bad", ["", " ", "..", "../x", "a/b", "a\\b", ".hidden", "_shared", "c:"])
def test_safe_name_rejects_path_tricks(bad):
    with pytest.raises(ValueError):
        safe_name(bad)


def test_safe_name_accepts_words():
    assert safe_name(" hello world ") == "hello world"
    assert safe_name("ありがとう") == "ありがとう"


def test_add_load_delete_roundtrip(tmp_path):
    store = SignStore("alice", root=tmp_path)
    emb, pres = np.zeros((7, 256)), np.ones((7, 2), dtype=np.uint8)
    proto = store.add("hello", emb, pres, video=b"webm")
    assert proto.video_path.read_bytes() == b"webm"

    prototypes, descriptions = SignStore("alice", root=tmp_path).load()
    assert [p.name for p in prototypes] == ["hello"]
    assert descriptions == {"hello": ""}
    assert store.set_description("hello", "a greeting")

    store.delete_recordings("hello", [proto.npy_path.stem])
    assert SignStore("alice", root=tmp_path).load()[0] == []
    store.delete_signs(["hello"])
    assert not (tmp_path / "alice" / "hello").exists()


def test_store_rejects_traversal(tmp_path):
    store = SignStore("alice", root=tmp_path)
    with pytest.raises(ValueError):
        store.delete_signs(["../../etc"])


def test_pose_hold_bridges_short_gaps_then_resets():
    hold = PoseHold(hold_frames=2)
    hand = np.ones((21, 3))
    frame, detected = hold.update(hand, None)
    assert detected == (True, False)
    for _ in range(2):
        frame, _ = hold.update(None, None)
        assert frame[:21].sum() == 63
    frame, _ = hold.update(None, None)
    assert frame.sum() == 0
