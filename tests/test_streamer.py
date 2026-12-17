import logging
import threading

import numpy as np

from inference.streamer import (
    STATE_DEGRADED,
    STATE_OFFLINE,
    STATE_ONLINE,
    Streamer,
)


def _config(url="rtsp://user:secret@cam.local:554/stream", reconnect_delay=0.001, max_reconnect_delay=0.004):
    return {
        "camera": {
            "url": url,
            "width": 640,
            "height": 480,
            "fps": 10,
            "buffer_size": 1,
            "transport": "tcp",
            "reconnect_delay": reconnect_delay,
            "max_reconnect_delay": max_reconnect_delay,
        },
        "inference": {"frame_skip": 5},
    }


class FakeCapture:
    def __init__(self, opened=True, reads=None):
        self.opened = opened
        self.reads = list(reads if reads is not None else [(True, np.zeros((4, 4, 3), dtype=np.uint8))])
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, *_args):
        return True

    def read(self):
        if not self.reads:
            return False, None
        return self.reads.pop(0)

    def release(self):
        self.released = True


def test_open_read_and_prediction_cadence(monkeypatch, caplog):
    created = []

    def fake_capture(url, _backend):
        cap = FakeCapture(reads=[(True, np.zeros((4, 4, 3), dtype=np.uint8)) for _ in range(5)])
        created.append(cap)
        return cap

    monkeypatch.setattr("inference.streamer.cv2.VideoCapture", fake_capture)
    streamer = Streamer(_config())
    with caplog.at_level(logging.INFO):
        assert streamer.open() is True
    assert streamer.state == STATE_ONLINE
    assert "secret" not in caplog.text
    assert "***@cam.local" in caplog.text

    for _ in range(4):
        ok, frame = streamer.read()
        assert ok and frame is not None
    assert streamer.should_predict() is False
    ok, _ = streamer.read()
    assert ok
    assert streamer.should_predict() is True


def test_read_failure_marks_degraded_and_reconnect_recovers(monkeypatch):
    caps = [FakeCapture(opened=False), FakeCapture(opened=True)]
    monkeypatch.setattr("inference.streamer.cv2.VideoCapture", lambda *_args: caps.pop(0))

    streamer = Streamer(_config())
    assert streamer.open() is False
    assert streamer.state == STATE_OFFLINE

    streamer.cap = FakeCapture(reads=[(False, None)])
    ok, frame = streamer.read()
    assert ok is False and frame is None
    assert streamer.state == STATE_DEGRADED

    assert streamer.reconnect() is True
    assert streamer.state == STATE_ONLINE


def test_reconnect_backoff_and_stop_event(monkeypatch):
    monkeypatch.setattr("inference.streamer.cv2.VideoCapture", lambda *_args: FakeCapture(opened=False))
    streamer = Streamer(_config(reconnect_delay=0.001, max_reconnect_delay=0.004))
    assert streamer.reconnect() is False
    assert streamer.state == STATE_OFFLINE
    assert streamer.reconnect_delay > 0.001
    assert streamer.reconnect_delay <= 0.004

    stop_event = threading.Event()
    stop_event.set()
    previous_delay = streamer.reconnect_delay
    assert streamer.reconnect(stop_event=stop_event) is False
    assert streamer.reconnect_delay == previous_delay


def test_release_clears_capture():
    streamer = Streamer(_config())
    cap = FakeCapture()
    streamer.cap = cap
    streamer.state = STATE_ONLINE
    streamer.release()
    assert cap.released is True
    assert streamer.cap is None
    assert streamer.state == STATE_OFFLINE
