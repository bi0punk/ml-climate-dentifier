import logging
import os
import secrets
import time

import cv2

from common.security import redact_url

logger = logging.getLogger(__name__)

STATE_STARTING = "STARTING"
STATE_ONLINE = "ONLINE"
STATE_DEGRADED = "DEGRADED"
STATE_OFFLINE = "OFFLINE"


class Streamer:
    def __init__(self, config):
        self.config = config["camera"]
        self.cap = None
        self.frame_count = 0
        self.frame_skip = max(1, int(config["inference"]["frame_skip"]))
        self.reconnect_delay = float(self.config["reconnect_delay"])
        self.max_delay = float(self.config["max_reconnect_delay"])
        self.state = STATE_STARTING
        self.last_error = None

    def open(self):
        url = self.config["url"]
        transport = self.config["transport"]
        if url.lower().startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"

        logger.info("Opening stream: %s", redact_url(url))
        self.state = STATE_STARTING
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap or not cap.isOpened():
            logger.error("Failed to open stream: %s", redact_url(url))
            if cap is not None:
                cap.release()
            self.cap = None
            self.state = STATE_OFFLINE
            self.last_error = "open_failed"
            return False

        self.cap = cap
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config["buffer_size"])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config["height"])
        self.cap.set(cv2.CAP_PROP_FPS, self.config["fps"])
        self.reconnect_delay = float(self.config["reconnect_delay"])
        self.state = STATE_ONLINE
        self.last_error = None
        logger.info("Stream opened successfully")
        return True

    def read(self):
        if self.cap is None:
            self.state = STATE_OFFLINE
            self.last_error = "not_opened"
            return False, None

        ret, frame = self.cap.read()
        if not ret:
            self.state = STATE_DEGRADED
            self.last_error = "read_failed"
            return False, None
        self.frame_count += 1
        self.state = STATE_ONLINE
        return True, frame

    def should_predict(self):
        return self.frame_count % self.frame_skip == 0

    @staticmethod
    def _sleep_with_shutdown(delay, stop_event=None):
        deadline = time.monotonic() + delay
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(remaining, 0.2))

    def reconnect(self, stop_event=None):
        delay = min(self.reconnect_delay, self.max_delay)
        jitter = delay * 0.1 * (secrets.randbelow(1000) / 1000.0)
        wait = delay + jitter
        logger.warning("Reconnecting in %.1fs...", wait)
        if not self._sleep_with_shutdown(wait, stop_event=stop_event):
            return False
        self.release()
        ok = self.open()
        if ok:
            return True
        self.reconnect_delay = min(self.reconnect_delay * 2, self.max_delay)
        self.state = STATE_OFFLINE
        return False

    def release(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                logger.debug("Error liberando captura", exc_info=True)
            self.cap = None
        self.state = STATE_OFFLINE

    def __del__(self):
        self.release()
