import logging
import os

import cv2

logger = logging.getLogger(__name__)


class Visualizer:
    def __init__(self, config, headless=False):
        self.config = config["display"]
        self.record_config = config["record"]
        self.headless = headless
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.out = None
        self._record_failed = False
        self._window_created = False

    def _open_recorder(self, frame):
        if self.out is not None or self._record_failed:
            return
        if not self.record_config.get("enabled"):
            return
        output_path = self.record_config["output_path"]
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.record_config["codec"])  # type: ignore[attr-defined]
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            float(self.record_config["fps"]),
            (width, height),
        )
        if not out.isOpened():
            logger.error("No se pudo abrir el archivo de grabación: %s", output_path)
            out.release()
            self._record_failed = True
            return
        self.out = out
        logger.info("Recording to %s (%dx%d)", output_path, width, height)

    def draw(self, frame, prediction):
        font_scale = self.config["font_scale"]
        thickness = self.config["font_thickness"]
        line_type = cv2.LINE_AA
        frame_height, frame_width = frame.shape[:2]

        texts = [
            (
                f"Time: {prediction['time_label']} ({prediction['time_confidence']:.1f}%)",
                tuple(self.config["color_time"]),
            ),
            (
                f"Weather: {prediction['weather_label']} ({prediction['weather_confidence']:.1f}%)",
                tuple(self.config["color_weather"]),
            ),
        ]

        y_offset = 20
        for text, color in texts:
            scale = font_scale
            size = cv2.getTextSize(text, self.font, scale, thickness)[0]
            max_width = max(1, frame_width - 40)
            if size[0] > max_width and size[0] > 0:
                scale = max(0.3, scale * max_width / size[0])
                size = cv2.getTextSize(text, self.font, scale, thickness)[0]
            x = max(10, frame_width - size[0] - 20)
            y = y_offset + size[1]
            if y < frame_height:
                cv2.putText(frame, text, (x, y), self.font, scale, color, thickness, line_type)
            y_offset = min(frame_height, y + size[1] + 12)

        return frame

    def show(self, frame, window_name="IP Camera"):
        if self.headless:
            return
        if not self._window_created:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            self._window_created = True
        cv2.imshow(window_name, frame)

    def record(self, frame):
        if not self.record_config.get("enabled"):
            return
        if self.out is None:
            self._open_recorder(frame)
        if self.out is not None:
            self.out.write(frame)

    def release(self):
        if self.out is not None:
            self.out.release()
            self.out = None

    def __del__(self):
        self.release()
