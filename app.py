import argparse
import logging
import signal
import sys
import threading

import cv2

from common.config import load_config, validate_runtime_config
from common.security import redact_url
from inference.predictor import Predictor
from inference.streamer import Streamer
from inference.visualizer import Visualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app")


def parse_args():
    parser = argparse.ArgumentParser(description="IP Camera Weather and Time Classifier")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--record", action="store_true", help="Enable video recording")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--source", default=None, help="Override camera URL with a file/video/stream")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.source:
        cfg["camera"]["url"] = args.source
    validate_runtime_config(cfg)

    if args.record:
        cfg["record"]["enabled"] = True

    shutdown_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info("Signal %s received, shutting down...", signum)
        shutdown_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("Starting IP Camera Weather Classifier")
    logger.info("Camera URL: %s", redact_url(cfg["camera"]["url"]))
    logger.info("Model: %s", cfg["model"]["path"])

    streamer = Streamer(cfg)
    predictor = Predictor(cfg)
    visualizer = Visualizer(cfg, headless=args.headless)

    last_prediction = {
        "time_label": "N/A",
        "time_confidence": 0.0,
        "time_reason": None,
        "time_abstained": False,
        "weather_label": "N/A",
        "weather_confidence": 0.0,
        "weather_reason": None,
        "weather_abstained": False,
    }

    exit_code = 0
    frames_processed = 0
    try:
        if not streamer.open():
            logger.error("Could not open camera stream. Exiting.")
            return 1

        logger.info("Running. Press 'q' to quit.")
        while not shutdown_event.is_set():
            ret, frame = streamer.read()
            if not ret:
                logger.warning("Failed to capture frame, reconnecting...")
                predictor.reset()
                if not streamer.reconnect(stop_event=shutdown_event):
                    if shutdown_event.is_set():
                        break
                    continue
                continue

            if streamer.should_predict():
                prediction = predictor.predict(frame)
                last_prediction = prediction
                logger.debug(
                    "Time: %s (%.1f%%) | Weather: %s (%.1f%%)",
                    prediction["time_label"],
                    prediction["time_confidence"],
                    prediction["weather_label"],
                    prediction["weather_confidence"],
                )
            else:
                prediction = last_prediction

            frame = visualizer.draw(frame, prediction)
            visualizer.show(frame)
            visualizer.record(frame)
            frames_processed += 1

            if args.max_frames and frames_processed >= args.max_frames:
                logger.info("Reached max frames (%d), shutting down", args.max_frames)
                break

            if not args.headless and (cv2.waitKey(1) & 0xFF) == ord("q"):
                logger.info("Quit signal received")
                break
    finally:
        streamer.release()
        visualizer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        logger.info("Shutdown complete")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
