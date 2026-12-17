import numpy as np

from inference.visualizer import Visualizer


def _config():
    return {
        "display": {
            "width": 320,
            "height": 240,
            "font_scale": 1.5,
            "font_thickness": 3,
            "color_time": [0, 255, 0],
            "color_weather": [0, 255, 0],
        },
        "record": {
            "enabled": False,
            "output_path": "outputs/test.avi",
            "codec": "XVID",
            "fps": 10.0,
        },
    }


def _prediction(label="Day"):
    return {
        "time_label": label,
        "time_confidence": 99.0,
        "weather_label": "Partly Cloudy",
        "weather_confidence": 50.0,
    }


def test_draw_clamps_long_text_inside_small_frame():
    viz = Visualizer(_config(), headless=True)
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    out = viz.draw(frame.copy(), _prediction("A very long label " * 5))
    assert out.shape == frame.shape


def test_headless_show_is_noop_and_record_disabled():
    viz = Visualizer(_config(), headless=True)
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    viz.show(frame)
    viz.record(frame)
    assert viz.out is None
    viz.release()
