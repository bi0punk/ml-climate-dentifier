from common.security import redact_url


def test_redact_url_hides_credentials():
    url = "rtsp://admin:super-secret@192.168.1.10:554/stream"
    redacted = redact_url(url)
    assert redacted == "rtsp://***@192.168.1.10:554/stream"
    assert "admin" not in redacted
    assert "super-secret" not in redacted


def test_redact_url_without_credentials_unchanged():
    url = "rtsp://192.168.1.10:554/stream?channel=1"
    assert redact_url(url) == url


def test_redact_url_handles_empty_and_non_string():
    assert redact_url("") == ""
    assert redact_url(None) is None
    assert redact_url(123) == 123
