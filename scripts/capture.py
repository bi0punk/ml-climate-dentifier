"""Captura periódica y verificada de frames desde una cámara IP.

Cada captura se escribe a un archivo temporal, se valida que sea una imagen
decodificable y solo entonces se renombra de forma atómica al destino final.
Registra metadata JSONL, soporta reintentos/timeout, cuotas de retención y nunca
escribe credenciales de la URL en logs o metadata.
"""

import argparse
import json
import logging
import os
import subprocess  # nosec B404 - ejecuta ffmpeg con lista de argumentos, sin shell
import sys
import time
from datetime import UTC, datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import camera_url_from_env
from common.security import redact_url
from datasets.manifest import analyze_image

logger = logging.getLogger("capture")

METADATA_FILENAME = "captures_metadata.jsonl"


def _sanitize_error(text, url):
    if not text:
        return ""
    safe = str(text).strip()
    if url:
        safe = safe.replace(url, redact_url(url))
    return safe


def append_metadata(output_dir, metadata, metadata_filename=METADATA_FILENAME):
    path = os.path.join(output_dir, metadata_filename)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(metadata, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def capture_once(
    url,
    output_dir,
    *,
    camera_id="camera-01",
    timeout=15.0,
    retries=2,
    retry_delay=2.0,
    timestamp=None,
    metadata_filename=METADATA_FILENAME,
    sleep=time.sleep,
):
    """Intenta capturar un frame; devuelve el dict de metadata del resultado."""
    if not url:
        raise ValueError("URL de cámara vacía")
    if retries < 1:
        raise ValueError("retries debe ser >= 1")
    if timeout <= 0:
        raise ValueError("timeout debe ser > 0")

    os.makedirs(output_dir, exist_ok=True)
    ts = timestamp or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{ts}.jpg"
    final_path = os.path.join(output_dir, filename)
    tmp_path = final_path + ".tmp.jpg"
    captured_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    last_error = ""
    for attempt in range(1, retries + 1):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            url,
            "-vframes",
            "1",
            "-q:v",
            "2",
            tmp_path,
        ]
        try:
            proc = subprocess.run(  # nosec B603 - binario fijo ffmpeg, argumentos en lista, sin shell
                cmd, timeout=timeout, capture_output=True, text=True, check=False
            )
            if proc.returncode != 0:
                last_error = _sanitize_error(proc.stderr, url) or f"ffmpeg exit code {proc.returncode}"
            elif not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                last_error = "ffmpeg no generó una imagen"
            else:
                analysis = analyze_image(tmp_path)
                if analysis["quality_status"] != "ok":
                    last_error = _sanitize_error(analysis.get("error", ""), url) or "imagen inválida"
                else:
                    os.replace(tmp_path, final_path)
                    metadata = {
                        "status": "captured",
                        "camera_id": camera_id,
                        "filename": filename,
                        "captured_at_utc": captured_at,
                        "sha256": analysis["sha256"],
                        "perceptual_hash": analysis["perceptual_hash"],
                        "width": analysis["width"],
                        "height": analysis["height"],
                        "blur_score": analysis["blur_score"],
                        "exposure_mean": analysis["exposure_mean"],
                        "quality_status": analysis["quality_status"],
                        "attempts": attempt,
                        "error": "",
                    }
                    append_metadata(output_dir, metadata, metadata_filename=metadata_filename)
                    return metadata
        except subprocess.TimeoutExpired:
            last_error = f"timeout tras {timeout}s"
        except FileNotFoundError:
            last_error = "ffmpeg no encontrado en PATH"
        except Exception as exc:  # error inesperado, reportado sin secretos
            last_error = _sanitize_error(str(exc), url)

        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if attempt < retries:
            sleep(retry_delay)

    metadata = {
        "status": "failed",
        "camera_id": camera_id,
        "filename": filename,
        "captured_at_utc": captured_at,
        "sha256": "",
        "perceptual_hash": "",
        "width": 0,
        "height": 0,
        "blur_score": 0.0,
        "exposure_mean": 0.0,
        "quality_status": "corrupt",
        "attempts": retries,
        "error": last_error,
    }
    append_metadata(output_dir, metadata, metadata_filename=metadata_filename)
    return metadata


def prune_captures(output_dir, *, max_files=None, retention_days=None, now=None):
    """Elimina capturas antiguas por retención y/o cuota máxima de archivos."""
    if not os.path.isdir(output_dir):
        return []
    candidates = []
    for fname in sorted(os.listdir(output_dir)):
        if not (fname.startswith("capture_") and fname.lower().endswith(".jpg")):
            continue
        full = os.path.join(output_dir, fname)
        if os.path.isfile(full):
            candidates.append((os.path.getmtime(full), full))
    candidates.sort(key=lambda item: (item[0], item[1]))
    removed = []

    if retention_days is not None:
        cutoff = (time.time() if now is None else now) - float(retention_days) * 86400.0
        remaining = []
        for mtime, path in candidates:
            if mtime < cutoff:
                os.remove(path)
                removed.append(path)
            else:
                remaining.append((mtime, path))
        candidates = remaining

    if max_files is not None and len(candidates) > max_files:
        excess = len(candidates) - max_files
        for _mtime, path in candidates[:excess]:
            os.remove(path)
            removed.append(path)

    return removed


def run_capture_loop(
    url,
    output_dir,
    *,
    camera_id="camera-01",
    interval=180.0,
    timeout=15.0,
    retries=2,
    retry_delay=2.0,
    max_captures=None,
    max_files=None,
    retention_days=None,
    metadata_filename=METADATA_FILENAME,
    sleep=time.sleep,
):
    if interval <= 0:
        raise ValueError("interval debe ser > 0")
    if max_captures is not None and max_captures < 1:
        raise ValueError("max_captures debe ser >= 1")
    if max_files is not None and max_files < 1:
        raise ValueError("max_files debe ser >= 1")
    if retention_days is not None and retention_days <= 0:
        raise ValueError("retention_days debe ser > 0")

    count = 0
    results = []
    while True:
        result = capture_once(
            url,
            output_dir,
            camera_id=camera_id,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
            metadata_filename=metadata_filename,
            sleep=sleep,
        )
        results.append(result)
        if result["status"] == "captured":
            logger.info(
                "Captured %s (%dx%d, blur=%.1f)",
                result["filename"],
                result["width"],
                result["height"],
                result["blur_score"],
            )
        else:
            logger.warning("Capture failed (%s): %s", result["filename"], result["error"])
        prune_captures(output_dir, max_files=max_files, retention_days=retention_days)
        count += 1
        if max_captures is not None and count >= max_captures:
            break
        sleep(interval)
    return results


def build_parser():
    parser = argparse.ArgumentParser(description="Capture periodic frames from IP camera")
    parser.add_argument("--url", default=None, help="Camera URL (defaults to IP_CAMERA_URL/RTSP_URL env)")
    parser.add_argument("--output-dir", default="captures")
    parser.add_argument("--camera-id", default="camera-01")
    parser.add_argument("--interval", type=float, default=180.0, help="Seconds between captures")
    parser.add_argument("--timeout", type=float, default=15.0, help="ffmpeg timeout seconds")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--max-captures", type=int, default=None)
    parser.add_argument("--max-files", type=int, default=None, help="Prune oldest captures beyond N files")
    parser.add_argument("--retention-days", type=float, default=None)
    parser.add_argument("--metadata-file", default=METADATA_FILENAME)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    url = args.url or camera_url_from_env()
    if not url:
        logger.error("URL de cámara no configurada. Usa --url o RTSP_URL/IP_CAMERA_URL.")
        return 1
    logger.info("Capturing from %s (%s)", redact_url(url), args.camera_id)
    try:
        run_capture_loop(
            url,
            args.output_dir,
            camera_id=args.camera_id,
            interval=args.interval,
            timeout=args.timeout,
            retries=args.retries,
            retry_delay=args.retry_delay,
            max_captures=args.max_captures,
            max_files=args.max_files,
            retention_days=args.retention_days,
            metadata_filename=args.metadata_file,
        )
    except ValueError as exc:
        logger.error("Configuración inválida: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Captura detenida por el usuario")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
