#!/bin/bash
# Periodically capture frames from IP camera for dataset building
# Usage: ./capture.sh [interval_seconds]
# Default interval: 180 seconds (3 minutes)
set -u

INTERVAL=${1:-180}
RTSP_URL="${RTSP_URL:-http://192.168.1.82:81/stream}"
OUTPUT_DIR="./captures"

if [ -z "$RTSP_URL" ]; then
    echo "Error: RTSP_URL not set. Use env var or edit script."
    exit 1
fi

if ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || [ "$INTERVAL" -lt 1 ]; then
    echo "Error: interval must be a positive integer (seconds)."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
SAFE_URL=$(printf '%s' "$RTSP_URL" | sed -E 's#://[^/@]+@#://***@#')
echo "Capturing from: $SAFE_URL"
echo "Interval: ${INTERVAL}s"
echo "Output: $OUTPUT_DIR"
echo "Press Ctrl+C to stop."

while true; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    FILENAME="${OUTPUT_DIR}/capture_${TIMESTAMP}.jpg"
    TMP_FILENAME="${FILENAME}.tmp"
    if ffmpeg -y -loglevel error -i "$RTSP_URL" -vframes 1 -q:v 2 "$TMP_FILENAME" 2>/dev/null && [ -s "$TMP_FILENAME" ]; then
        mv -f "$TMP_FILENAME" "$FILENAME"
        echo "Saved: $FILENAME ($(date))"
    else
        rm -f "$TMP_FILENAME"
        echo "Error: capture failed at $(date)" >&2
    fi
    sleep "$INTERVAL"
done
