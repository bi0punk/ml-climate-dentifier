.PHONY: run run-headless run-record train train-mobilenetv2 train-evaluate dataset-analyze manifest-legacy manifest-validate manifest-split capture label-captures test lint docker-build docker-run clean

# Run inference
run:
	python app.py

run-headless:
	python app.py --headless

# Run with recording
run-record:
	python app.py --record

# Run training
train:
	python -m training.train

train-mobilenetv2:
	python -m training.train --backbone mobilenetv2

train-evaluate:
	python -m training.train --evaluate

# Dataset inspection (combined export is disabled to avoid fake labels)
dataset-analyze:
	python scripts/build_dataset.py --analyze

dataset: dataset-analyze

manifest-legacy:
	python -m datasets.cli import-legacy --raw-dir dataset --output data/legacy_manifest.csv

manifest-validate:
	python -m datasets.cli validate --manifest data/legacy_manifest.csv

manifest-split:
	python -m datasets.cli split --manifest data/legacy_manifest.csv

capture:
	python scripts/capture.py

label-captures:
	python scripts/label_captures.py

# Test / quality
test:
	python -m pytest tests/ -v

lint:
	ruff check .

# Docker
docker-build:
	docker build -t ml-climate-dentifier .

docker-run:
	docker run --rm -e RTSP_URL="$${RTSP_URL}" ml-climate-dentifier

# Utils
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
