#!/usr/bin/env bash
# Run the moving-object detector.
#   ./run.sh                          -> webcam (source 0)
#   ./run.sh video.mp4                -> video file
#   ./run.sh video.mp4 --no-display --output out.mp4
#   ./run.sh video.mp4 --no-display --output out.mp4 --threads 4
# Relative paths (input and --output) are resolved from the current directory,
# so the output video is written in the directory where run.sh is invoked.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/src_python/.venv/bin/python"
MAIN="$SCRIPT_DIR/src_python/main.py"

if [[ ! -x "$PYTHON" ]]; then
    echo "Error: Python venv not found at $PYTHON" >&2
    echo "Create it and install requirements:" >&2
    echo "  python3 -m venv $SCRIPT_DIR/src_python/.venv" >&2
    echo "  $SCRIPT_DIR/src_python/.venv/bin/pip install -r $SCRIPT_DIR/src_python/requirements.txt" >&2
    exit 1
fi

exec "$PYTHON" "$MAIN" "$@"
