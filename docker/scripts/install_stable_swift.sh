#!/bin/bash
# Run in the SWIFT checkout. Only its install may override dependency bounds.
# Keep the original SWIFT metadata so pip check can still report mismatches.
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
overrides="$work/overrides.txt"

# SWIFT caps datasets at 4.x. EvalScope pulls in modelscope[datasets].
# ms-opencompass caps NumPy at 1.x. Keep the SDK and image requirements.
grep -E '^datasets[<>=]' "$1" > "$overrides"
printf '%s\n' "$2" >> "$overrides"

# Use uv only during this RUN. Install into the notebook interpreter, and
# carry over pip's Torch and Hub constraints explicitly.
python -m pip install --no-cache-dir --target "$work/tools" 'uv==0.11.1'
"$work/tools/bin/uv" pip install --no-cache --python "$(command -v python)" \
    --constraints "$PIP_CONSTRAINT" --overrides "$overrides" '.[eval]'
