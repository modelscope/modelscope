#!/bin/bash
set -eu

torch_version=${1:-2.4.0}
# A custom base build may specify only Torch. Let the CPU index match the rest.
torchvision_version=${2-0.19.0}
torchaudio_version=${3-2.4.0}

# Keep matching wheels from the CPU base, even when the build exports a PyPI fallback.
unset PIP_EXTRA_INDEX_URL
PIP_CONFIG_FILE=/dev/null python -m pip install --no-cache-dir \
    "torch==${torch_version%+cpu}+cpu" \
    "torchvision${torchvision_version:+==${torchvision_version%+cpu}+cpu}" \
    "torchaudio${torchaudio_version:+==${torchaudio_version%+cpu}+cpu}" \
    --index-url https://download.pytorch.org/whl/cpu
