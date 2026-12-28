#!/bin/bash
# Install the TUI in the same Python as notebooks. Keep the existing SDK and
# resolve the GPU serving stack together so pip cannot silently demote MCP.
set -euo pipefail
image_type=$1
agent_version=$2
torch_version=$3
vllm_version=$4

sdk_version=$(python -c 'from importlib.metadata import version; print(version("modelscope"))')
# Re-resolve the actual SDK extras after the training stack. Do not apply
# SWIFT's overrides here, or let pip replace the SDK built from the release.
packages=("ms-agent==$agent_version" "modelscope[framework,datasets]==$sdk_version"
          "mcp==2.1.1")
if [[ "$image_type" == gpu ]]; then
    packages+=("torch==$torch_version" "vllm==$vllm_version" "gradio>=6,<7"
               "setuptools>=80,<81" "numpy>=2,<2.4")
elif [[ "$image_type" == cpu ]]; then
    packages+=("numpy>=2")
else
    echo "Unsupported image type: $image_type" >&2
    exit 1
fi
# On CPU the base already supplies torch. PIP_CONSTRAINT protects its +cpu
# build, and check_cpu_image.py verifies the final layer after this script.
python -m pip install --no-cache-dir "${packages[@]}"

python - <<'PY'
from importlib.metadata import version

import mcp
from modelscope.msdatasets import MsDataset
from ms_agent.agent.llm_agent import LLMAgent
from ms_agent.tui.app import TuiApp

if MsDataset.load(['ok'], target='text')[0]['text'] != 'ok':
    raise SystemExit('ModelScope failed to read an in-memory dataset')
for name in ('modelscope', 'modelscope-hub', 'datasets', 'ms-swift', 'ms-agent', 'mcp'):
    print(f'{name}=={version(name)}')
PY
ms-agent tui --help >/dev/null
if [[ "$image_type" == gpu ]]; then
    python -c 'import vllm'
fi
