#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python test_binding.py G Q
for m in G Q;do
    python bind.py "$m" /opt/outputs cuda
done
