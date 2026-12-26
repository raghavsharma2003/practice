#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python test_alias.py G Q
for m in G Q;do
    python alias.py "$m" /opt/outputs cuda
done
