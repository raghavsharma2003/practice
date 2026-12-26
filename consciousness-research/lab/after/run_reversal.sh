#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for m in g q G Q;do
    python reversal.py "$m" /opt/outputs cuda
done
