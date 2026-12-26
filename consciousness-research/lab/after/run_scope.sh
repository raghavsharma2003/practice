#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for model in G1 Q1 g1 q1 G0 Q0;do
    python scope.py "$model" /opt/outputs cuda
done
