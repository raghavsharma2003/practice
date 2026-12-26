#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python test_pulse.py
python test_ordinary.py
python test_opposition.py
for m in G Q;do
    python opponent.py "$m" /opt/outputs cuda
done
