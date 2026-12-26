#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python test_sign.py
for m in G Q;do
    python sign_run.py "$m" /opt/outputs cuda
    python sign_score.py "/opt/outputs/$m.held.sign.json" >"/opt/outputs/$m.held.stats.json"
done
