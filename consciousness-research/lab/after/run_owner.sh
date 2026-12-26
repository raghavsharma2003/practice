#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python test_owner.py G Q
for m in G Q;do
    python ownership.py "$m" /opt/outputs cuda
    python owner_score.py "/opt/outputs/$m.lessons.json" >"/opt/outputs/$m.owner.json"
done
python both.py /opt/outputs/{G,Q}.owner.json
